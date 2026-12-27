"""笨笨 v0.5 全面重训：腕部相机 + 避障 + 到位/抓取强化。

- 场景：随机障碍物 0-4 个（课程式：先少后多），专家安全高度+斥力避障。
- 观测：只用腕部合成相机估计（方块/目标区/障碍物）+ 本体感知，
  不泄漏真值坐标；专家标签可用真值（DAgger 标准做法）。
- 策略：MLP BC + 2 轮 DAgger，执行带避障安全滤波（低空近障时
  雅可比斥力修正），DAgger 在滤波闭环中采集。
- 评估：seed=999、50 个含障碍布局，到位误差/抓取/搬运/碰撞率/
  放置误差；对比无避障专家基线与无安全滤波消融。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import json
import pickle
import time
import numpy as np
import mujoco
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E
import env_v05 as V
from wrist_camera import VisionTracker

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = V.ExpertV05.STAGES[:-1]  # 不含 done
N_STAGES = len(STAGES)
EXPERT_PARAMS = dict(carry_T=130, safe_cap=0.26, repel=True)


def make_obs(tracker_stage, attempts, cube_est, target_est, obs_est, cube_vel):
    q = E.DATA.qpos[:6].copy()
    tip = E.tip_pos()
    cube = cube_est if cube_est is not None else np.array([0.28, 0.0, 0.02])
    target = target_est if target_est is not None else np.array([0.28, 0.0])
    onehot = np.zeros(N_STAGES)
    onehot[min(tracker_stage, N_STAGES - 1)] = 1.0
    obs_feat = []
    est_sorted = sorted(obs_est or [],
                        key=lambda o: np.linalg.norm(o["xy"] - tip[:2]))
    for i in range(4):
        if i < len(est_sorted):
            o = est_sorted[i]
            obs_feat += [o["xy"][0] - tip[0], o["xy"][1] - tip[1],
                         o["h"], o.get("r", 0.028)]
        else:
            obs_feat += [0.5, 0.5, 0.0, 0.0]
    safe_z = float(np.clip(max([o["h"] for o in obs_est], default=0.0) + 0.13,
                           0.23, 0.27))
    return np.concatenate([q, tip, cube, target, cube - tip, cube_vel,
                           [attempts / 3.0, safe_z], obs_feat, onehot])


class StageTrackerV05:
    """与 ExpertV05 相同阶段转移，只用视觉估计 + 本体感知判据。"""

    def __init__(self):
        self.stage = 0
        self.t_stage = 0
        self.attempts = 1
        self.low_steps = 0
        self.grasp_point = None
        self.search_err = None
        self.hover_err = None

    def _advance(self):
        self.stage += 1
        self.t_stage = 0
        self.low_steps = 0

    def _retry(self):
        self.attempts += 1
        self.stage = 1
        self.t_stage = 0
        self.low_steps = 0

    def update(self, cube_est, target_est):
        name = STAGES[self.stage] if self.stage < N_STAGES else "done"
        self.t_stage += 1
        tip = E.tip_pos()
        cube = cube_est if cube_est is not None else np.array([0.28, 0, 0.02])
        target = target_est if target_est is not None else np.array([0.28, 0.0])
        if name == "search":
            if (np.linalg.norm(V.SEARCH_GOAL - tip) < 0.025 and self.t_stage > 12) \
                    or self.t_stage > 90:
                self.search_err = float(np.linalg.norm(V.SEARCH_GOAL - tip))
                self._advance()
        elif name == "hover":
            goal = E.grasp_tip(cube) + np.array([0, 0, 0.11])
            if (np.linalg.norm(goal - tip) < 0.025 and self.t_stage > 10) \
                    or self.t_stage > 140:
                self.hover_err = float(np.linalg.norm(goal - tip))
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            if np.linalg.norm(E.grasp_tip(self.grasp_point) - tip) < 0.012 \
                    or self.t_stage > 150:
                self._advance()
        elif name == "close":
            if self.t_stage > 60:
                self._advance()
        elif name == "lift":
            if cube[2] > 0.12:
                self._advance()
            elif self.t_stage > 130:
                if cube[2] > 0.055 or self.attempts >= 3:
                    self._advance()
                else:
                    self._retry()
        elif name == "carry":
            if cube[2] < 0.04 and np.linalg.norm(cube[:2] - target) > 0.09:
                self.low_steps += 1
            else:
                self.low_steps = 0
            if self.low_steps > 12 and self.attempts < 3 and self.t_stage > 30:
                self._retry()
            elif self.t_stage > EXPERT_PARAMS["carry_T"] + 35:
                self._advance()
        elif name == "place":
            if cube[2] < 0.035 and np.linalg.norm(cube[:2] - target) > 0.09 \
                    and self.attempts < 3 and self.t_stage > 40:
                self._retry()
            elif (cube[2] < 0.03 and np.linalg.norm(target - cube[:2]) < 0.025
                    and self.t_stage > 25) or self.t_stage > 120:
                self._advance()
        elif name == "open":
            if self.t_stage > 25:
                self._advance()
        elif name == "retreat":
            if self.t_stage > 70:
                self._advance()
        done = self.stage >= N_STAGES
        return min(self.stage, N_STAGES - 1), done


def safety_filter(dq, stage, obs_est):
    """低空接近障碍时，用雅可比斥力修正策略动作（避障安全层）。"""
    name = STAGES[stage]
    if name in ("descend", "close", "place", "open"):
        return dq
    tip = E.tip_pos()
    push = np.zeros(3)
    for o in obs_est or []:
        d = tip[:2] - o["xy"]
        dist = np.linalg.norm(d)
        margin = o.get("r", 0.028) + 0.06
        if tip[2] < o["h"] + 0.07 and dist < margin and dist > 1e-6:
            push[:2] += (d / dist) * (margin - dist)
            push[2] += 0.05
    if np.linalg.norm(push) < 1e-6:
        return dq
    dq_safe = E.ik_dq(tip + push, E.GRASP_PITCH, gain_p=0.7, max_dq=0.06)
    out = dq.copy()
    out[:5] = 0.45 * dq[:5] + 0.85 * dq_safe[:5]
    return np.clip(out, -0.08, 0.08)


def run_policy(policy, sx, sy, cube_xy, target, obstacles, rng=None,
               record=None, use_safety=True, max_steps=2000):
    q_des = V.reset_v05(cube_xy, target, obstacles, rng=rng)
    tracker = StageTrackerV05()
    vision = VisionTracker(target, obstacles)
    max_cube_z, lifted = 0.0, False
    collision_steps = 0
    cube_est = target_est = None
    obs_est = []
    for step in range(max_steps):
        if step % 2 == 0:
            cube_est, target_est, obs_est = vision.update(
                gripper_closed=E.DATA.qpos[5] < 0.2)
        stage, done = tracker.update(cube_est, target_est)
        if done:
            break
        o = make_obs(stage, tracker.attempts, cube_est, target_est, obs_est,
                     vision.cube_vel)
        dq = np.clip(sy.inverse_transform(
            policy.predict(sx.transform(o.reshape(1, -1))))[0], -0.07, 0.07)
        if use_safety:
            dq = safety_filter(dq, stage, obs_est)
        if record is not None:
            record(step, stage, dq, tracker, vision, o)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18, E.DATA.qpos[:6] + 0.18)
        E.DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(E.MODEL, E.DATA)
        collision_steps += V.count_collisions() > 0
        max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
        lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
    return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final, "attempts": tracker.attempts,
            "search_err": tracker.search_err, "hover_err": tracker.hover_err,
            "collision_steps": int(collision_steps),
            "collided": bool(collision_steps > 0)}


def evaluate(policy, sx, sy, n=50, seed=999, use_safety=True):
    rng = np.random.default_rng(seed)
    layouts = [V.random_layout_v05(rng) for _ in range(n)]
    return [run_policy(policy, sx, sy, c, t, o,
                       rng=np.random.default_rng(5000 + i),
                       use_safety=use_safety)
            for i, (c, t, o) in enumerate(layouts)]


def summary(res):
    return {
        "lift_rate": float(np.mean([r["lifted"] for r in res])),
        "place_rate": float(np.mean([r["placed"] for r in res])),
        "collision_rate": float(np.mean([r["collided"] for r in res])),
        "mean_collision_steps": float(np.mean([r["collision_steps"] for r in res])),
        "mean_place_err_m": float(np.mean([r["place_err"] for r in res])),
        "mean_search_err_m": float(np.nanmean(
            [r["search_err"] if r["search_err"] is not None else np.nan
             for r in res])),
        "mean_hover_err_m": float(np.nanmean(
            [r["hover_err"] if r["hover_err"] is not None else np.nan
             for r in res])),
    }


def collect(n_attempts=260, seed=30):
    """课程式采集：前 25% 少障碍，后 75% 2-4 个障碍；只保留成功集。"""
    rng = np.random.default_rng(seed)
    X, Y, kept = [], [], 0
    for ep in range(n_attempts):
        n_obs = int(rng.integers(0, 2)) if ep < n_attempts * 0.25 else None
        cube_xy, target, obstacles = V.random_layout_v05(rng, n_obstacles=n_obs)
        vision = VisionTracker(target, obstacles)
        ep_X, ep_Y = [], []
        state = {"cube_est": None, "target_est": None, "obs_est": []}

        def record(step, stage, dq, expert):
            if step % 2 == 0:
                ce, te, oe = vision.update(
                    gripper_closed=E.DATA.qpos[5] < 0.2)
                state.update(cube_est=ce, target_est=te, obs_est=oe)
                ep_X.append(make_obs(stage, expert.attempts, ce, te, oe,
                                     vision.cube_vel))
                ep_Y.append(dq.copy())

        r = V.run_expert_v05(cube_xy, target, obstacles,
                             rng=np.random.default_rng(7000 + ep),
                             record=record, avoid=True, params=EXPERT_PARAMS)
        if r["placed"] and r["collision_steps"] < 25:
            X.extend(ep_X); Y.extend(ep_Y); kept += 1
        if (ep + 1) % 40 == 0:
            print(f"采集 {ep+1}/{n_attempts}, 保留 {kept} 集", flush=True)
    print(f"专家成功示范 {kept}/{n_attempts} 集, 样本 {len(X)} 条", flush=True)
    return np.array(X), np.array(Y), kept


def expert_label(target, obstacles, tracker):
    ex = V.ExpertV05(target, obstacles, avoid=True, params=EXPERT_PARAMS)
    ex.stage = tracker.stage
    ex.t_stage = tracker.t_stage
    ex.attempts = tracker.attempts
    ex.low_steps = tracker.low_steps
    ex.grasp_point = E.cube_pos()
    ex.carry_from = E.tip_pos()
    dq, _, _ = ex.step()
    return dq


def dagger_collect(policy, sx, sy, n=70, seed=240):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ep in range(n):
        cube_xy, target, obstacles = V.random_layout_v05(rng)

        def record(step, stage, dq, tracker, vision, o):
            if step % 2 == 0:
                X.append(o)
                Y.append(expert_label(target, obstacles, tracker))

        run_policy(policy, sx, sy, cube_xy, target, obstacles,
                   rng=np.random.default_rng(9000 + ep), record=record)
        if (ep + 1) % 30 == 0:
            print(f"DAgger 采集 {ep+1}/{n}, 累计样本 {len(X)}", flush=True)
    return np.array(X), np.array(Y)


def train(X, Y):
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    policy = MLPRegressor(hidden_layer_sizes=(320, 320), activation="relu",
                          solver="adam", learning_rate_init=1e-3,
                          max_iter=220, random_state=0, early_stopping=True,
                          batch_size=256)
    policy.fit(Xs, Ys)
    return policy, sx, sy


def save(policy, sx, sy, metrics):
    with open(os.path.join(HERE, "bc_policy_v0.5.pkl"), "wb") as f:
        pickle.dump({"policy": policy, "scaler_x": sx, "scaler_y": sy,
                     "expert_params": EXPERT_PARAMS}, f)
    with open(os.path.join(HERE, "metrics_v0.5.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def main():
    t0 = time.time()
    print("v0.5 课程式采集专家示范（腕部视觉观测）...", flush=True)
    X, Y, kept = collect()
    np.savez(os.path.join(HERE, "bc_dataset_v0.5.npz"), X=X, Y=Y)
    policy, sx, sy = train(X, Y)
    s = summary(evaluate(policy, sx, sy))
    print(f"BC 后: {s}", flush=True)
    metrics = {"version": "v0.5", "task": "wrist_vision_obstacle_grasp_carry",
               "expert_demo_kept": kept, "dataset_size": int(X.shape[0]),
               "eval_n": 50, "eval_seed": 999, "bc": s}
    save(policy, sx, sy, metrics)
    best = (policy, sx, sy, s)
    for rnd in range(2):
        print(f"DAgger 第 {rnd+1} 轮...", flush=True)
        Xd, Yd = dagger_collect(policy, sx, sy, seed=240 + rnd)
        X = np.vstack([X, Xd]); Y = np.vstack([Y, Yd])
        policy, sx, sy = train(X, Y)
        s = summary(evaluate(policy, sx, sy))
        print(f"DAgger 第 {rnd+1} 轮后: {s}", flush=True)
        metrics[f"dagger{rnd+1}"] = s
        metrics["dataset_size_after_dagger"] = int(X.shape[0])
        if s["place_rate"] >= best[3]["place_rate"]:
            best = (policy, sx, sy, s)
            metrics["best_round"] = rnd + 1
        save(best[0], best[1], best[2], metrics)
    np.savez(os.path.join(HERE, "bc_dataset_v0.5_dagger.npz"), X=X, Y=Y)
    # 消融：无安全滤波 + 新种子泛化（用最佳模型）
    metrics["ablation_no_safety"] = summary(
        evaluate(best[0], best[1], best[2], use_safety=False))
    metrics["generalization_seed2027"] = summary(
        evaluate(best[0], best[1], best[2], seed=2027))
    metrics["train_minutes"] = (time.time() - t0) / 60
    save(best[0], best[1], best[2], metrics)
    print("最终指标:", json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
