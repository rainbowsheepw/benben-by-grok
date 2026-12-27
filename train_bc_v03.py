"""笨笨 v0.3：快速搬运 + 滑脱重试专家 -> BC + DAgger 策略。

相对 v0.2 的改进（见 expert_v03.py 与 failure_analysis_v03.json）：
- 专家 carry 加速（T=110 步）：滑脱是握持蠕变，搬运越慢滑得越多；
  慢速版专家搬运仅 10%，快速版 47%（30 布局，无重试）。
- 滑脱/抓取失败反馈重试（最多 3 次）：专家搬运 57%（30 布局）。
- 策略 StageTracker 同步实现重试逻辑；观测加入方块速度与尝试次数。
- 橡胶垫建模试过（scene_grasp_v03.xml）：垫片干涉使抓取降至 43%，
  已放弃，环境摩擦与 v0.2 相同（4.0），保证评估对比公平。
评估协议与 v0.2 完全相同：seed=999，50 个随机布局。
"""
import json
import os
import pickle
import numpy as np
import mujoco
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E
from expert_v03 import ExpertV03, run_expert_v03, PARAMS

HERE = os.path.dirname(os.path.abspath(__file__))
N_STAGES = 8
CARRY_T = PARAMS["carry_T"]


def obs(target_zone, stage, attempts=1):
    q = E.DATA.qpos[:6].copy()
    tip, cube = E.tip_pos(), E.cube_pos()
    cube_vel = E.DATA.qvel[6:9].copy()
    onehot = np.zeros(N_STAGES)
    onehot[min(stage, N_STAGES - 1)] = 1.0
    return np.concatenate([q, tip, cube, target_zone, cube - tip,
                           cube_vel, [attempts / 3.0], onehot])


class StageTrackerV03:
    """与 ExpertV03 相同的阶段转移（含滑脱重试），只用可观测判据。"""

    def __init__(self, target_zone):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.stage = 0
        self.t_stage = 0
        self.grasp_point = None
        self.attempts = 1
        self.low_steps = 0
        self.carry_from = None

    def _advance(self):
        self.stage += 1
        self.t_stage = 0
        self.low_steps = 0

    def _retry(self):
        self.attempts += 1
        self.stage = 0
        self.t_stage = 0
        self.low_steps = 0

    def update(self):
        name = E.Expert.STAGES[self.stage]
        self.t_stage += 1
        cube, tip = E.cube_pos(), E.tip_pos()
        if name == "hover":
            goal = E.grasp_tip(cube) + np.array([0, 0, 0.11])
            if (np.linalg.norm(goal - tip) < 0.02 and self.t_stage > 10) \
                    or self.t_stage > 90:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            if np.linalg.norm(E.grasp_tip(self.grasp_point) - tip) < 0.010 \
                    or self.t_stage > 130:
                self._advance()
        elif name == "close":
            if self.t_stage > 60:
                self._advance()
        elif name == "lift":
            if cube[2] > 0.12:
                self.carry_from = tip.copy()
                self._advance()
            elif self.t_stage > 110:
                if cube[2] > 0.055 or self.attempts >= 3:
                    self.carry_from = tip.copy()
                    self._advance()
                else:
                    self._retry()
        elif name == "carry":
            if cube[2] < 0.04 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09:
                self.low_steps += 1
            else:
                self.low_steps = 0
            if self.low_steps > 12 and self.attempts < 3 and self.t_stage > 30:
                self._retry()
            elif self.t_stage > CARRY_T + 30:
                self._advance()
        elif name == "place":
            if cube[2] < 0.035 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09 \
                    and self.attempts < 3 and self.t_stage > 40:
                self._retry()
            elif (cube[2] < 0.03
                    and np.linalg.norm(self.target_zone - cube[:2]) < 0.02
                    and self.t_stage > 25) or self.t_stage > 110:
                self._advance()
        elif name == "open":
            if self.t_stage > 25:
                self._advance()
        elif name == "retreat":
            goal = E.grasp_tip(np.array([self.target_zone[0],
                                         self.target_zone[1], 0.018])) \
                + np.array([0, 0, 0.18])
            if np.linalg.norm(goal - tip) < 0.03 or self.t_stage > 60:
                self._advance()
        return self.stage, E.Expert.STAGES[self.stage] == "done"


def run_policy(policy, sx, sy, cube_xy, target, rng=None, record=None):
    q_des = E.reset_episode(cube_xy, rng=rng, q_noise=0.05)
    tracker = StageTrackerV03(target)
    max_cube_z, lifted = 0.0, False
    for step in range(1600):
        stage, done = tracker.update()
        if done:
            break
        o = sx.transform(obs(target, stage, tracker.attempts).reshape(1, -1))
        dq = np.clip(sy.inverse_transform(policy.predict(o))[0], -0.07, 0.07)
        if record is not None:
            record(step, stage, dq)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18, E.DATA.qpos[:6] + 0.18)
        E.DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(E.MODEL, E.DATA)
        max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
        lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
    return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final, "attempts": tracker.attempts}


def evaluate(policy, sx, sy, n=50, seed=999):
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        cube_xy, target = E.random_layout(rng)
        res.append(run_policy(policy, sx, sy, cube_xy, target, rng=rng))
    return res


def eval_summary(res):
    return (float(np.mean([r["lifted"] for r in res])),
            float(np.mean([r["placed"] for r in res])),
            float(np.mean([r["place_err"] for r in res])))


def collect(n_attempts=320, seed=20):
    rng = np.random.default_rng(seed)
    X, Y, kept = [], [], 0
    for ep in range(n_attempts):
        cube_xy, target = E.random_layout(rng)
        ep_X, ep_Y = [], []
        # 记录时需要 attempts：用闭包跟踪专家对象不可见，改用 stage 序列推断
        state = {"attempts": 1, "prev_stage": 0}

        def record(step, stage, dq):
            if stage == 0 and state["prev_stage"] > 0:
                state["attempts"] += 1
            state["prev_stage"] = stage
            if step % 2 == 0:
                ep_X.append(obs(target, stage, state["attempts"]))
                ep_Y.append(dq.copy())

        r = run_expert_v03(cube_xy, target, rng=rng, record=record)
        if r["placed"]:
            X.extend(ep_X); Y.extend(ep_Y); kept += 1
        if (ep + 1) % 40 == 0:
            print(f"采集 {ep+1}/{n_attempts}, 保留成功示范 {kept} 集", flush=True)
    print(f"专家成功示范 {kept}/{n_attempts} 集, 样本 {len(X)} 条", flush=True)
    return np.array(X), np.array(Y), kept


def expert_label(target, tracker):
    ex = ExpertV03(target)
    ex.stage = tracker.stage
    ex.t_stage = tracker.t_stage
    ex.attempts = tracker.attempts
    ex.low_steps = tracker.low_steps
    ex.grasp_point = tracker.grasp_point if tracker.grasp_point is not None \
        else E.cube_pos()
    ex.carry_from = tracker.carry_from if tracker.carry_from is not None \
        else E.grasp_tip(ex.grasp_point) + np.array([0, 0, 0.15])
    dq, _, _ = ex.step()
    return dq


def dagger_collect(policy, sx, sy, n=100, seed=142):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ep in range(n):
        cube_xy, target = E.random_layout(rng)
        q_des = E.reset_episode(cube_xy, rng=rng, q_noise=0.05)
        tracker = StageTrackerV03(target)
        for step in range(1600):
            stage, done = tracker.update()
            if done:
                break
            if step % 2 == 0:
                X.append(obs(target, stage, tracker.attempts))
                Y.append(expert_label(target, tracker))
            o = sx.transform(obs(target, stage, tracker.attempts).reshape(1, -1))
            dq = np.clip(sy.inverse_transform(policy.predict(o))[0], -0.07, 0.07)
            dq = dq + rng.normal(0, 0.003, 6)
            q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
            q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18, E.DATA.qpos[:6] + 0.18)
            E.DATA.ctrl[:6] = q_des
            for _ in range(E.STEPS_PER_CTRL):
                mujoco.mj_step(E.MODEL, E.DATA)
    return np.array(X), np.array(Y)


def train(X, Y):
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    policy = MLPRegressor(hidden_layer_sizes=(256, 256), activation="relu",
                          solver="adam", learning_rate_init=1e-3,
                          max_iter=200, random_state=0, early_stopping=True,
                          batch_size=256)
    policy.fit(Xs, Ys)
    return policy, sx, sy


def save(policy, sx, sy, metrics):
    with open(os.path.join(HERE, "bc_policy_v0.3.pkl"), "wb") as f:
        pickle.dump({"policy": policy, "scaler_x": sx, "scaler_y": sy}, f)
    with open(os.path.join(HERE, "metrics_v0.3.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def main():
    print("采集 v0.3 专家示范（快速搬运+重试，只保留完整成功集）...", flush=True)
    X, Y, kept = collect()
    np.savez(os.path.join(HERE, "bc_dataset_v0.3.npz"), X=X, Y=Y)
    policy, sx, sy = train(X, Y)
    lift, place, err = eval_summary(evaluate(policy, sx, sy))
    print(f"BC 后: 抓取 {lift:.0%}, 搬运 {place:.0%}, 平均放置误差 {err*100:.1f}cm",
          flush=True)
    metrics = {"version": "v0.3", "task": "grasp_and_carry",
               "expert_demo_kept": kept, "dataset_size": int(X.shape[0]),
               "eval_n": 50, "eval_seed": 999,
               "bc_lift_rate": lift, "bc_place_rate": place}
    save(policy, sx, sy, metrics)

    for rnd in range(2):
        print(f"DAgger 第 {rnd+1} 轮采集...", flush=True)
        Xd, Yd = dagger_collect(policy, sx, sy, seed=142 + rnd)
        X = np.vstack([X, Xd]); Y = np.vstack([Y, Yd])
        print(f"聚合数据集 {X.shape[0]} 条, 重训...", flush=True)
        policy, sx, sy = train(X, Y)
        lift, place, err = eval_summary(evaluate(policy, sx, sy))
        print(f"DAgger 第 {rnd+1} 轮后: 抓取 {lift:.0%}, 搬运 {place:.0%}, "
              f"平均放置误差 {err*100:.1f}cm", flush=True)
        metrics.update({"dagger_rounds": rnd + 1,
                        "dataset_size_after_dagger": int(X.shape[0]),
                        "eval_lift_rate": lift, "eval_place_rate": place,
                        "eval_mean_place_err_m": err})
        save(policy, sx, sy, metrics)
    np.savez(os.path.join(HERE, "bc_dataset_v0.3_dagger.npz"), X=X, Y=Y)
    print("已保存 bc_policy_v0.3.pkl / metrics_v0.3.json")


if __name__ == "__main__":
    main()
