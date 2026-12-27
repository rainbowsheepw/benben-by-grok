"""笨笨 v0.2：行为克隆抓取+搬运策略。

专家 = expert_grasp.py 分阶段 IK 控制器（抓取成功率约 80%，搬运约 45%）；
只保留专家完整成功的示范集训练。学生 = MLP，输入 [关节角, 末端位置,
方块位置, 目标区, 方块相对末端, 阶段 one-hot]，输出关节增量。
评估时阶段由可观测判据推进（StageTracker），策略自主控制全程。
"""
import json
import os
import pickle
import numpy as np
import mujoco
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E

HERE = os.path.dirname(os.path.abspath(__file__))
N_STAGES = 8  # hover..retreat


def obs(target_zone, stage):
    q = E.DATA.qpos[:6].copy()
    tip = E.tip_pos()
    cube = E.cube_pos()
    onehot = np.zeros(N_STAGES)
    onehot[min(stage, N_STAGES - 1)] = 1.0
    return np.concatenate([q, tip, cube, target_zone, cube - tip, onehot])


def collect(n_attempts=260, seed=10):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    kept = 0
    for ep in range(n_attempts):
        cube_xy, target = E.random_layout(rng)
        ep_X, ep_Y = [], []

        def record(step, stage, dq):
            if step % 2 == 0:  # 降采样
                ep_X.append(obs(target, stage))
                ep_Y.append(dq.copy())

        r = E.run_expert(cube_xy, target, rng=rng, record=record)
        if r["placed"]:
            X.extend(ep_X)
            Y.extend(ep_Y)
            kept += 1
        if (ep + 1) % 50 == 0:
            print(f"采集 {ep+1}/{n_attempts}, 保留成功示范 {kept} 集", flush=True)
    print(f"专家成功示范 {kept}/{n_attempts} 集, 样本 {len(X)} 条")
    return np.array(X), np.array(Y), kept


class StageTracker:
    """用可观测判据推进阶段（与专家相同的转移条件，不含 IK）。"""

    def __init__(self, target_zone):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.stage = 0
        self.t_stage = 0
        self.grasp_point = None

    def _advance(self):
        self.stage += 1
        self.t_stage = 0

    def update(self):
        name = E.Expert.STAGES[self.stage]
        self.t_stage += 1
        cube, tip = E.cube_pos(), E.tip_pos()
        if name == "hover":
            goal = E.grasp_tip(cube) + np.array([0, 0, 0.11])
            if (np.linalg.norm(goal - tip) < 0.025 and self.t_stage > 10) \
                    or self.t_stage > 90:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            if np.linalg.norm(E.grasp_tip(self.grasp_point) - tip) < 0.012 \
                    or self.t_stage > 130:
                self._advance()
        elif name == "close":
            if self.t_stage > 60:
                self._advance()
        elif name == "lift":
            if cube[2] > 0.12 or self.t_stage > 90:
                self._advance()
        elif name == "carry":
            if self.t_stage > 195:
                self._advance()
        elif name == "place":
            if (cube[2] < 0.03
                    and np.linalg.norm(self.target_zone - cube[:2]) < 0.02
                    and self.t_stage > 25) or self.t_stage > 100:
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
    tracker = StageTracker(target)
    max_cube_z, lifted = 0.0, False
    for step in range(700):
        stage, done = tracker.update()
        if done:
            break
        o = sx.transform(obs(target, stage).reshape(1, -1))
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
            "final_cube": final}


def evaluate(policy, sx, sy, n=50, seed=999):
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        cube_xy, target = E.random_layout(rng)
        res.append(run_policy(policy, sx, sy, cube_xy, target, rng=rng))
    return res


def main():
    print("采集专家示范（只保留完整成功集）...", flush=True)
    X, Y, kept = collect()
    np.savez(os.path.join(HERE, "bc_dataset_v0.2.npz"), X=X, Y=Y)
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    print("训练 MLP (256,256)...", flush=True)
    policy = MLPRegressor(hidden_layer_sizes=(256, 256), activation="relu",
                          solver="adam", learning_rate_init=1e-3,
                          max_iter=200, random_state=0, early_stopping=True,
                          batch_size=256)
    policy.fit(Xs, Ys)
    train_mse = float(np.mean((policy.predict(Xs) - Ys) ** 2))
    print(f"训练 MSE {train_mse:.4f}, 迭代 {policy.n_iter_} 轮", flush=True)

    print("闭环评估 50 个随机布局...", flush=True)
    res = evaluate(policy, sx, sy)
    lift_rate = float(np.mean([r["lifted"] for r in res]))
    place_rate = float(np.mean([r["placed"] for r in res]))
    mean_err = float(np.mean([r["place_err"] for r in res]))
    print(f"策略抓取成功率 {lift_rate:.0%}, 搬运成功率 {place_rate:.0%}, "
          f"平均放置误差 {mean_err*100:.1f}cm")

    with open(os.path.join(HERE, "bc_policy_v0.2.pkl"), "wb") as f:
        pickle.dump({"policy": policy, "scaler_x": sx, "scaler_y": sy}, f)
    metrics = {"version": "v0.2", "task": "grasp_and_carry",
               "expert_demo_kept": kept, "dataset_size": int(X.shape[0]),
               "train_mse_std": train_mse,
               "eval_n": len(res), "eval_lift_rate": lift_rate,
               "eval_place_rate": place_rate,
               "eval_mean_place_err_m": mean_err}
    with open(os.path.join(HERE, "metrics_v0.2.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("已保存 bc_policy_v0.2.pkl / metrics_v0.2.json")


if __name__ == "__main__":
    main()
