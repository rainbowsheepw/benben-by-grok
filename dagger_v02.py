"""笨笨 v0.2 DAgger 迭代：策略闭环行走，专家对访问状态标注，聚合重训。"""
import json
import os
import pickle
import numpy as np
import mujoco
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E
from train_bc_v02 import obs, StageTracker, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))


def expert_label(target, tracker):
    """在当前状态下，专家在该阶段会给出的动作。"""
    ex = E.Expert(target)
    ex.stage = tracker.stage
    ex.t_stage = tracker.t_stage
    ex.grasp_point = tracker.grasp_point if tracker.grasp_point is not None \
        else E.cube_pos()
    ex.carry_from = E.grasp_tip(ex.grasp_point) + np.array([0, 0, 0.15])
    dq, _, _ = ex.step()
    return dq


def dagger_collect(policy, sx, sy, n=120, seed=42):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ep in range(n):
        cube_xy, target = E.random_layout(rng)
        q_des = E.reset_episode(cube_xy, rng=rng, q_noise=0.05)
        tracker = StageTracker(target)
        for step in range(700):
            stage, done = tracker.update()
            if done:
                break
            if step % 2 == 0:
                X.append(obs(target, stage))
                Y.append(expert_label(target, tracker))
            o = sx.transform(obs(target, stage).reshape(1, -1))
            dq = np.clip(sy.inverse_transform(policy.predict(o))[0],
                         -0.07, 0.07)
            dq = dq + rng.normal(0, 0.003, 6)
            q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
            q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18,
                            E.DATA.qpos[:6] + 0.18)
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


def main():
    data = np.load(os.path.join(HERE, "bc_dataset_v0.2.npz"))
    X, Y = data["X"], data["Y"]
    with open(os.path.join(HERE, "bc_policy_v0.2.pkl"), "rb") as f:
        b = pickle.load(f)
    policy, sx, sy = b["policy"], b["scaler_x"], b["scaler_y"]

    for rnd in range(2):
        print(f"DAgger 第 {rnd+1} 轮采集...", flush=True)
        Xd, Yd = dagger_collect(policy, sx, sy, seed=42 + rnd)
        X = np.vstack([X, Xd])
        Y = np.vstack([Y, Yd])
        print(f"聚合数据集 {X.shape[0]} 条, 重训...", flush=True)
        policy, sx, sy = train(X, Y)
        res = evaluate(policy, sx, sy)
        lift = float(np.mean([r["lifted"] for r in res]))
        place = float(np.mean([r["placed"] for r in res]))
        err = float(np.mean([r["place_err"] for r in res]))
        print(f"第 {rnd+1} 轮后: 抓取 {lift:.0%}, 搬运 {place:.0%}, "
              f"平均放置误差 {err*100:.1f}cm", flush=True)

    np.savez(os.path.join(HERE, "bc_dataset_v0.2_dagger.npz"), X=X, Y=Y)
    with open(os.path.join(HERE, "bc_policy_v0.2.pkl"), "wb") as f:
        pickle.dump({"policy": policy, "scaler_x": sx, "scaler_y": sy}, f)
    with open(os.path.join(HERE, "metrics_v0.2.json")) as f:
        metrics = json.load(f)
    metrics.update({"dagger_rounds": 2, "dataset_size_after_dagger": int(X.shape[0]),
                    "eval_lift_rate": lift, "eval_place_rate": place,
                    "eval_mean_place_err_m": err})
    with open(os.path.join(HERE, "metrics_v0.2.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("已更新 bc_policy_v0.2.pkl / metrics_v0.2.json")


if __name__ == "__main__":
    main()
