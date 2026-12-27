"""笨笨 v0.1：行为克隆（Behavior Cloning）到达策略。

专家 = MuJoCo 雅可比逆运动学控制器，在随机目标位置上生成示范轨迹；
学生 = MLP 神经网络，输入 [关节角, 末端位置, 目标位置, 相对位置]，
输出下一步关节增量。训练后在仿真里闭环评估到达成功率。
这是笨笨的第一个模型，后续迭代：抓取策略 -> 视觉输入 -> 真机迁移。
"""
import json
import os
import pickle
import numpy as np
import mujoco
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "..", "so101-upstream/Simulation/SO101/scene.xml")
MODEL = mujoco.MjModel.from_xml_path(SCENE)
DATA = mujoco.MjData(MODEL)
CTRL_HZ = 20
STEPS_PER_CTRL = int(round(1.0 / CTRL_HZ / MODEL.opt.timestep))
Q_MIN = np.array([-1.92, -1.745, -1.69, -1.658, -2.744, -0.175])
Q_MAX = np.array([1.92, 1.745, 1.69, 1.658, 2.841, 1.745])
HOME = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.9])


def tip_pos():
    return DATA.site("gripperframe").xpos.copy()


def expert_dq(target, gain=0.55):
    """阻尼最小二乘逆运动学：末端朝目标移动一步的关节增量。"""
    jacp = np.zeros((3, MODEL.nv))
    mujoco.mj_jacSite(MODEL, DATA, jacp, None, MODEL.site("gripperframe").id)
    J = jacp[:, :5]  # 前 5 个关节（夹爪不参与到达）
    err = target - tip_pos()
    dq5 = J.T @ np.linalg.solve(J @ J.T + 0.002 * np.eye(3), err * gain)
    dq = np.zeros(6)
    dq[:5] = np.clip(dq5, -0.09, 0.09)
    # 接近目标后闭合夹爪
    dq[5] = -0.12 if np.linalg.norm(err) < 0.035 else 0.05
    return dq


def obs(target):
    q = DATA.qpos[:6].copy()
    tip = tip_pos()
    return np.concatenate([q, tip, target, target - tip])


def random_target(rng):
    return np.array([rng.uniform(0.20, 0.35),
                     rng.uniform(-0.16, 0.16),
                     rng.uniform(0.04, 0.14)])


def collect(n_episodes=350, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ep in range(n_episodes):
        target = random_target(rng)
        mujoco.mj_resetData(MODEL, DATA)
        q_des = HOME + rng.normal(0, 0.12, 6)
        q_des[5] = 0.9
        DATA.qpos[:6] = q_des
        DATA.ctrl[:6] = q_des
        mujoco.mj_forward(MODEL, DATA)
        for step in range(70):
            dq = expert_dq(target)
            X.append(obs(target))
            Y.append(dq)
            # 注入扰动，让学生学会从偏离状态恢复（DAgger 思想）
            noise = rng.normal(0, 0.006, 6) if step > 3 else 0.0
            q_des = np.clip(q_des + dq + noise, Q_MIN, Q_MAX)
            DATA.ctrl[:6] = q_des
            for _ in range(STEPS_PER_CTRL):
                mujoco.mj_step(MODEL, DATA)
            if np.linalg.norm(target - tip_pos()) < 0.012 and DATA.qpos[5] < 0.15:
                break
    return np.array(X), np.array(Y)


def evaluate(policy, scaler_x, scaler_y, n=60, seed=123):
    rng = np.random.default_rng(seed)
    successes, final_errs = 0, []
    for _ in range(n):
        target = random_target(rng)
        mujoco.mj_resetData(MODEL, DATA)
        q_des = HOME + rng.normal(0, 0.12, 6)
        q_des[5] = 0.9
        DATA.qpos[:6] = q_des
        DATA.ctrl[:6] = q_des
        mujoco.mj_forward(MODEL, DATA)
        for step in range(90):
            o = scaler_x.transform(obs(target).reshape(1, -1))
            dq = scaler_y.inverse_transform(policy.predict(o))[0]
            dq = np.clip(dq, -0.11, 0.11)
            q_des = np.clip(q_des + dq, Q_MIN, Q_MAX)
            DATA.ctrl[:6] = q_des
            for _ in range(STEPS_PER_CTRL):
                mujoco.mj_step(MODEL, DATA)
        err = float(np.linalg.norm(target - tip_pos()))
        final_errs.append(err)
        successes += err < 0.025
    return successes / n, float(np.mean(final_errs)), float(np.median(final_errs))


def main():
    print("采集专家示范轨迹...")
    X, Y = collect()
    print(f"数据集: {X.shape[0]} 条 (obs {X.shape[1]} 维 -> action {Y.shape[1]} 维)")
    np.savez(os.path.join(HERE, "bc_dataset_v0.1.npz"), X=X, Y=Y)

    scaler_x, scaler_y = StandardScaler(), StandardScaler()
    Xs, Ys = scaler_x.fit_transform(X), scaler_y.fit_transform(Y)
    print("训练 MLP 策略网络 (128,128)...")
    policy = MLPRegressor(hidden_layer_sizes=(128, 128), activation="relu",
                          solver="adam", learning_rate_init=1e-3,
                          max_iter=300, random_state=0, early_stopping=True)
    policy.fit(Xs, Ys)
    train_mse = float(np.mean((policy.predict(Xs) - Ys) ** 2))
    print(f"训练 MSE (标准化): {train_mse:.4f}, 迭代 {policy.n_iter_} 轮")

    rate, mean_err, med_err = evaluate(policy, scaler_x, scaler_y)
    print(f"闭环评估 (60 个随机目标): 成功率 {rate:.0%} (误差<2.5cm), "
          f"平均误差 {mean_err*100:.1f}cm, 中位误差 {med_err*100:.1f}cm")

    with open(os.path.join(HERE, "bc_policy_v0.1.pkl"), "wb") as f:
        pickle.dump({"policy": policy, "scaler_x": scaler_x, "scaler_y": scaler_y}, f)
    metrics = {"version": "v0.1", "task": "reach_and_close_gripper",
               "dataset_size": int(X.shape[0]), "train_mse_std": train_mse,
               "eval_success_rate": rate, "eval_mean_err_m": mean_err,
               "eval_median_err_m": med_err}
    with open(os.path.join(HERE, "metrics_v0.1.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("已保存 bc_policy_v0.1.pkl 和 metrics_v0.1.json")


if __name__ == "__main__":
    main()
