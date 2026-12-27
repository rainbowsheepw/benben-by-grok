"""笨笨 v0.1 策略闭环演示：神经网络自己控制机械臂到达随机目标并闭合夹爪。"""
import os
import pickle
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import simulate_so101 as sim  # 复用渲染
from train_bc import MODEL, DATA, HOME, Q_MIN, Q_MAX, STEPS_PER_CTRL, obs

TARGETS = [np.array([0.30, 0.10, 0.06]),
           np.array([0.26, -0.13, 0.10]),
           np.array([0.33, 0.02, 0.05])]


def main():
    with open(os.path.join(HERE, "bc_policy_v0.1.pkl"), "rb") as f:
        bundle = pickle.load(f)
    policy, sx, sy = bundle["policy"], bundle["scaler_x"], bundle["scaler_y"]
    sim.CUBE_POS = TARGETS[0]

    mujoco.mj_resetData(MODEL, DATA)
    q_des = HOME.copy()
    DATA.qpos[:6] = q_des
    DATA.ctrl[:6] = q_des
    mujoco.mj_forward(MODEL, DATA)

    states = []
    for target in TARGETS:
        sim.CUBE_POS = target
        for step in range(70):
            o = sx.transform(obs(target).reshape(1, -1))
            dq = np.clip(sy.inverse_transform(policy.predict(o))[0], -0.11, 0.11)
            q_des = np.clip(q_des + dq, Q_MIN, Q_MAX)
            DATA.ctrl[:6] = q_des
            for _ in range(STEPS_PER_CTRL):
                mujoco.mj_step(MODEL, DATA)
            states.append({
                "t": DATA.time, "q": DATA.qpos[:6].copy(),
                "geom_xpos": DATA.geom_xpos.copy(),
                "geom_xmat": DATA.geom_xmat.copy(),
                "bodies": {n: DATA.body(n).xpos.copy() for n in
                           ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")},
                "tip": DATA.site("gripperframe").xpos.copy(),
            })
        err = np.linalg.norm(target - DATA.site("gripperframe").xpos)
        print(f"目标 {target} 到达误差 {err*100:.1f}cm, 夹爪角 {np.degrees(DATA.qpos[5]):.0f}°")
        # 张开夹爪、回待机，准备下一个目标
        for step in range(25):
            q_des = q_des + np.clip(HOME - q_des, -0.08, 0.08)
            DATA.ctrl[:6] = q_des
            for _ in range(STEPS_PER_CTRL):
                mujoco.mj_step(MODEL, DATA)
            states.append({
                "t": DATA.time, "q": DATA.qpos[:6].copy(),
                "geom_xpos": DATA.geom_xpos.copy(),
                "geom_xmat": DATA.geom_xmat.copy(),
                "bodies": {n: DATA.body(n).xpos.copy() for n in
                           ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")},
                "tip": DATA.site("gripperframe").xpos.copy(),
            })

    frames = sim.render_frames(states, sim.mesh_points())
    out = os.path.join(HERE, "benben_v0.1_demo.mp4")
    imageio.mimsave(out, frames, fps=20, macro_block_size=16)
    print(f"输出: {out} ({len(frames)} 帧)")


if __name__ == "__main__":
    main()
