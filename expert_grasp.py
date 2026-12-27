"""笨笨 v0.2 专家抓取控制器。

分阶段状态机 + 雅可比逆运动学（位置 + 夹爪俯仰角）：
  hover（方块上方）-> descend（下探）-> close（闭合夹爪）
  -> lift（抬起）-> carry（搬运到目标区上方）-> place（放下）
  -> open（松开）-> retreat（撤回）
方块与目标区位置随机。摩擦抓取关键参数集中在文件顶部常量区。
"""
import os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, os.environ.get("BENBEN_SCENE", "scene_grasp.xml"))
MODEL = mujoco.MjModel.from_xml_path(SCENE)
DATA = mujoco.MjData(MODEL)

CTRL_HZ = 20
STEPS_PER_CTRL = int(round(1.0 / CTRL_HZ / MODEL.opt.timestep))
Q_MIN = np.array([-1.92, -1.745, -1.69, -1.658, -2.744, -0.175])
Q_MAX = np.array([1.92, 1.745, 1.69, 1.658, 2.841, 1.745])
HOME = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.85])

# --- 抓取调参区 ---
GRIP_OPEN = 0.85        # 夹爪张开角 (rad)
GRIP_CLOSE = -0.17      # 夹爪闭合目标角（负值=用力夹紧，力矩受限）
GRIP_CLOSE_RATE = 0.02 # 每控制步闭合量（慢速闭合防弹飞方块）
GRASP_PITCH = np.radians(68)   # 抓取时夹爪前向轴下俯角
HOVER_PITCH = np.radians(50)
GRASP_LOCAL = np.array([-0.014, 0.0, 0.018])  # 方块中心在夹爪坐标系中的位置
JAW_FRICTION = 4.0      # 颚部网格摩擦（运行时设置，不改官方文件）

# 运行时提高颚部摩擦（官方模型默认 1.0）
for _i in range(MODEL.ngeom):
    if MODEL.geom_contype[_i] != 0 and MODEL.body(MODEL.geom_bodyid[_i]).name in (
            "gripper", "moving_jaw_so101_v1"):
        MODEL.geom_friction[_i] = [JAW_FRICTION, 0.08, 0.002]
        MODEL.geom_condim[_i] = 4
        MODEL.geom_solref[_i] = [0.004, 1.0]
        MODEL.geom_solimp[_i] = [0.95, 0.99, 0.001, 0.5, 2]


def tip_pos():
    return DATA.site("gripperframe").xpos.copy()


def cube_pos():
    return DATA.body("cube").xpos.copy()


def desired_frame(target_pos, pitch):
    """期望夹爪坐标系：x=前向(下俯 pitch)，z=颚口张开方向(水平切向)。"""
    radial = target_pos[:2] / max(np.linalg.norm(target_pos[:2]), 1e-6)
    f = np.array([np.cos(pitch) * radial[0], np.cos(pitch) * radial[1],
                  -np.sin(pitch)])
    a = np.array([-radial[1], radial[0], 0.0])  # 切向（颚口方向，腕滚转90°）
    y = np.cross(a, f)
    return np.column_stack([f, y, a])


def ik_dq(target_pos, target_pitch, gain_p=0.5, gain_o=0.5, max_dq=0.055):
    """位置 + 完整姿态的阻尼最小二乘 IK，返回 6 维关节增量（夹爪为 0）。"""
    jacp = np.zeros((3, MODEL.nv))
    jacr = np.zeros((3, MODEL.nv))
    mujoco.mj_jacSite(MODEL, DATA, jacp, jacr, MODEL.site("gripperframe").id)
    J = np.vstack([jacp[:, :5], 0.7 * jacr[:, :5]])
    R = DATA.site("gripperframe").xmat.reshape(3, 3)
    Rd = desired_frame(target_pos, target_pitch)
    # 姿态误差：前向轴 + 颚口轴的叉积
    e_o = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 2], Rd[:, 2]))
    err = np.concatenate([gain_p * (target_pos - tip_pos()),
                          0.7 * gain_o * e_o])
    dq5 = J.T @ np.linalg.solve(J @ J.T + 0.0015 * np.eye(6), err)
    dq = np.zeros(6)
    dq[:5] = np.clip(dq5, -max_dq, max_dq)
    return dq


def grasp_tip(cube_center, pitch=GRASP_PITCH):
    """方块中心位于夹爪坐标系 GRASP_LOCAL 处时，末端点应到的世界位置。"""
    Rd = desired_frame(cube_center, pitch)
    return cube_center - Rd @ GRASP_LOCAL


class Expert:
    """分阶段专家。step() 每控制步返回 (dq, stage_id, done)。"""

    STAGES = ["hover", "descend", "close", "lift", "carry", "place",
              "open", "retreat", "done"]

    def __init__(self, target_zone):
        self.target_zone = np.asarray(target_zone, dtype=float)  # (x, y)
        self.stage = 0
        self.t_stage = 0
        self.grasp_point = None

    def _advance(self):
        self.stage += 1
        self.t_stage = 0

    def step(self):
        name = self.STAGES[self.stage]
        self.t_stage += 1
        cube = cube_pos()
        tip = tip_pos()
        dq = np.zeros(6)
        grip_q = DATA.qpos[5]

        if name == "hover":
            goal = grasp_tip(cube) + np.array([0, 0, 0.11])
            dq = ik_dq(goal, GRASP_PITCH)
            dq[5] = np.clip(GRIP_OPEN - grip_q, -0.08, 0.08)
            if (np.linalg.norm(goal - tip) < 0.02 and self.t_stage > 10) \
                    or self.t_stage > 90:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            goal = grasp_tip(self.grasp_point)
            dq = ik_dq(goal, GRASP_PITCH, gain_p=0.5, max_dq=0.04)
            dq[5] = np.clip(GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.010 or self.t_stage > 130:
                self._advance()
        elif name == "close":
            goal = grasp_tip(self.grasp_point)
            dq = ik_dq(goal, GRASP_PITCH, gain_p=0.3, max_dq=0.02)
            dq[5] = -GRIP_CLOSE_RATE if grip_q > GRIP_CLOSE else 0.0
            if self.t_stage > 60:  # 闭合约 3s 后抬起
                self._advance()
        elif name == "lift":
            # 保持抓取姿态竖直抬起，避免姿态变化导致滑脱
            goal = grasp_tip(self.grasp_point) + np.array([0, 0, 0.15])
            dq = ik_dq(goal, GRASP_PITCH, gain_p=0.3, max_dq=0.025)
            dq[5] = -0.03 if grip_q > GRIP_CLOSE else 0.0
            if cube[2] > 0.12 or self.t_stage > 90:
                self.carry_from = tip.copy()
                self._advance()
        elif name == "carry":
            # 圆弧搬运：柱坐标插值到目标区上方，全程保持抓取俯仰角
            dest = grasp_tip(np.array([self.target_zone[0],
                                       self.target_zone[1], 0.018])) \
                + np.array([0, 0, 0.15])
            T = 170
            u = min(self.t_stage / T, 1.0)
            u = u * u * (3 - 2 * u)
            a, b = self.carry_from, dest
            ra, rb = np.linalg.norm(a[:2]), np.linalg.norm(b[:2])
            tha, thb = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
            r = (1 - u) * ra + u * rb
            th = (1 - u) * tha + u * thb
            goal = np.array([r * np.cos(th), r * np.sin(th),
                             (1 - u) * a[2] + u * b[2]])
            dq = ik_dq(goal, GRASP_PITCH, gain_p=0.55, max_dq=0.04)
            dq[5] = -0.03 if grip_q > GRIP_CLOSE else 0.0
            if self.t_stage > T + 25:
                self._advance()
        elif name == "place":
            # 视觉伺服：按方块实际位置修正末端目标，消除抓取偏移
            base_goal = grasp_tip(np.array([self.target_zone[0],
                                            self.target_zone[1], 0.018]))
            corr = np.clip(self.target_zone - cube[:2], -0.05, 0.05)
            goal = np.array([tip[0] + 0.85 * corr[0],
                             tip[1] + 0.85 * corr[1], base_goal[2]])
            dq = ik_dq(goal, GRASP_PITCH, gain_p=0.4, max_dq=0.032)
            dq[5] = -0.03 if grip_q > GRIP_CLOSE else 0.0
            if (cube[2] < 0.03 and np.linalg.norm(corr) < 0.02
                    and self.t_stage > 25) or self.t_stage > 100:
                self._advance()
        elif name == "open":
            dq[5] = 0.07 if grip_q < GRIP_OPEN else 0.0
            if self.t_stage > 25:
                self._advance()
        elif name == "retreat":
            goal = grasp_tip(np.array([self.target_zone[0],
                                       self.target_zone[1], 0.018])) \
                + np.array([0, 0, 0.18])
            dq = ik_dq(goal, GRASP_PITCH)
            dq[5] = np.clip(GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.03 or self.t_stage > 60:
                self._advance()
        return dq, self.stage, name == "done"


def reset_episode(cube_xy, rng=None, q_noise=0.0):
    mujoco.mj_resetData(MODEL, DATA)
    q0 = HOME.copy()
    if rng is not None and q_noise > 0:
        q0[:5] += rng.normal(0, q_noise, 5)
    DATA.qpos[:6] = q0
    DATA.ctrl[:6] = q0
    DATA.qpos[6:9] = [cube_xy[0], cube_xy[1], 0.018]
    DATA.qpos[9:13] = [1, 0, 0, 0]
    mujoco.mj_forward(MODEL, DATA)
    return q0


def run_expert(cube_xy, target_zone, rng=None, record=None):
    """跑一集专家，返回指标 dict。record: 可选回调(step, stage, dq)。"""
    q_des = reset_episode(cube_xy, rng=rng, q_noise=0.05)
    expert = Expert(target_zone)
    max_cube_z = 0.0
    lifted = False
    for step in range(600):
        dq, stage, done = expert.step()
        if record is not None:
            record(step, stage, dq)
        q_des = np.clip(q_des + dq, Q_MIN, Q_MAX)
        q_des = np.clip(q_des, DATA.qpos[:6] - 0.18, DATA.qpos[:6] + 0.18)
        DATA.ctrl[:6] = q_des
        for _ in range(STEPS_PER_CTRL):
            mujoco.mj_step(MODEL, DATA)
        max_cube_z = max(max_cube_z, float(cube_pos()[2]))
        if cube_pos()[2] > 0.018 + 0.05:
            lifted = True
        if done:
            break
    final = cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target_zone)))
    return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final, "steps": step + 1}


def random_layout(rng):
    cube_xy = np.array([rng.uniform(0.23, 0.33), rng.uniform(-0.14, 0.14)])
    side = -1.0 if cube_xy[1] >= 0 else 1.0
    target = np.array([rng.uniform(0.24, 0.32), side * rng.uniform(0.10, 0.17)])
    return cube_xy, target


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 20
    res = []
    for i in range(n):
        cube_xy, target = random_layout(rng)
        r = run_expert(cube_xy, target, rng=rng)
        res.append(r)
        print(f"ep{i:02d} cube={cube_xy.round(3)} target={target.round(3)} "
              f"lifted={r['lifted']} max_z={r['max_cube_z']:.3f} "
              f"place_err={r['place_err']:.3f} placed={r['placed']}")
    print(f"专家抓取成功率 {np.mean([r['lifted'] for r in res]):.0%}, "
          f"搬运成功率 {np.mean([r['placed'] for r in res]):.0%}")
