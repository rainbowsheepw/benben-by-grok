"""笨笨 v0.7 双抓取技能：地面抓取 / 空中抓取（交接）。

用户补充（2026-12-26）：抓取应该有两个——
1. grasp_ground(target, end_pose)：从地面抓取，停到指定位置和角度；
2. grasp_air(target, end_pose)：从空中抓取（别人递东西/交接），
   停到指定位置和角度。
两技能接口统一：输入目标 + 结束位姿（方块中心位置 xyz + 夹爪
俯仰角 pitch），输出结构化成功/失败状态。

空中场景建模：物体被递物者手持悬在空中（运动学悬持 + 轻微摆动
扰动 + 随机朝向），机器人从自身一侧水平接近（pitch~20°，与地面
抓取 68° 下俯不同），不越过物体向递物者方向冲（预留安全距离），
夹爪闭合后递物者释放，机器人带物移动到结束位姿。

本文件含两技能的专家控制器（示范采集/DAgger 标签用，可用真值）
与场景采样；策略观测只用腕部 v3 视觉估计 + 本体感知 + 结束位姿。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import numpy as np

import expert_grasp as E
import env_v05 as V
import train_v05 as T

def air_pitch_for_height(z):
    """空中接近俯仰角随高度自适应：腕关节限位决定高处不能大俯仰
    （z=0.10 时 68°，z=0.26 时约 28°，水平斜下接近）。"""
    return np.radians(float(np.clip(68 - (z - 0.10) * 250, 25, 68)))
# 策略观测阶段 one-hot 映射（与 v0.6.1 47 维观测兼容）
ONEHOT_STAGE = {"hover": "hover", "descend": "descend", "close": "close",
                "lift": "lift", "move_end": "lift",
                "approach": "hover", "advance": "descend",
                "hold": "place", "open": "open", "retreat": "retreat",
                "done": "retreat"}


def sample_end_pose(rng):
    """结束位姿：方块中心位置 + 夹爪俯仰角。"""
    r = rng.uniform(0.18, 0.36)
    th = rng.uniform(-1.0, 1.0)
    return {"pos": np.array([r * np.cos(th), r * np.sin(th),
                             rng.uniform(0.12, 0.30)]),
            "pitch_deg": float(rng.uniform(25, 80))}


def carry_ready_end_pose(cube_xy):
    """组合链默认结束位姿：方块上方搬运就绪（与 v0.6.1 lift 终点一致）。"""
    return {"pos": np.array([cube_xy[0], cube_xy[1], 0.17]),
            "pitch_deg": 68.0}


def make_obs_grasp(stage_name, attempts, cube_est, target_est, obs_est,
                   cube_vel, end_pose):
    """47 维基础观测 + 结束位姿特征 [end_pos-tip(3), end_pitch_rad]。"""
    base = T.make_obs(T.STAGES.index(ONEHOT_STAGE[stage_name]), attempts,
                      cube_est, target_est, obs_est, cube_vel)
    end_feat = np.concatenate([np.asarray(end_pose["pos"], dtype=float)
                               - E.tip_pos(),
                               [np.radians(end_pose["pitch_deg"])]])
    return np.concatenate([base, end_feat])


def pitch_of_gripper():
    """当前夹爪前向轴下俯角（度）。"""
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    return float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))


# ------------------------------------------------------------ 地面专家
class ExpertGraspGround:
    STAGES = ["hover", "descend", "close", "lift", "move_end", "done"]

    def __init__(self, obstacles, end_pose):
        self.obstacles = obstacles
        self.end_pose = end_pose
        self.stage = 0
        self.t_stage = 0
        self.grasp_point = None
        max_h = max([o["h"] for o in obstacles], default=0.0)
        self.safe_z = float(np.clip(max_h + 0.07, 0.21, 0.26))

    def _advance(self):
        self.stage += 1
        self.t_stage = 0

    def step(self):
        name = self.STAGES[self.stage]
        self.t_stage += 1
        cube, tip = E.cube_pos(), E.tip_pos()
        grip_q = E.DATA.qpos[5]
        pitch = E.GRASP_PITCH
        dq = np.zeros(6)
        if name == "hover":
            goal = E.grasp_tip(cube)
            goal[2] = self.safe_z if np.linalg.norm(
                tip[:2] - cube[:2]) > 0.045 else goal[2] + 0.11
            dq = E.ik_dq(goal, pitch)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if (np.linalg.norm(goal - tip) < 0.022 and self.t_stage > 10
                    and goal[2] < self.safe_z - 0.01) \
                    or self.t_stage > 140:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            goal = E.grasp_tip(self.grasp_point)
            dq = E.ik_dq(goal, pitch, gain_p=0.5, max_dq=0.04)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.010 or self.t_stage > 150:
                self._advance()
        elif name == "close":
            dq = E.ik_dq(E.grasp_tip(self.grasp_point), pitch,
                         gain_p=0.3, max_dq=0.02)
            dq[5] = -0.02 if grip_q > E.GRIP_CLOSE else 0.0
            if self.t_stage > 60:
                self._advance()
        elif name == "lift":
            goal = E.grasp_tip(self.grasp_point) + np.array([0, 0, 0.15])
            dq = E.ik_dq(goal, pitch, gain_p=0.35, max_dq=0.03)
            dq[5] = -0.025 if grip_q > E.GRIP_CLOSE else 0.0
            if cube[2] > 0.12 or self.t_stage > 130:
                self._advance()
        elif name == "move_end":
            ep = self.end_pose
            goal = E.grasp_tip(np.asarray(ep["pos"], dtype=float),
                               np.radians(ep["pitch_deg"]))
            dq = E.ik_dq(goal, np.radians(ep["pitch_deg"]),
                         gain_p=0.45, max_dq=0.04)
            dq[5] = -0.025 if grip_q > E.GRIP_CLOSE else 0.0
            if (np.linalg.norm(goal - tip) < 0.015 and self.t_stage > 15) \
                    or self.t_stage > 140:
                self._advance()
        return dq, name, name == "done"


# ------------------------------------------------------------ 空中专家
def sample_air_cube(rng):
    """空中交接物体位姿：悬持位置 + 随机朝向 + 摆动参数。"""
    r = rng.uniform(0.22, 0.34)
    th = rng.uniform(-0.85, 0.85)
    pos = np.array([r * np.cos(th), r * np.sin(th),
                    rng.uniform(0.13, 0.26)])
    yaw = rng.uniform(-np.pi, np.pi)
    tilt = rng.uniform(0, 0.3)
    # 四元数 wxyz：先 yaw 后绕切向倾斜（近似手持朝向）
    q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    ax = np.array([-np.sin(th), np.cos(th), 0.0])
    q_tilt = np.concatenate([[np.cos(tilt / 2)],
                             ax * np.sin(tilt / 2)])
    # q = q_yaw * q_tilt
    w1, x1, y1, z1 = q_yaw
    w2, x2, y2, z2 = q_tilt
    quat = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    return {"pos": pos, "quat": quat / np.linalg.norm(quat),
            "sway_amp": float(rng.uniform(0.0, 0.008)),
            "sway_freq": float(rng.uniform(0.5, 1.5)),
            "sway_phase": rng.uniform(0, 2 * np.pi, 3)}


class AirHold:
    """递物者手持建模：运动学悬持 + 摆动，release() 后物体自由。

    弹簧柔顺悬持试过（刚度60N/m）成功率更低（物体被颚部推偏/
    弹飞），故用运动学悬持：递物者稳稳托住，夹爪闭合后释放。
    """

    def __init__(self, air_cube):
        self.spec = air_cube
        self.released = False
        self.t = 0.0
        self.apply()

    def pose_at(self, t):
        s = self.spec
        sway = s["sway_amp"] * np.sin(
            2 * np.pi * s["sway_freq"] * t + s["sway_phase"])
        return s["pos"] + sway

    def apply(self, dt=0.0):
        if self.released:
            return
        self.t += dt
        E.DATA.qpos[6:9] = self.pose_at(self.t)
        E.DATA.qpos[9:13] = self.spec["quat"]
        E.DATA.qvel[6:12] = 0.0

    def release(self):
        self.released = True


class ExpertGraspAir:
    STAGES = ["approach", "advance", "close", "move_end", "done"]

    def __init__(self, end_pose, pitch_air=None):
        self.end_pose = end_pose
        self.pitch_air = pitch_air  # None=按物体高度自适应
        self.stage = 0
        self.t_stage = 0

    def _advance(self):
        self.stage += 1
        self.t_stage = 0

    def _approach_goal(self, cube):
        Rd = E.desired_frame(cube, self.pitch_air)
        return E.grasp_tip(cube, self.pitch_air) - Rd[:, 0] * 0.10

    def step(self):
        name = self.STAGES[self.stage]
        self.t_stage += 1
        cube, tip = E.cube_pos(), E.tip_pos()
        if self.pitch_air is None:
            self.pitch_air = air_pitch_for_height(cube[2])
        grip_q = E.DATA.qpos[5]
        dq = np.zeros(6)
        if name == "approach":
            # 水平接近预备位：物体靠机器人一侧 10cm，不越过物体
            goal = self._approach_goal(cube)
            dq = E.ik_dq(goal, self.pitch_air, gain_p=0.5, max_dq=0.05)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if (np.linalg.norm(goal - tip) < 0.02 and self.t_stage > 10) \
                    or self.t_stage > 140:
                self._advance()
        elif name == "advance":
            goal = E.grasp_tip(cube, self.pitch_air)
            dq = E.ik_dq(goal, self.pitch_air, gain_p=0.45, max_dq=0.03)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.018 or self.t_stage > 120:
                self._advance()
        elif name == "close":
            dq = E.ik_dq(E.grasp_tip(cube, self.pitch_air), self.pitch_air,
                         gain_p=0.3, max_dq=0.02)
            dq[5] = -0.02 if grip_q > E.GRIP_CLOSE else 0.0
            if self.t_stage > 60:
                self._advance()
        elif name == "move_end":
            ep = self.end_pose
            goal = E.grasp_tip(np.asarray(ep["pos"], dtype=float),
                               np.radians(ep["pitch_deg"]))
            dq = E.ik_dq(goal, np.radians(ep["pitch_deg"]),
                         gain_p=0.45, max_dq=0.04)
            dq[5] = -0.025 if grip_q > E.GRIP_CLOSE else 0.0
            if (np.linalg.norm(goal - tip) < 0.015 and self.t_stage > 15) \
                    or self.t_stage > 140:
                self._advance()
        return dq, name, name == "done"
