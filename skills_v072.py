"""笨笨 v0.7.2：hold 薄板（电路板）夹持修复 —— 夹厚度面/板边。

用户质问（2026-12-26）：hold 夹 100x70x8mm 薄板 0%（板宽超
颚口），为什么不能设计夹板厚度。根因是旧评估场景设计错误：
板平放、厚度竖直，夹爪沿水平切向闭合，等于夹 70-100mm 板宽。
真实第三只手场景：人递来电路板，夹爪应夹住板的两面
（厚度方向，标准 PCB 1.6mm），夹板边一小条，板身露在外面
供焊接。

颚口实测（make_scene_v072.py）：视觉网格指尖最小间隙 1.9mm，
但碰撞胶囊代理最小间隙 4.0mm，1.6mm 板在代理里夹不住。
v0.7.2 硬件修正（scene_v072.xml）：固定颚胶囊后移 2mm 与
视觉对齐 + 两颚指尖橡胶垫 18x22x2.2mm，q5=-0.12 时垫间隙
恰 1.6mm；可夹厚度约 0.8-3.2mm 常用 PCB。

技能接口变化（SKILL_SPECS_V072）：
- grasp_air 增加 object_type="pcb" 模式（grasp_board_air）：
  输入板尺寸/递板位姿（中心+俯仰）/插入深度，沿板面方向
  接近、板边插入垫间、慢闭合到厚度对应 q5、预紧伺服、
  递板者松手后撤退/移位。成功判据用本体信号（q5 停在
  厚度对应角附近 = 夹住薄板；空夹 q5 会闭到 -0.16 以下），
  不再用方块的 q5>GRIP_CLOSE+0.03 判据。
- hold 增加夹持伺服：板模式下全程保持 q_des[5]=夹紧目标
  （接触角-预紧量），不再斜坡压紧到 -0.17（会挤出薄板）；
  焊接扰动力作用于板身（力+力矩），非夹爪。
- 方块模式行为与 v0.7.1 一致（组合链回归验证垫的影响）。

观测/特权说明：递板位姿由大脑以结构化参数给出（名义位姿），
仿真中实际板位姿带抖动/摆动（递板者手晃），控制器只用名义
位姿 + 本体感知；板边视觉定位（腕部相机看板边）是后续项，
与 grasp_air 方块视觉高度偏差同属已知差距，如实记录。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v072.xml")
import copy
import time

import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v071 as SK1

# expert_grasp 导入时把颚部摩擦统一改 4.0（方块仿真补偿）；
# 橡胶垫恢复真实量级摩擦/柔软度
for _name in ("pad_fixed_jaw", "pad_moving_jaw"):
    if _name not in [E.MODEL.geom(i).name
                     for i in range(E.MODEL.ngeom)]:
        continue  # v0.7.3 横纹垫场景无光滑垫 geom
    _gid = E.MODEL.geom(_name).id
    E.MODEL.geom_friction[_gid] = [1.2, 0.05, 0.001]
    E.MODEL.geom_condim[_gid] = 4
    E.MODEL.geom_solref[_gid] = [0.01, 1.0]
    E.MODEL.geom_solimp[_gid] = [0.9, 0.95, 0.001, 0.5, 2]

# 垫间隙标定（make_scene_v072 实测）：q5=-0.12 -> 1.6mm，
# 斜率约 66mm/rad（q5 -0.175..0 区间）
PAD_GAP_SLOPE_MM = 66.0
FIXED_PAD_FACE_Z_MM = 0.8     # 固定垫内侧面 gripperframe z
GRIP_PRELOAD_RAD = 0.002      # 预紧量：kp=998，2mrad 误差约 2Nm
# 夹紧力矩（垫面法向力约 25N 量级）；再大只会挤出/弹飞薄板


def q5_for_thickness(thick_mm):
    """板厚 -> 垫面恰接触板两面时的 q5。"""
    return -0.12 + (thick_mm - 1.6) / PAD_GAP_SLOPE_MM


def pad_gap_mm(q5):
    return 1.6 + (q5 + 0.12) * PAD_GAP_SLOPE_MM


# ------------------------------------------------------------ 板/方块模式
_CUBE = {"size": np.array([0.018, 0.018, 0.018]), "mass": 0.03,
         "inertia": np.array([6.48e-06] * 3),
         "friction": np.array([4.0, 0.1, 0.005]),
         "rgba": np.array([0.10, 0.62, 0.92, 1.0])}


def _set_geom_size(gid, half):
    """改 geom 尺寸必须同步 aabb/rbound，否则宽相位仍按旧尺寸
    过滤接触（v0.7 薄板评估运行时改尺寸未更新，板边接触被
    过滤也是夹持 0% 的隐藏因素之一）。"""
    E.MODEL.geom_size[gid] = half
    E.MODEL.geom_aabb[gid] = np.concatenate([[0, 0, 0], half])
    E.MODEL.geom_rbound[gid] = float(np.linalg.norm(half))


def set_cube_mode():
    gid = E.MODEL.geom("cube_geom").id
    bid = E.MODEL.body("cube").id
    _set_geom_size(gid, _CUBE["size"])
    E.MODEL.body_mass[bid] = _CUBE["mass"]
    E.MODEL.body_inertia[bid] = _CUBE["inertia"]
    E.MODEL.geom_friction[gid] = _CUBE["friction"]
    mid = E.MODEL.geom_matid[gid]
    if mid >= 0:
        E.MODEL.mat_rgba[mid] = _CUBE["rgba"]
    mujoco.mj_setConst(E.MODEL, E.DATA)


def board_mass_kg(long_mm, short_mm, thick_mm):
    """FR4 密度 1850kg/m3 + 元器件附加（约 +40% 或至少 +4g）。"""
    vol = long_mm * short_mm * thick_mm * 1e-9
    return max(1850.0 * vol * 1.4, 1850.0 * vol + 0.004)


def set_board_mode(long_mm, short_mm, thick_mm):
    """板局部轴：x=短边，y=长边，z=厚度（法向）。"""
    gid = E.MODEL.geom("cube_geom").id
    bid = E.MODEL.body("cube").id
    half = np.array([short_mm, long_mm, thick_mm]) / 2000.0
    _set_geom_size(gid, half)
    m = board_mass_kg(long_mm, short_mm, thick_mm)
    E.MODEL.body_mass[bid] = m
    # 长方体转动惯量（全尺寸 a,b,c）
    a, b, c = 2 * half
    E.MODEL.body_inertia[bid] = m / 12.0 * np.array(
        [b * b + c * c, a * a + c * c, a * a + b * b])
    E.MODEL.geom_friction[gid] = [1.0, 0.05, 0.001]  # FR4-橡胶
    E.MODEL.geom_condim[gid] = 4
    E.MODEL.geom_solref[gid] = [0.01, 1.0]
    E.MODEL.geom_solimp[gid] = [0.9, 0.95, 0.001, 0.5, 2]
    mid = E.MODEL.geom_matid[gid]
    if mid >= 0:
        E.MODEL.mat_rgba[mid] = [0.05, 0.45, 0.25, 1.0]  # PCB 绿
    mujoco.mj_setConst(E.MODEL, E.DATA)
    return m


def board_frame(center, pitch_deg):
    """递板姿态基底：列 = [短边轴v, 长边轴u, 法向n]。
    与夹爪坐标系对齐：v=夹爪前向，u=夹爪y，n=颚口方向。"""
    return E.desired_frame(np.asarray(center, float),
                           np.radians(pitch_deg))


def board_quat(center, pitch_deg, jitter_rot=None):
    R = board_frame(center, pitch_deg)
    if jitter_rot is not None:
        R = jitter_rot @ R
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.ravel())
    return quat


class BoardPresenter:
    """递板者手持建模：运动学悬持 + 手晃摆动 + 位姿抖动。
    控制器只知各义位姿，实际位姿 = 名义 + jitter。"""

    def __init__(self, spec, rng=None):
        self.spec = spec
        self.released = False
        self.t = 0.0
        rng = rng or np.random.default_rng()
        # 抖动在板坐标系定义：x=短边 y=长边 z=法向（最敏感）
        jitter_local = rng.normal(
            0, spec.get("pos_jitter_m", 0.003), 3)
        jitter_local[2] = rng.normal(
            0, spec.get("normal_jitter_m", 0.0015))
        self.pos_jitter = board_frame(
            spec["center"], spec["pitch_deg"]) @ jitter_local
        ang = rng.normal(0, np.radians(spec.get("ang_jitter_deg", 2.5)))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        self.jitter_rot = np.eye(3) + np.sin(ang) * K \
            + (1 - np.cos(ang)) * (K @ K)
        self.sway_amp = spec.get("sway_amp_m", 0.003)
        self.sway_freq = rng.uniform(0.5, 1.2)
        self.sway_phase = rng.uniform(0, 2 * np.pi, 3)
        self.compliant = False
        self.apply()

    def pose_at(self, t):
        sway = self.sway_amp * np.sin(
            2 * np.pi * self.sway_freq * t + self.sway_phase)
        return self.spec["center"] + self.pos_jitter + sway

    def apply(self, dt=0.0):
        if self.released:
            return
        self.t += dt
        if self.compliant:
            # 人手柔顺：弹簧悬持，垫推板时板可移位贴固定垫，
            # 不与运动学悬持对抗穿透蓄力（松手弹飞根源）
            bid = E.MODEL.body("cube").id
            pos_nom = self.pose_at(self.t)
            force = 100.0 * (pos_nom - E.cube_pos()) \
                - 2.0 * E.DATA.qvel[6:9]
            R_nom = self.jitter_rot @ board_frame(
                self.spec["center"], self.spec["pitch_deg"])
            R_cur = E.DATA.xmat[bid].reshape(3, 3)
            e_o = 0.5 * sum(np.cross(R_cur[:, i], R_nom[:, i])
                            for i in range(3))
            torque = 0.05 * e_o - 0.0005 * E.DATA.qvel[9:12]
            E.DATA.xfrc_applied[bid, :3] = force
            E.DATA.xfrc_applied[bid, 3:] = torque
            return
        E.DATA.qpos[6:9] = self.pose_at(self.t)
        E.DATA.qpos[9:13] = board_quat(
            self.spec["center"], self.spec["pitch_deg"], self.jitter_rot)
        E.DATA.qvel[6:12] = 0.0

    def set_compliant(self):
        self.compliant = True

    def release(self):
        self.released = True
        E.DATA.xfrc_applied[E.MODEL.body("cube").id] = 0.0


def sample_board_spec(rng, size_mm=(100, 70, 1.6)):
    """随机递板位姿：中心半径 0.24-0.32m、高度 0.15-0.24m、
    俯仰 30-55°（板面朝侧前方，焊接可达）。"""
    r = rng.uniform(0.24, 0.32)
    th = rng.uniform(-0.6, 0.6)
    center = np.array([r * np.cos(th), r * np.sin(th),
                       rng.uniform(0.15, 0.24)])
    return {"size_mm": tuple(size_mm), "center": center,
            "pitch_deg": float(rng.uniform(30, 55)),
            "insertion_mm": 15.0,
            "pos_jitter_m": 0.003, "normal_jitter_m": 0.0015,
            "ang_jitter_deg": 2.5, "sway_amp_m": 0.003}


SKILL_SPECS_V072 = copy.deepcopy(SK.SKILL_SPECS)
SKILL_SPECS_V072["grasp_air"]["description"] += \
    "；object_type=pcb 时夹电路板厚度面/板边（橡胶垫，板厚0.8-3.2mm）"
SKILL_SPECS_V072["grasp_air"]["parameters"]["properties"].update({
    "object_type": {"type": "string", "enum": ["cube", "pcb"],
                    "default": "cube"},
    "board_size_mm": {"type": "array",
                      "description": "[长,短,厚]mm，如[100,70,1.6]"},
    "insertion_mm": {"type": "number", "default": 15.0,
                     "description": "板边插入颚口深度（垫覆盖18mm）"}})
SKILL_SPECS_V072["hold"]["description"] += \
    "；板模式夹持伺服保持预紧、焊接扰动力作用于板身"
SKILL_SPECS_V072["hold"]["parameters"]["properties"].update({
    "grip_preload_rad": {"type": "number", "default": GRIP_PRELOAD_RAD}})


class CerebellumV072(SK1.CerebellumV071):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.board_mode = False
        self.board_spec = None
        self.grip_ctrl_target = None   # 板夹持 ctrl 目标 q5
        self.presenter = None

    # ------------------------------------------------------------ 执行
    def _execute(self, dq, stage_name, obs=None):
        # 递板者悬持与 air_hold 同步推进（父类只处理 air_hold）
        if self.presenter is not None and not self.presenter.released:
            orig = self.air_hold
            self.air_hold = self.presenter
            try:
                super()._execute(dq, stage_name, obs=obs)
            finally:
                self.air_hold = orig
        else:
            super()._execute(dq, stage_name, obs=obs)

    def _grip_dq(self):
        """板夹持伺服：q_des[5] 保持夹紧目标（预紧力恒定）。"""
        if self.grip_ctrl_target is None:
            return -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
        # 力限：q_des 不低于实际 q5-3mrad（kp998 下约 3Nm 上限），
        # 防 ctrl 跑太前、接触穿透蓄力弹飞薄板
        des = max(self.grip_ctrl_target, float(E.DATA.qpos[5]) - 0.003)
        return float(np.clip(des - self.q_des[5], -0.01, 0.01))

    def board_local(self):
        """板中心在 gripperframe 中的位置（评估/判据用）。"""
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        return R.T @ (E.cube_pos() - E.tip_pos())

    def board_expected_local(self, spec):
        long_mm, short_mm, thick_mm = spec["size_mm"]
        return np.array([
            -spec.get("insertion_mm", 15.0) / 1000.0 + short_mm / 2000.0,
            0.0,
            (FIXED_PAD_FACE_Z_MM + thick_mm / 2.0) / 1000.0])

    # ------------------------------------------------------------ IK
    def solve_q_for_tip(self, goal, pitch_deg, q_ref=None):
        """数值 IK：末端位置(mm级)+姿态，关节限位+分支正则。
        现有 ik_dq 阻尼最小二乘在切向误差上与姿态项抵消，
        停在 6.7mm 误差（方块可容忍，夹 1.6mm 板不可），故板
        模式用 least_squares 求目标关节角再走关节轨迹。"""
        from scipy.optimize import least_squares
        goal = np.asarray(goal, float)
        Rd = E.desired_frame(goal, np.radians(pitch_deg))
        q_ref = (E.DATA.qpos[:5].copy() if q_ref is None
                 else np.asarray(q_ref, float)[:5])
        fk = mujoco.MjData(E.MODEL)
        fk.qpos[:] = E.DATA.qpos[:]

        def resid(q5j):
            fk.qpos[:5] = q5j
            mujoco.mj_forward(E.MODEL, fk)
            tip = fk.site("gripperframe").xpos
            R = fk.site("gripperframe").xmat.reshape(3, 3)
            e_o = 0.5 * (np.cross(R[:, 0], Rd[:, 0])
                         + np.cross(R[:, 2], Rd[:, 2]))
            return np.concatenate([(tip - goal) / 0.001,
                                   e_o / 0.01,
                                   (q5j - q_ref) / 0.8])

        sol = least_squares(
            resid, np.clip(q_ref, E.Q_MIN[:5] + 0.02,
                           E.Q_MAX[:5] - 0.02),
            bounds=(E.Q_MIN[:5] + 0.01, E.Q_MAX[:5] - 0.01),
                            xtol=1e-10, ftol=1e-10)
        fk.qpos[:5] = sol.x
        mujoco.mj_forward(E.MODEL, fk)
        err = float(np.linalg.norm(
            fk.site("gripperframe").xpos - goal))
        return sol.x, err

    def drive_q(self, q_goal5, grip_q, steps, stage, max_dq=0.05):
        """关节空间平滑轨迹到 q_goal5；grip_q=None 时夹持伺服。"""
        q_start = E.DATA.qpos[:5].copy()
        for t in range(1, steps + 31):
            u = min(t / steps, 1.0)   # 末尾 30 步到位沉降
            u = u * u * (3 - 2 * u)
            q_interp = (1 - u) * q_start + u * q_goal5
            dq = np.zeros(6)
            dq[:5] = np.clip((q_interp - E.DATA.qpos[:5]) * 0.6,
                             -max_dq, max_dq)
            dq[5] = np.clip(grip_q - self.q_des[5], -0.06, 0.06) \
                if grip_q is not None else self._grip_dq()
            self.current_skill, self.current_stage = "grasp_air", stage
            self._execute(dq, stage)
        return float(np.max(np.abs(q_goal5 - E.DATA.qpos[:5])))

    # ------------------------------------------------------------ 夹板
    def grasp_board_air(self, spec, presenter=None, rng=None,
                        timeout_steps=620):
        """接递来的电路板：夹厚度面/板边，停到撤退位。

        spec: size_mm/center/pitch_deg/insertion_mm（名义递板位姿）
        presenter: 仿真递板者（实际位姿带抖动）；真机为 None，
        板由人手持，控制器只用名义位姿+本体感知。
        插入时板面与固定垫留 0.8mm 法向间隙（间隙太大会在
        递板者松手后、预紧闭合前掉板；太小插入刮擦），活动垫
        接触板面后力限预紧，递板者再松手。
        """
        t0, tw = self.step_count, time.time()
        long_mm, short_mm, thick_mm = spec["size_mm"]
        set_board_mode(long_mm, short_mm, thick_mm)
        self.board_mode = True
        self.board_spec = spec
        self.presenter = presenter
        center = np.asarray(spec["center"], float)
        pitch_deg = spec["pitch_deg"]
        R = board_frame(center, pitch_deg)
        local = self.board_expected_local(spec)
        clearance = spec.get("clearance_mm", 0.8) / 1000.0
        local_adv = local + np.array([0, 0, clearance])
        tip_goal = center - R @ local_adv
        radial = center[:2] / max(np.linalg.norm(center[:2]), 1e-6)
        pre_goal = tip_goal - np.array(
            [radial[0] * 0.07, radial[1] * 0.07, -0.02])
        q_contact = q5_for_thickness(thick_mm)
        q_open = 0.45     # 垫间隙约 40mm，板+抖动可插入

        # 0) 标准观测位（消除起始构型分布偏移，同 grasp_air）
        self.search_observe()
        # 1) 数值 IK 求预备/插入/撤退关节角
        q_pre, ik_err_pre = self.solve_q_for_tip(pre_goal, pitch_deg)
        q_final, ik_err = self.solve_q_for_tip(
            tip_goal, pitch_deg, q_ref=q_pre)
        retreat_goal = tip_goal - R[:, 0] * 0.05 \
            + np.array([0, 0, 0.04])
        q_retreat, _ = self.solve_q_for_tip(
            retreat_goal, pitch_deg, q_ref=q_final)
        # 2) 接近预备位 -> 沿板面推进板边插入垫间
        self.drive_q(q_pre, q_open, 90, "board_approach")
        self.drive_q(q_final, q_open, 90, "board_advance",
                     max_dq=0.035)
        advance_err = float(np.linalg.norm(tip_goal - E.tip_pos()))
        local_adv_now = self.board_local()
        # 3) 慢闭合：活动垫接触板面（q5 到接触角+间隙对应角）；
        # 递板者手部柔顺，板可被垫推贴固定垫
        if self.presenter is not None:
            self.presenter.set_compliant()
        q_touch = q_contact + clearance * 1000.0 / PAD_GAP_SLOPE_MM
        stall = 0
        prev_q5 = float(E.DATA.qpos[5])
        for t in range(140):
            dq = np.zeros(6)
            dq[:5] = np.clip((q_final - E.DATA.qpos[:5]) * 0.5,
                             -0.02, 0.02)
            dq[5] = -0.004 if self.q_des[5] > max(q_touch - 0.01, float(E.DATA.qpos[5]) - 0.003) else 0.0
            self.current_skill, self.current_stage = \
                "grasp_air", "board_close"
            self._execute(dq, "board_close")
            q5 = float(E.DATA.qpos[5])
            if q5 <= q_touch + 0.004:
                break
            if abs(q5 - prev_q5) < 0.0008 and t > 15:
                stall += 1
                if stall > 12:
                    break
            else:
                stall = 0
            prev_q5 = q5
        q5_touch = float(E.DATA.qpos[5])
        # 4) 力限预紧（q_des 不跑太前，防穿透蓄力弹飞），
        # 递板者松手后继续保持夹持伺服沉降。
        grip_start = float(self.q_des[5])
        grip_final = q_contact - GRIP_PRELOAD_RAD
        for t in range(1, 81):
            if t == 31 and self.presenter is not None:
                self.presenter.release()
            u = min(t / 30.0, 1.0)
            self.grip_ctrl_target = grip_start + u * (
                grip_final - grip_start)
            dq = np.zeros(6)
            dq[:5] = np.clip((q_final - E.DATA.qpos[:5]) * 0.5,
                             -0.02, 0.02)
            dq[5] = self._grip_dq()
            self.current_skill, self.current_stage = \
                "grasp_air", "board_settle"
            self._execute(dq, "board_settle")
        q5_clamp = float(E.DATA.qpos[5])
        # 5) 撤退验证持板
        self.drive_q(q_retreat, None, 80, "board_retreat",
                     max_dq=0.04)
        q5 = float(E.DATA.qpos[5])
        # 本体判据：预紧后 q5 停在厚度接触角附近（空夹会闭到
        # 目标角 q_contact-预紧量以下，差 >8mrad 可分辨）
        holding = q_contact - 0.008 < q5 < q_contact + 0.025
        local_now = self.board_local()
        slip = float(np.linalg.norm(local_now - local))
        self.presenter = None
        return self._result(
            "grasp_air", "success" if holding else "failed", t0, tw,
            reason=None if holding else "board_empty_grasp",
            object_type="pcb", board_size_mm=list(spec["size_mm"]),
            q5_touch=q5_touch, q5_clamp=q5_clamp, q5=q5,
            q_contact=q_contact, ik_err_m=ik_err,
            advance_err_m=advance_err,
            local_advance_m=[float(v) for v in local_adv_now],
            board_slip_m=slip,
            board_local_m=[float(v) for v in local_now])

    def hold(self, drag_to_q=None, stiffness=0.6, hold_steps=120,
             disturb_force=None, disturb_steps=30,
             disturb_torque=None):
        """板模式：夹持伺服全程保持 + 扰动力作用于板身；
        方块模式走 v0.7 原逻辑。"""
        if not self.board_mode:
            return super(SK1.CerebellumV071, self).hold(
                drag_to_q=drag_to_q, stiffness=stiffness,
                hold_steps=hold_steps, disturb_force=disturb_force,
                disturb_steps=disturb_steps)
        t0, tw = self.step_count, time.time()
        teach_traj = []
        if drag_to_q is not None:
            drag_to_q = np.clip(np.asarray(drag_to_q, float),
                                E.Q_MIN, E.Q_MAX)
            drag_to_q[5] = E.DATA.qpos[5]  # 掰动不改夹爪角
            q_start = E.DATA.qpos[:6].copy()
            steps = 90
            for t in range(1, steps + 1):
                u = t / steps
                u = u * u * (3 - 2 * u)
                q_goal = (1 - u) * q_start + u * drag_to_q
                dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.35,
                             -0.04, 0.04)
                dq[5] = self._grip_dq()
                self._act_dq(dq, "hold_teach", "hold")
                teach_traj.append(E.DATA.qpos[:6].copy())
            for t in range(25):
                dq = np.clip((drag_to_q - E.DATA.qpos[:6]) * 0.35,
                             -0.04, 0.04)
                dq[5] = self._grip_dq()
                self._act_dq(dq, "hold_teach", "hold")
                teach_traj.append(E.DATA.qpos[:6].copy())
        q_hold = E.DATA.qpos[:6].copy()
        self.q_hold = q_hold
        cube_id = E.MODEL.body("cube").id
        local0 = self.board_local()
        max_dev = 0.0
        drift = 0.0
        max_slip = 0.0
        for t in range(hold_steps):
            if disturb_force is not None \
                    and hold_steps // 3 <= t < hold_steps // 3 + disturb_steps:
                E.DATA.xfrc_applied[cube_id, :3] = disturb_force
                if disturb_torque is not None:
                    E.DATA.xfrc_applied[cube_id, 3:] = disturb_torque
            else:
                E.DATA.xfrc_applied[cube_id] = 0.0
            dq = np.clip((q_hold - E.DATA.qpos[:6]) * stiffness,
                         -0.07, 0.07)
            dq[5] = self._grip_dq()
            self._act_dq(dq, "hold_lock", "hold")
            dev = float(np.max(np.abs(E.DATA.qpos[:5] - q_hold[:5])))
            max_dev = max(max_dev, dev)
            if disturb_force is None:
                drift = max(drift, dev)
            max_slip = max(max_slip, float(np.linalg.norm(
                self.board_local() - local0)))
        E.DATA.xfrc_applied[cube_id] = 0.0
        # 恢复观察 25 步
        for t in range(25):
            dq = np.clip((q_hold - E.DATA.qpos[:6]) * stiffness,
                         -0.07, 0.07)
            dq[5] = self._grip_dq()
            self._act_dq(dq, "hold_lock", "hold")
        recovery_err = float(np.max(np.abs(
            E.DATA.qpos[:5] - q_hold[:5])))
        slip = float(np.linalg.norm(self.board_local() - local0))
        q5 = float(E.DATA.qpos[5])
        ok = recovery_err < 0.03 and slip < 0.01
        return self._result(
            "hold", "success" if ok else "failed", t0, tw,
            q_hold=[float(v) for v in q_hold],
            drift_rad=round(float(drift), 4),
            max_deviation_rad=round(float(max_dev), 4),
            recovery_err_rad=round(recovery_err, 4),
            board_slip_m=slip, board_max_slip_m=max_slip, q5=q5,
            stiffness=stiffness,
            teach_trajectory_len=len(teach_traj))
