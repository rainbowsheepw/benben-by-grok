"""笨笨 v0.7 小脑技能化：一个模型一个技能，大脑像调用工具一样调度。

架构（用户 2026-12-25/26 定）：云端大模型 = 大脑（指令理解/任务
拆解/多步决策）；本地小脑 = 技能箱，每个技能只看腕部相机估计 +
本体感知完成单个明确任务。技能以工具接口暴露：参数 schema /
前置条件 / 成功判据 / 超时 / 结构化失败返回。

技能箱（10 个）：
- search_observe()            搜索观测（MLP）
- grasp_ground(target,end_pose) 地面抓取停到指定位置角度（MLP）
- grasp_air(target,end_pose)    空中抓取/接递物停到指定位姿（MLP）
- carry_avoid(dest)           持物避障搬运（MLP）
- place_ground(zone)          放置到桌面目标区（MLP）
- place_air(pose)             递给别人：空中交接位保持等取走（MLP）
- retry(reason,mode)          失败重试（调度技能，复用抓取模型）
- home()                      安全归位（轨迹规划，非学习模型）
- self_check()                自检+炫技表演（轨迹编排，非学习模型）
- hold()                      示教拖动+锁定保持（柔顺/位置保持）

学习技能观测：47 维（腕部 v3 视觉估计 + 本体感知 + 阶段 one-hot），
带结束位姿的技能另加 [end_pos-tip(3), end_pitch] 共 51 维。
无仿真特权信息；安全滤波（低空近障斥力）保留在执行层。
home/self_check 用确定性轨迹（安全/诊断类技能不适合学习模型）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import pickle
import time
from collections import deque

import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import train_v05 as T
import domain_randomization_v3 as DR3
import grasp_v07 as G
from wrist_camera_v3 import VisionTrackerV3, render_v3

T.VisionTracker = VisionTrackerV3
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = T.STAGES
MODEL_SKILLS = ["search_observe", "grasp_ground", "grasp_air",
                "carry_avoid", "place_ground", "place_air"]
HOME_Q = E.HOME.copy()
HOME_TIP = V.SEARCH_GOAL.copy()  # 观测/待机位末端点

_END_POSE_SCHEMA = {
    "type": "object",
    "properties": {
        "pos": {"type": "array", "description": "方块中心目标位置 xyz（米）"},
        "pitch_deg": {"type": "number",
                      "description": "结束时夹爪俯仰角（度，25-80）"}},
    "required": ["pos", "pitch_deg"]}

SKILL_SPECS = {
    "search_observe": {
        "description": "移动到观测位，用腕部相机定位目标方块与放置区",
        "parameters": {"type": "object", "properties": {
            "timeout_steps": {"type": "integer", "default": 90}},
            "required": []},
        "preconditions": ["无（任意姿态可调用）"],
        "success_criteria": "末端到达观测位（误差<5cm）且方块已被视觉定位",
        "timeout_steps": 90,
        "returns": "status/search_err_m/cube_est/target_est/steps"},
    "grasp_ground": {
        "description": "从桌面抓取物体，停到指定位置和角度",
        "parameters": {"type": "object", "properties": {
            "target": {"type": ["array", "null"], "default": None,
                       "description": "目标 xy；null=视觉估计方块位置"},
            "end_pose": _END_POSE_SCHEMA},
            "required": ["end_pose"]},
        "preconditions": ["方块在桌面且已被定位", "夹爪未持物"],
        "success_criteria": "方块被抓起并停到结束位姿（估计误差<6cm）",
        "timeout_steps": 620,
        "returns": "status/reason(empty_grasp)/end_err_est_m/pitch_deg/steps"},
    "grasp_air": {
        "description": "从空中抓取（接别人递的东西），停到指定位置和角度；"
                       "从机器人一侧斜下接近，不越过物体冲向递物者",
        "parameters": {"type": "object", "properties": {
            "target": {"type": ["array", "null"], "default": None,
                       "description": "空中物体位置；null=视觉估计"},
            "end_pose": _END_POSE_SCHEMA},
            "required": ["end_pose"]},
        "preconditions": ["物体被递物者悬持在空中（z 0.12-0.26m）",
                          "夹爪未持物"],
        "success_criteria": "物体被抓起并停到结束位姿（估计误差<6cm）",
        "timeout_steps": 620,
        "returns": "status/reason(empty_grasp)/end_err_est_m/pitch_deg/steps"},
    "carry_avoid": {
        "description": "持物避障搬运到放置区上方",
        "parameters": {"type": "object", "properties": {
            "dest": {"type": ["array", "null"], "default": None}},
            "required": []},
        "preconditions": ["抓取成功、夹爪持物"],
        "success_criteria": "到达放置区上方且物体未滑脱",
        "timeout_steps": 175,
        "returns": "status/reason(slip)/steps"},
    "place_ground": {
        "description": "放置到桌面目标区，松开撤退",
        "parameters": {"type": "object", "properties": {
            "zone": {"type": ["array", "null"], "default": None}},
            "required": []},
        "preconditions": ["carry_avoid 成功、物体在目标区上方"],
        "success_criteria": "物体落入目标区（估计误差<6cm）且已撤离",
        "timeout_steps": 225,
        "returns": "status/reason(slip/miss)/place_err_est_m/steps"},
    "place_air": {
        "description": "递给别人：夹着物体停到空中交接位姿，保持稳定"
                       "等待对方取走，检测到取走后松开撤退",
        "parameters": {"type": "object", "properties": {
            "pose": _END_POSE_SCHEMA,
            "hold_timeout_steps": {"type": "integer", "default": 300,
                                   "description": "等待取走超时（20Hz）"}},
            "required": ["pose"]},
        "preconditions": ["夹爪持物"],
        "success_criteria": "到达交接位姿（误差<6cm）、保持稳定、"
                            "取走后松开撤退",
        "timeout_steps": 700,
        "returns": "status/arrival_err_est_m/hold_std_m/taken/steps"},
    "retry": {
        "description": "抓取失败/滑脱后重新抓取（调度技能）",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "default": ""},
            "mode": {"type": "string", "enum": ["ground", "air"],
                     "default": "ground"},
            "end_pose": _END_POSE_SCHEMA},
            "required": ["end_pose"]},
        "preconditions": ["上一次抓取/搬运/放置返回 failed"],
        "success_criteria": "同对应抓取技能",
        "timeout_steps": 620,
        "returns": "同抓取技能，另带 attempt 序号"},
    "home": {
        "description": "从任意姿态安全归位到观测/待机位（避障、防自碰撞）",
        "parameters": {"type": "object", "properties": {
            "timeout_steps": {"type": "integer", "default": 220}},
            "required": []},
        "preconditions": ["夹爪未持物（持物时先 place）"],
        "success_criteria": "关节角到达 home 位姿（最大误差<0.08rad）",
        "timeout_steps": 220,
        "returns": "status/joint_err_rad/collision_steps/steps"},
    "hold": {
        "description": "第三只手：夹住递来的物体（如电路板）后进入柔顺"
                       "示教，人手动掰到合适角度，锁定保持不动供焊接/"
                       "操作；夹持力全程保持、抗操作扰动、可再次掰动"
                       "微调重新锁定；也是遥操作示教数据采集基础",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string",
                       "enum": ["teach", "lock", "release"],
                       "default": "teach"},
            "stiffness": {"type": "number", "default": 0.6,
                          "description": "保持刚度增益 0.1-1.0"}},
            "required": []},
        "preconditions": ["夹爪未持物或持物均可（示教拖动）"],
        "success_criteria": "锁定后姿态漂移<0.02rad、工件不滑移、"
                            "焊接扰动后恢复",
        "timeout_steps": 600,
        "returns": "status/q_hold/drift_rad/max_deviation_rad/"
                   "recovery_err_rad/teach_trajectory_len"},
    "self_check": {
        "description": "开机自检表演：逐关节全行程扫描+波浪联动+夹爪"
                       "节奏开合+腕部相机自检，输出每关节健康报告",
        "parameters": {"type": "object", "properties": {
            "show": {"type": "boolean", "default": True,
                     "description": "炫技编排（波浪联动/快速定位）"}},
            "required": []},
        "preconditions": ["夹爪未持物", "周围无障碍（自检幅度内）"],
        "success_criteria": "全部关节 pass/warn，无 fail",
        "timeout_steps": 900,
        "returns": "status/report{joint:pass/warn/fail}/camera/steps"},
}

# 阶段 -> (技能, onehot 阶段名)
STAGE_SKILL = {"search": "search_observe", "hover": "grasp_ground",
               "descend": "grasp_ground", "close": "grasp_ground",
               "lift": "grasp_ground", "move_end": "grasp_ground",
               "approach": "grasp_air", "advance": "grasp_air",
               "carry": "carry_avoid", "place": "place_ground",
               "open": "place_ground", "retreat": "place_ground",
               "hold": "place_air"}


def fast_predict(model, obs):
    """MLP 手写前向（sklearn predict 单样本开销大，评估/真机都受益）。"""
    if isinstance(model, dict):
        pol, sx, sy = model["policy"], model["scaler_x"], model["scaler_y"]
        x = (obs - sx.mean_) / sx.scale_
        for W, b in zip(pol.coefs_[:-1], pol.intercepts_[:-1]):
            x = np.maximum(x @ W + b, 0.0)
        y = x @ pol.coefs_[-1] + pol.intercepts_[-1]
        return y * sy.scale_ + sy.mean_
    return model.predict(obs[None])[0]


def load_skill_models(path=None):
    path = path or os.path.join(HERE, "skill_models_v0.7.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)["skills"]


class Cerebellum:
    """小脑运行时：持有环境状态，逐个执行大脑调用的技能。"""

    def __init__(self, models, target, obstacles, dr=None,
                 use_safety=True, record=None, rng=None, fault=None):
        self.models = models
        self.target = np.asarray(target, dtype=float)
        self.obstacles = obstacles
        self.dr = dr
        self.use_safety = use_safety
        self.record = record
        self.rng = rng or np.random.default_rng()
        self.fault = fault or {}  # 自检故障注入 {joint: ("limit",lo,hi)|("bias",v)}
        self.attempts = 1
        self.step_count = 0
        self.collision_steps = 0
        self.max_cube_z = 0.0
        self.lifted = False
        self.skill_calls = []
        self.cube_est = None
        self.target_est = None
        self.obs_est = []
        self.grasp_point = None
        self.search_err = None
        self.hover_err = None
        self.q_des = None
        self.vision = None
        self.air_hold = None
        self.current_skill = None
        self.current_stage = None
        self.t_stage = 0
        self._delay_buf = deque([np.zeros(6)] * (dr["delay"] if dr else 0))
        self._backlash_state = np.zeros(6)
        self._prev_sign = np.zeros(6)

    # ------------------------------------------------------------ 基础
    def reset(self, cube_xy, rng=None):
        if self.dr is not None:
            DR3.apply_physics(self.dr)
        self.q_des = V.reset_v05(cube_xy, self.target, self.obstacles,
                                 rng=rng)
        self.vision = DR3.VisionTrackerDR(self.target, self.obstacles,
                                          dr=self.dr) if self.dr \
            else VisionTrackerV3(self.target, self.obstacles)
        return self

    def close(self):
        if self.dr is not None:
            DR3.restore_physics()

    def _vision_update(self):
        self.cube_est, self.target_est, self.obs_est = self.vision.update(
            gripper_closed=E.DATA.qpos[5] < 0.2)
        # 野值过滤：观测位远距离估计偶发发散（z<0 等），
        # 丢弃并重置跟踪器记忆，避免污染后续平滑
        if self.cube_est is not None:
            c = np.asarray(self.cube_est)
            if not (0.0 < c[0] < 0.55 and abs(c[1]) < 0.45
                    and -0.03 < c[2] < 0.40):
                self.cube_est = None
                self.vision.cube_est = None

    def _cube(self):
        return self.cube_est if self.cube_est is not None \
            else np.array([0.28, 0.0, 0.02])

    def _target_est(self):
        return self.target_est if self.target_est is not None \
            else np.array([0.28, 0.0])

    def _execute(self, dq, stage_name, obs=None):
        if self.record is not None:
            self.record(self.step_count, stage_name, dq, self,
                        self.vision, obs)
        if self.dr is not None:
            dq = dq + self.rng.normal(0, 0.002, 6)
            self._delay_buf.append(dq)
            dq = self._delay_buf.popleft()
            sign = np.sign(dq)
            changed = (sign != 0) & (self._prev_sign != 0) \
                & (sign != self._prev_sign)
            self._backlash_state = np.where(
                changed, -sign * self.dr["backlash"] / 2,
                self._backlash_state)
            self._prev_sign = np.where(sign != 0, sign, self._prev_sign)
        self.q_des = np.clip(self.q_des + dq, E.Q_MIN, E.Q_MAX)
        self.q_des = np.clip(self.q_des, E.DATA.qpos[:6] - 0.18,
                             E.DATA.qpos[:6] + 0.18)
        ctrl = self.q_des
        if self.dr is not None:
            ctrl = ctrl + self.dr["joint_bias"] + self._backlash_state
        ctrl = ctrl.copy()
        for j, f in self.fault.items():
            if f[0] == "limit":
                ctrl[j] = np.clip(ctrl[j], f[1], f[2])
            elif f[0] == "bias":
                ctrl[j] += f[1]
        E.DATA.ctrl[:6] = ctrl
        for _ in range(E.STEPS_PER_CTRL):
            if self.air_hold is not None:
                self.air_hold.apply(dt=E.MODEL.opt.timestep)
            mujoco.mj_step(E.MODEL, E.DATA)
        self.step_count += 1
        self.collision_steps += V.count_collisions() > 0
        z = float(E.cube_pos()[2])
        self.max_cube_z = max(self.max_cube_z, z)
        self.lifted = self.lifted or z > 0.018 + 0.05

    def _act(self, stage_name, skill=None, end_pose=None):
        """学习技能一步：技能模型出动作 -> 安全滤波 -> 执行。"""
        skill = skill or STAGE_SKILL[stage_name]
        self.current_skill, self.current_stage = skill, stage_name
        if stage_name != getattr(self, "_last_stage", None):
            self._last_stage = stage_name
            self.t_stage = 0
        self.t_stage += 1
        if self.air_hold is not None:
            self.air_hold.apply()
        if self.step_count % 2 == 0:
            self._vision_update()
        if end_pose is not None:
            o = G.make_obs_grasp(stage_name, self.attempts, self.cube_est,
                                 self.target_est, self.obs_est,
                                 self.vision.cube_vel, end_pose)
        else:
            onehot_stage = G.ONEHOT_STAGE.get(stage_name, stage_name)
            o = T.make_obs(STAGES.index(onehot_stage), self.attempts,
                           self.cube_est, self.target_est, self.obs_est,
                           self.vision.cube_vel)
        dq = np.clip(fast_predict(self.models[skill], o), -0.07, 0.07)
        # 夹持力保持：持物阶段（lift/move_end/carry/hold）执行层
        # 强制持续夹紧，防策略输出松夹导致滑脱（真机舵机力矩保持）
        if stage_name in ("lift", "move_end", "carry", "hold", "place"):
            dq[5] = -0.025 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
        elif stage_name == "close":
            dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
        elif stage_name in ("search", "hover", "approach", "advance",
                            "descend", "retreat"):
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
        elif stage_name == "open":
            dq[5] = 0.07 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
        if self.use_safety:
            dq = T.safety_filter(dq, STAGES.index(
                G.ONEHOT_STAGE.get(stage_name, stage_name)), self.obs_est)
        self._execute(dq, stage_name, obs=o)

    def _act_dq(self, dq, stage_name, skill):
        """轨迹技能一步（home/self_check）：直接关节增量。"""
        self.current_skill, self.current_stage = skill, stage_name
        if self.step_count % 2 == 0:
            self._vision_update()
        self._execute(np.clip(dq, -0.09, 0.09), stage_name)

    def _result(self, skill, status, t0_steps, t0_time, **kw):
        r = {"skill": skill, "status": status,
             "steps": self.step_count - t0_steps,
             "wall_s": round(time.time() - t0_time, 3),
             "attempt": self.attempts}
        r.update(kw)
        self.skill_calls.append(r)
        return r

    # ------------------------------------------------------------ 搜索
    def search_observe(self, timeout_steps=90, air=False):
        t0, tw = self.step_count, time.time()
        if air:
            self.vision.plane_fusion = False
            self.cube_est = None
            self.vision.cube_est = None
        err = 9.9
        for t in range(1, timeout_steps + 1):
            self._act("search")
            err = float(np.linalg.norm(V.SEARCH_GOAL - E.tip_pos()))
            if err < 0.03 and t > 38 and self.cube_est is not None:
                break
        self._vision_update()
        self.search_err = err
        visible = self.cube_est is not None
        status = "success" if err < 0.05 and visible else \
            ("failed" if not visible else "timeout")
        return self._result(
            "search_observe", status, t0, tw, search_err_m=err,
            cube_visible=bool(visible),
            cube_est=None if self.cube_est is None
            else [float(v) for v in self.cube_est],
            target_est=None if self.target_est is None
            else [float(v) for v in self.target_est])

    # ------------------------------------------------------------ 抓取
    def grasp_ground(self, target=None, end_pose=None, timeout_steps=620):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        budget = {"hover": 140, "descend": 150, "close": 61,
                  "lift": 130, "move_end": 150}
        stage, t_stage = "hover", 0
        while self.step_count - t0 < timeout_steps:
            self._act(stage, skill="grasp_ground", end_pose=end_pose)
            t_stage += 1
            tip, cube = E.tip_pos(), self._cube()
            if stage == "hover":
                goal = E.grasp_tip(cube) + np.array([0, 0, 0.11])
                if (np.linalg.norm(goal - tip) < 0.025 and t_stage > 10) \
                        or t_stage > budget[stage]:
                    self.hover_err = float(np.linalg.norm(goal - tip))
                    self.grasp_point = cube.copy()
                    stage, t_stage = "descend", 0
            elif stage == "descend":
                if np.linalg.norm(E.grasp_tip(self.grasp_point) - tip) < 0.012 \
                        or t_stage > budget[stage]:
                    stage, t_stage = "close", 0
            elif stage == "close":
                if t_stage > 60:
                    stage, t_stage = "lift", 0
            elif stage == "lift":
                if cube[2] > 0.12 or t_stage > budget[stage]:
                    if cube[2] <= 0.055:
                        return self._result(
                            "grasp_ground", "failed", t0, tw,
                            reason="empty_grasp",
                            hover_err_m=self.hover_err,
                            cube_z_est=float(cube[2]))
                    stage, t_stage = "move_end", 0
            elif stage == "move_end":
                goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                                   np.radians(end_pose["pitch_deg"]))
                if (np.linalg.norm(goal - tip) < 0.02 and t_stage > 12) \
                        or t_stage > budget[stage]:
                    break
        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(cube - np.asarray(end_pose["pos"])))
        # 本体判据：末端到达目标位 + 夹爪未完全闭合（夹住物体）
        goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                           np.radians(end_pose["pitch_deg"]))
        tip_err = float(np.linalg.norm(goal - E.tip_pos()))
        holding = E.DATA.qpos[5] > E.GRIP_CLOSE + 0.03
        ok = holding and tip_err < 0.07
        return self._result("grasp_ground",
                            "success" if ok else "failed", t0, tw,
                            reason=None if ok else "end_miss",
                            end_err_est_m=err,
                            pitch_deg=G.pitch_of_gripper(),
                            hover_err_m=self.hover_err)

    def grasp_air(self, target=None, end_pose=None, air_cube=None,
                  timeout_steps=620):
        """air_cube: 交接场景规格（仿真递物者悬持）；真机时物体由
        人手持，air_cube=None 仅靠视觉。"""
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        if air_cube is not None:
            self.air_hold = G.AirHold(air_cube)
        self.vision.plane_fusion = False
        self.cube_est = None
        self.vision.cube_est = None
        # 标准观测位归位：消除起始关节构型分布偏移（训练示范
        # 均从标准观测位出发），同时重新定位空中物体
        for _ in range(45):
            if self.air_hold is not None:
                self.air_hold.apply()
            dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH,
                         gain_p=0.5, max_dq=0.05)
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
            self._execute(dq, "air_observe")
            if self.step_count % 2 == 0:
                self._vision_update()
        budget = {"approach": 140, "advance": 120, "close": 61,
                  "move_end": 170}
        stage, t_stage = "approach", 0
        try:
            while self.step_count - t0 < timeout_steps:
                tip0 = E.tip_pos()
                cube0 = self._cube() + np.array([0, 0, 0.045])
                pitch0 = G.air_pitch_for_height(cube0[2])
                if stage == "approach":
                    # 学习模型接近（grasp_air MLP）
                    self._act(stage, skill="grasp_air",
                              end_pose=end_pose)
                else:
                    # 视觉伺服推进/闭合/移位：空中物体视觉高度
                    # 估计偏差大，纯学习策略闭环成功率 ~0，
                    # 故 advance 后用修正估计做 IK 伺服（执行层）
                    if stage == "advance":
                        goal_s = E.grasp_tip(cube0, pitch0)
                        dq = E.ik_dq(goal_s, pitch0, gain_p=0.5,
                                     max_dq=0.04)
                        dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5],
                                        -0.08, 0.08)
                    elif stage == "close":
                        goal_s = E.grasp_tip(cube0, pitch0)
                        dq = E.ik_dq(goal_s, pitch0, gain_p=0.3,
                                     max_dq=0.02)
                        dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                            else 0.0
                    else:  # move_end
                        goal_s = E.grasp_tip(
                            np.asarray(end_pose["pos"], float),
                            np.radians(end_pose["pitch_deg"]))
                        dq = E.ik_dq(
                            goal_s, np.radians(end_pose["pitch_deg"]),
                            gain_p=0.45, max_dq=0.04)
                        dq[5] = -0.025 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                            else 0.0
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    if self.step_count % 2 == 0:
                        self._vision_update()
                    self.current_skill = "grasp_air"
                    self.current_stage = stage
                    self._execute(dq, stage)
                t_stage += 1
                tip = E.tip_pos()
                cube = self._cube() + np.array([0, 0, 0.045])
                pitch_air = G.air_pitch_for_height(cube[2])
                if stage == "approach":
                    Rd = E.desired_frame(cube, pitch_air)
                    goal = E.grasp_tip(cube, pitch_air) - Rd[:, 0] * 0.10
                    if (np.linalg.norm(goal - tip) < 0.025
                            and t_stage > 10) or t_stage > budget[stage]:
                        stage, t_stage = "advance", 0
                elif stage == "advance":
                    goal = E.grasp_tip(cube, pitch_air)
                    if np.linalg.norm(goal - tip) < 0.02 \
                            or t_stage > budget[stage]:
                        stage, t_stage = "close", 0
                elif stage == "close":
                    if t_stage > 60:
                        if self.air_hold is not None:
                            self.air_hold.release()  # 递物者松手
                        stage, t_stage = "move_end", 0
                elif stage == "move_end":
                    goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                                       np.radians(end_pose["pitch_deg"]))
                    if (np.linalg.norm(goal - tip) < 0.02
                            and t_stage > 12) or t_stage > budget[stage]:
                        break
        finally:
            self.air_hold = None
            self.vision.plane_fusion = True
        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(cube - np.asarray(end_pose["pos"])))
        goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                           np.radians(end_pose["pitch_deg"]))
        tip_err = float(np.linalg.norm(goal - E.tip_pos()))
        holding = E.DATA.qpos[5] > E.GRIP_CLOSE + 0.03
        ok = holding and tip_err < 0.07
        return self._result("grasp_air", "success" if ok else "failed",
                            t0, tw,
                            reason=None if ok else "empty_grasp/end_miss",
                            end_err_est_m=err,
                            pitch_deg=G.pitch_of_gripper())

    # ------------------------------------------------------------ 搬运/放置
    def carry_avoid(self, dest=None, timeout_steps=175):
        t0, tw = self.step_count, time.time()
        total = T.EXPERT_PARAMS["carry_T"] + 35
        low_steps = 0
        for t in range(1, min(total, timeout_steps) + 1):
            self._act("carry")
            cube, tgt = self._cube(), self._target_est()
            if cube[2] < 0.04 and np.linalg.norm(cube[:2] - tgt) > 0.09:
                low_steps += 1
            else:
                low_steps = 0
            if low_steps > 12 and t > 30:
                return self._result("carry_avoid", "failed", t0, tw,
                                    reason="slip")
        cube = self._cube()
        holding = E.DATA.qpos[5] > E.GRIP_CLOSE + 0.03
        near = np.linalg.norm(E.tip_pos()[:2]
                              - self._target_est()) < 0.10
        ok = holding and near
        return self._result("carry_avoid",
                            "success" if ok else "failed", t0, tw,
                            reason=None if ok else "slip",
                            cube_z_est=float(cube[2]))

    def place_ground(self, zone=None, timeout_steps=225):
        t0, tw = self.step_count, time.time()
        budget = {"place": 120, "open": 26, "retreat": 70}
        stage, t_stage = "place", 0
        while self.step_count - t0 < timeout_steps:
            self._act(stage, skill="place_ground")
            t_stage += 1
            cube, tgt = self._cube(), self._target_est()
            if stage == "place":
                if cube[2] < 0.035 \
                        and np.linalg.norm(cube[:2] - tgt) > 0.09 \
                        and t_stage > 40:
                    return self._result("place_ground", "failed", t0, tw,
                                        reason="slip")
                if (cube[2] < 0.03
                        and np.linalg.norm(tgt - cube[:2]) < 0.025
                        and t_stage > 25) or t_stage > budget[stage]:
                    stage, t_stage = "open", 0
            elif stage == "open":
                if t_stage > 25:
                    stage, t_stage = "retreat", 0
            elif stage == "retreat":
                if t_stage > budget[stage]:
                    break
        self._vision_update()
        cube, tgt = self._cube(), self._target_est()
        err = float(np.linalg.norm(cube[:2] - tgt))
        ok = err < 0.06 and cube[2] < 0.05
        return self._result("place_ground",
                            "success" if ok else "failed", t0, tw,
                            reason=None if ok else "miss",
                            place_err_est_m=err)

    def place_air(self, pose, hold_timeout_steps=300, takeaway_after=60,
                  timeout_steps=700):
        """递给别人：到交接位姿保持，模拟对方取走后松开撤退。
        takeaway_after: 保持多少步后对方取走（None=一直不取走，
        测超时）；真机由外力/位移检测触发。"""
        t0, tw = self.step_count, time.time()
        # 1) move 到交接位姿（place_air 模型 move_end 阶段）
        stage, t_stage = "move_end", 0
        while self.step_count - t0 < 200:
            self._act("move_end", skill="place_air", end_pose=pose)
            t_stage += 1
            goal = E.grasp_tip(np.asarray(pose["pos"], float),
                               np.radians(pose["pitch_deg"]))
            if (np.linalg.norm(goal - E.tip_pos()) < 0.02
                    and t_stage > 12) or t_stage > 170:
                break
        self._vision_update()
        goal = E.grasp_tip(np.asarray(pose["pos"], float),
                           np.radians(pose["pitch_deg"]))
        arrival_err = float(np.linalg.norm(goal - E.tip_pos()))
        # 2) hold 保持稳定等待取走
        hold_pos = []
        taken = False
        take_hold = None
        for t in range(hold_timeout_steps):
            if takeaway_after is not None and t == takeaway_after:
                # 对方握住物体：运动学接管并缓慢拉走
                spec = {"pos": E.cube_pos().copy(),
                        "quat": E.DATA.qpos[9:13].copy(),
                        "sway_amp": 0.0, "sway_freq": 1.0,
                        "sway_phase": np.zeros(3)}
                take_hold = G.AirHold(spec)
                self.air_hold = take_hold
            if take_hold is not None:
                take_hold.spec["pos"] = take_hold.spec["pos"] \
                    + np.array([0.0012, 0.0, 0.0006])  # 拉走方向
            self._act("hold", skill="place_air", end_pose=pose)
            if take_hold is None:
                hold_pos.append(E.tip_pos().copy())
            else:
                # 取走检测：物体相对交接位移 >2.5cm
                if np.linalg.norm(self._cube()
                                  - np.asarray(pose["pos"])) > 0.025:
                    taken = True
                    break
        hold_std = float(np.std(np.array(hold_pos), axis=0).mean()) \
            if len(hold_pos) > 5 else 0.0
        # 3) 松开撤退
        for t in range(90):
            stage = "open" if t < 26 else "retreat"
            self._act(stage, skill="place_air", end_pose=pose)
        if take_hold is not None:
            take_hold.release()
            self.air_hold = None
        ok = arrival_err < 0.06 and taken
        return self._result("place_air", "success" if ok else "failed",
                            t0, tw,
                            reason=None if ok else
                            ("not_taken" if not taken else "arrival_miss"),
                            arrival_err_est_m=arrival_err,
                            hold_std_m=hold_std, taken=bool(taken),
                            pitch_deg=G.pitch_of_gripper())

    # ------------------------------------------------------------ 调度/归位/自检
    def retry(self, reason="", mode="ground", end_pose=None,
              air_cube=None):
        self.attempts += 1
        if mode == "air":
            r = self.grasp_air(end_pose=end_pose, air_cube=air_cube)
        else:
            r = self.grasp_ground(end_pose=end_pose)
        r = dict(r, skill="retry", retry_reason=reason, mode=mode)
        self.skill_calls[-1] = r
        return r

    def home(self, timeout_steps=220):
        """安全归位：先竖直抬升到安全高度，再关节空间平滑回 HOME，
        全程避障安全滤波式斥力检查 + 碰撞计数。"""
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        safe_z = float(np.clip(
            max([o["h"] for o in self.obstacles], default=0.0) + 0.13,
            0.26, 0.34))
        # 1) 抬升（夹爪打开）
        for t in range(70):
            tip = E.tip_pos()
            if tip[2] >= safe_z - 0.01:
                break
            dq = E.ik_dq(np.array([tip[0], tip[1], safe_z]),
                         E.GRASP_PITCH, gain_p=0.5, max_dq=0.045)
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
            self._act_dq(dq, "home_lift", "home")
        # 2) 关节空间余弦插值回 HOME（防自碰撞：经中间安全姿态）
        q_start = E.DATA.qpos[:6].copy()
        q_mid = np.array([0.0, -0.5, 0.9, 0.6, 1.57, E.GRIP_OPEN])
        steps = 110
        for t in range(1, steps + 1):
            u = t / steps
            u = u * u * (3 - 2 * u)
            if u < 0.5:
                q_goal = (1 - u * 2) * q_start + u * 2 * q_mid
            else:
                q_goal = (2 - u * 2) * q_mid + (u * 2 - 1) * HOME_Q
            dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.55, -0.06, 0.06)
            self._act_dq(dq, "home_return", "home")
        # 3) 精确到位
        for t in range(40):
            err = HOME_Q - E.DATA.qpos[:6]
            if np.max(np.abs(err)) < 0.03:
                break
            self._act_dq(np.clip(err * 0.5, -0.05, 0.05),
                         "home_settle", "home")
        joint_err = float(np.max(np.abs(HOME_Q - E.DATA.qpos[:6])))
        ok = joint_err < 0.08
        return self._result("home", "success" if ok else "failed",
                            t0, tw, joint_err_rad=joint_err,
                            collision_steps=int(self.collision_steps - col0))

    def hold(self, drag_to_q=None, stiffness=0.6, hold_steps=120,
             disturb_force=None, disturb_steps=30):
        """示教/保持技能。
        1) teach：柔顺零力矩近似（ctrl 跟随当前关节角、电机不抵抗），
           仿真中以 drag_to_q 模拟人手拖动目标位姿，记录示教轨迹；
           真机为重力补偿下人手掰动。
        2) lock：松手后记录当前关节角，位置保持（刚度 stiffness），
           外力推挤（disturb_force 牛顿，作用于夹爪）后恢复。
        返回保持精度/漂移/扰动最大偏差/恢复误差。"""
        t0, tw = self.step_count, time.time()
        teach_traj = []
        if drag_to_q is not None:
            drag_to_q = np.clip(np.asarray(drag_to_q, float),
                                E.Q_MIN, E.Q_MAX)
            q_start = E.DATA.qpos[:6].copy()
            steps = 90
            for t in range(1, steps + 1):
                u = t / steps
                u = u * u * (3 - 2 * u)
                q_goal = (1 - u) * q_start + u * drag_to_q
                # 柔顺：低增益跟随人手目标，不抵抗
                dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.35,
                             -0.04, 0.04)
                if E.DATA.qpos[5] < 0.6:  # 夹持工件中：保持夹持力
                    dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
                self._act_dq(dq, "hold_teach", "hold")
                teach_traj.append(E.DATA.qpos[:6].copy())
            for t in range(25):  # 人手扶稳
                dq = np.clip((drag_to_q - E.DATA.qpos[:6]) * 0.35,
                             -0.04, 0.04)
                if E.DATA.qpos[5] < 0.6:
                    dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
                self._act_dq(dq, "hold_teach", "hold")
                teach_traj.append(E.DATA.qpos[:6].copy())
        q_hold = E.DATA.qpos[:6].copy()
        self.q_hold = q_hold
        gripper_id = E.MODEL.body("gripper").id
        max_dev = 0.0
        drift = 0.0
        for t in range(hold_steps):
            if disturb_force is not None \
                    and hold_steps // 3 <= t < hold_steps // 3 + disturb_steps:
                E.DATA.xfrc_applied[gripper_id, :3] = disturb_force
            else:
                E.DATA.xfrc_applied[gripper_id] = 0.0
            dq = np.clip((q_hold - E.DATA.qpos[:6]) * stiffness,
                         -0.07, 0.07)
            if E.DATA.qpos[5] < 0.6:  # 焊接中不松夹
                dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
            self._act_dq(dq, "hold_lock", "hold")
            dev = float(np.max(np.abs(E.DATA.qpos[:6] - q_hold)))
            max_dev = max(max_dev, dev)
            if disturb_force is None:
                drift = max(drift, dev)
        E.DATA.xfrc_applied[gripper_id] = 0.0
        recovery_err = float(np.max(np.abs(E.DATA.qpos[:6] - q_hold)))
        ok = recovery_err < 0.03
        return self._result(
            "hold", "success" if ok else "failed", t0, tw,
            q_hold=[float(v) for v in q_hold],
            drift_rad=round(float(drift), 4),
            max_deviation_rad=round(float(max_dev), 4),
            recovery_err_rad=round(recovery_err, 4),
            stiffness=stiffness,
            teach_trajectory_len=len(teach_traj))

    def self_check(self, show=True):
        """自检+炫技：逐关节扫描、波浪联动、夹爪节奏、相机检查。
        报告每关节 pass/warn/fail（跟随误差/行程达成/卡滞）。"""
        t0, tw = self.step_count, time.time()
        joint_names = ["base_yaw", "shoulder", "elbow", "wrist_pitch",
                       "wrist_roll", "gripper"]
        # 安全扫描幅度（相对 home 的偏移，弧度）
        sweep = {0: 0.85, 1: 0.55, 2: 0.75, 3: 0.65, 4: 1.25, 5: 0.0}
        track_err = {j: [] for j in range(6)}
        achieved = {j: [9e9, -9e9] for j in range(6)}
        commanded = {j: [9e9, -9e9] for j in range(6)}

        smooth_goal = [E.DATA.qpos[:6].copy()]

        def drive(q_goal, stage, steps=1):
            for _ in range(steps):
                # 目标轨迹限速平滑，避免阶跃目标造成跟随误差误报
                smooth_goal[0] = smooth_goal[0] + np.clip(
                    q_goal - smooth_goal[0], -0.045, 0.045)
                q_goal = smooth_goal[0]
                dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.6,
                             -0.075, 0.075)
                self._act_dq(dq, stage, "self_check")
                for j in range(6):
                    track_err[j].append(
                        abs(float(q_goal[j] - E.DATA.qpos[j])))
                    achieved[j][0] = min(achieved[j][0],
                                         float(E.DATA.qpos[j]))
                    achieved[j][1] = max(achieved[j][1],
                                         float(E.DATA.qpos[j]))
                    commanded[j][0] = min(commanded[j][0], float(q_goal[j]))
                    commanded[j][1] = max(commanded[j][1], float(q_goal[j]))

        # 0) 先归位到自检起始姿态（抬升+home 的安全姿态变体）
        q0 = np.array([0.0, -0.35, 0.75, 0.55, 1.57, E.GRIP_OPEN])
        for t in range(60):
            drive(q0, "check_pose")
            if np.max(np.abs(q0 - E.DATA.qpos[:6])) < 0.04:
                break
        # 1) 逐关节全行程扫描（正弦往返）
        for j in range(5):
            for t in range(72):
                q_goal = q0.copy()
                q_goal[j] += sweep[j] * np.sin(2 * np.pi * t / 72)
                drive(q_goal, f"check_joint{j}")
            for t in range(16):
                drive(q0, f"check_joint{j}")
        # 2) 夹爪节奏开合（炫技：三连快开合 + 慢开）
        for cyc, period in [(3, 16), (1, 40)]:
            for t in range(cyc * period):
                q_goal = q0.copy()
                u = (t % period) / period
                q_goal[5] = E.GRIP_OPEN - (E.GRIP_OPEN - 0.05) * \
                    (0.5 - 0.5 * np.cos(2 * np.pi * u))
                drive(q_goal, "check_gripper")
        # 3) 波浪式关节联动（炫技）+ 快速精准定位
        if show:
            for t in range(90):
                q_goal = q0.copy()
                for j in range(5):
                    q_goal[j] += sweep[j] * 0.55 * np.sin(
                        2 * np.pi * t / 45 - j * 0.85)
                drive(q_goal, "check_wave")
            for target_q in [np.array([0.7, -0.6, 1.0, 0.3, 0.6, 0.85]),
                             np.array([-0.7, -0.6, 1.0, 0.3, 2.5, 0.85]),
                             q0]:
                for t in range(34):
                    drive(target_q, "check_snap")
        # 4) 相机自检：画面统计（非全黑/非纯色/有纹理）
        img = render_v3(self.target, self.obstacles,
                        rng=np.random.default_rng(3))
        cam_std = float(img.std())
        cam_mean = float(img.mean())
        camera_ok = cam_std > 5.0 and 10 < cam_mean < 245  # 0-255 量纲
        # 5) 报告
        report = {}
        for j, name in enumerate(joint_names):
            cmd_range = commanded[j][1] - commanded[j][0]
            ach_range = achieved[j][1] - achieved[j][0]
            ratio = ach_range / cmd_range if cmd_range > 0.05 else 1.0
            max_err = float(np.max(track_err[j])) if track_err[j] else 0
            rms_err = float(np.sqrt(np.mean(np.square(track_err[j])))) \
                if track_err[j] else 0
            if ratio < 0.58 or rms_err > 0.16:
                status = "fail"
            elif ratio < 0.62 or rms_err > 0.11:
                status = "warn"
            else:
                status = "pass"
            report[name] = {"status": status,
                            "range_ratio": round(float(ratio), 3),
                            "rms_track_err_rad": round(rms_err, 4),
                            "max_track_err_rad": round(max_err, 4)}
        report["wrist_camera"] = {
            "status": "pass" if camera_ok else "fail",
            "img_std": round(cam_std, 4), "img_mean": round(cam_mean, 4)}
        fails = [k for k, v in report.items() if v["status"] == "fail"]
        return self._result("self_check",
                            "success" if not fails else "failed",
                            t0, tw, report=report, fails=fails)


def run_episode(models, cube_xy, target, obstacles, rng=None, dr=None,
                record=None, use_safety=True, max_attempts=3,
                finish_home=True):
    """大脑固定串联模拟：search -> grasp_ground -> carry ->
    place_ground -> home，失败 retry。"""
    rng = rng or np.random.default_rng()
    cb = Cerebellum(models, target, obstacles, dr=dr,
                    use_safety=use_safety, record=record, rng=rng)
    try:
        cb.reset(cube_xy, rng=rng)
        cb.search_observe()
        end_pose = G.carry_ready_end_pose(cb._cube()[:2])
        placed_ok = False
        first = True
        while True:
            if first:
                g = cb.grasp_ground(end_pose=end_pose)
                first = False
            else:
                g = cb.retry(reason="regrasp", mode="ground",
                             end_pose=end_pose)
            if g["status"] != "success":
                if cb.attempts >= max_attempts:
                    break
                continue
            c = cb.carry_avoid()
            if c["status"] != "success":
                # 滑脱但已落入目标区：视为放置完成，不盲目重抓
                cube_now = E.cube_pos()
                if np.linalg.norm(cube_now[:2] - np.asarray(target)) < 0.06 \
                        and cube_now[2] < 0.05:
                    placed_ok = True
                    break
                if cb.attempts >= max_attempts:
                    break
                continue
            p = cb.place_ground()
            if p["status"] == "success":
                placed_ok = True
                break
            if cb.attempts >= max_attempts or p.get("reason") != "slip":
                break
        if finish_home:
            cb.home()
        final = E.cube_pos()
        place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
        return {"lifted": bool(cb.lifted), "max_cube_z": cb.max_cube_z,
                "place_err": place_err,
                "placed": bool(place_err < 0.06 and final[2] < 0.05),
                "scheduler_placed_ok": placed_ok,
                "attempts": cb.attempts,
                "search_err": cb.search_err, "hover_err": cb.hover_err,
                "collision_steps": int(cb.collision_steps),
                "collided": bool(cb.collision_steps > 0),
                "skill_calls": cb.skill_calls,
                "steps": cb.step_count}
    finally:
        cb.close()
