"""笨笨 v0.7.6：空中接物座位加深专项（用户 2026-12-26 指出：
可以加大座位，只要避开碰撞）。

座位深度定义：方块中心在夹爪坐标系 x 轴（前向）上位于
指尖平面之后多远，depth = -local_x。v0.7.4/v0.7.5 现状
GRASP_LOCAL x=-1.4cm（depth=1.4cm）、座位 z 目标 1.0cm
（local_z，方块向固定颚侧偏移量）。本轮系统扫描 depth
0.5-3.0cm x 接近轨迹（pitch 偏移/advance 速度/对准容差），
约束：
- 不碰撞递物者手部：手部包围球建模（球心在方块外侧偏下，
  即递物者手掌/手指托持侧，半径 3.8cm），双指采样点进入
  球内记 hand_contact，接触即该集失败口径单独统计；
- 不顶飞方块：advance/close 阶段颚部-方块接触穿透深度
  上限统计（运动学悬持下以穿透代顶飞风险）。
接住后「坐实」动作：松手前沿前向小幅推进加深座位再夹紧
（push），和/或松手后小幅回拉+上抬让方块在横纹垫上落座
再确认夹持（retract）。RL 未启动。
"""
import copy
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v075 as SK5

# 手部包围球：球心相对方块中心（径向外侧 + 下方托持）
HAND_OUT = 0.060
HAND_DOWN = 0.025
HAND_R = 0.038


def hand_center(cube):
    radial = cube[:2] / max(np.linalg.norm(cube[:2]), 1e-6)
    return cube + np.array([radial[0] * HAND_OUT,
                            radial[1] * HAND_OUT, -HAND_DOWN])


def finger_points():
    """双指采样点（世界系）：指尖平面前后、颚口两侧。"""
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tip = E.tip_pos()
    pts = []
    for s in np.linspace(-0.050, 0.012, 8):
        for z in (-0.012, 0.032):
            pts.append(tip + R @ np.array([s, 0.0, z]))
    return pts


def hand_min_dist(cube):
    hc = hand_center(cube)
    return min(float(np.linalg.norm(p - hc)) for p in finger_points())


class CerebellumV076(SK5.CerebellumV075):
    # 扫描参数（类变量，评估脚本逐变体覆盖）
    AIR_SEAT_DEPTH = 0.014    # 扫描最优 1.4cm（实际座位约2.3cm）
    AIR_SEAT_Z = 0.005        # 扫描最优座位 z 0.5cm（原1.0）
    AIR_PITCH_OFF_DEG = 0.0   # 接近 pitch 偏移（负=更水平）
    AIR_ADV_MAXDQ = 0.028     # advance 终段速度
    AIR_ADV_TOL = 0.009       # advance 对准容差
    AIR_SEAT_ACTION = "none"  # 扫描结论 none 最优，push 有害
    AIR_PUSH_DIST = 0.008
    AIR_RETRACT_DIST = 0.012

    def _execute(self, dq, stage_name, obs=None):
        super()._execute(dq, stage_name, obs=obs)
        if getattr(self, "_hand_track", False) \
                and self.air_hold is not None \
                and not self.air_hold.released:
            d = hand_min_dist(E.cube_pos())
            self.hand_min_dist = min(self.hand_min_dist, d)
            if d < HAND_R:
                self.hand_contact_steps += 1
            # 颚部-方块接触穿透（顶飞风险代理）
            for i in range(E.DATA.ncon):
                c = E.DATA.contact[i]
                b1 = E.MODEL.geom_bodyid[c.geom1]
                b2 = E.MODEL.geom_bodyid[c.geom2]
                names = (E.MODEL.body(b1).name, E.MODEL.body(b2).name)
                if "cube" in names and any(
                        "jaw" in n or "gripper" in n for n in names):
                    self.max_penetration = max(
                        self.max_penetration, -float(c.dist))

    def _air_pitch(self, cube0):
        return G.air_pitch_for_height(cube0[2]) \
            + np.radians(self.AIR_PITCH_OFF_DEG)

    def _air_goal(self, cube0, pitch0):
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        local = np.array([-self.AIR_SEAT_DEPTH, 0.0, self.AIR_SEAT_Z])
        return cube0 - R @ local

    def _seat_local(self):
        """方块中心在夹爪系的实际座位（真值，仅评估/诊断）。"""
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        return R.T @ (E.cube_pos() - E.tip_pos())

    def grasp_air(self, target=None, end_pose=None, air_cube=None,
                  timeout_steps=800):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        if air_cube is not None:
            self.air_hold = G.AirHold(air_cube)
        self.vision.plane_fusion = False
        self.cube_est = None
        self.vision.cube_est = None
        if hasattr(self.vision, "_raw_buf"):
            self.vision._raw_buf = []
        self._hand_track = True
        self.hand_min_dist = 9.9
        self.hand_contact_steps = 0
        self.max_penetration = 0.0
        retries = 0
        try:
            for _ in range(45):
                if self.air_hold is not None:
                    self.air_hold.apply()
                dq = E.ik_dq(
                    __import__("env_v05").SEARCH_GOAL, E.GRASP_PITCH,
                    gain_p=0.5, max_dq=0.05)
                dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5],
                                -0.08, 0.08)
                self._execute(dq, "air_observe")
                if self.step_count % 2 == 0:
                    self._vision_update()
            fused = self._air_dwell_est(12)
            if fused is not None:
                self.cube_est = fused
                self.vision.cube_est = fused
            while True:
                stage, t_stage = "approach", 0
                while self.step_count - t0 < timeout_steps:
                    cube0 = self._cube()
                    pitch0 = self._air_pitch(cube0)
                    Rd = E.desired_frame(cube0, pitch0)
                    goal = E.grasp_tip(cube0, pitch0) - Rd[:, 0] * 0.10
                    if stage == "approach":
                        self._act(stage, skill="grasp_air",
                                  end_pose=end_pose)
                    t_stage += 1
                    if (np.linalg.norm(goal - E.tip_pos()) < 0.03
                            and t_stage > 10) or t_stage > 140:
                        break
                fused = self._air_dwell_est(10)
                if fused is not None:
                    self.cube_est = fused
                    self.vision.cube_est = fused
                for t in range(130):
                    cube0 = self._cube()
                    pitch0 = self._air_pitch(cube0)
                    goal = self._air_goal(cube0, pitch0)
                    err = self._servo_step(goal, pitch0, "advance",
                                           "grasp_air", gain=0.45,
                                           max_dq=self.AIR_ADV_MAXDQ,
                                           grip="open")
                    if err < self.AIR_ADV_TOL and t > 12:
                        break
                for t in range(self.AIR_CLOSE_STEPS):
                    cube0 = self._cube()
                    pitch0 = self._air_pitch(cube0)
                    goal = self._air_goal(cube0, pitch0)
                    dq = E.ik_dq(goal, pitch0, gain_p=0.35,
                                 max_dq=0.015)
                    dq[5] = -self.AIR_CLOSE_RATE \
                        if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    if self.step_count % 2 == 0:
                        self._vision_update()
                    self.current_skill = "grasp_air"
                    self.current_stage = "close"
                    self._execute(dq, "close")
                if E.DATA.qpos[5] > 0.10 or retries >= 2 \
                        or self.step_count - t0 > timeout_steps - 200:
                    break
                retries += 1
                cube0 = self._cube()
                pitch0 = self._air_pitch(cube0)
                Rd = E.desired_frame(cube0, pitch0)
                goal = E.grasp_tip(cube0, pitch0) - Rd[:, 0] * 0.09
                self._servo_to(goal, pitch0, "advance", "grasp_air",
                               max_steps=60, tol=0.015, gain=0.5,
                               max_dq=0.04, grip="open")
            # 坐实 push：递物者未松手，沿前向推进加深座位再夹紧
            if self.AIR_SEAT_ACTION in ("push", "both") \
                    and E.DATA.qpos[5] > 0.10:
                cube0 = self._cube()
                pitch0 = self._air_pitch(cube0)
                R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                goal = E.tip_pos() + R[:, 0] * self.AIR_PUSH_DIST
                self._servo_to(goal, pitch0, "seat_push", "grasp_air",
                               max_steps=35, tol=0.004, gain=0.4,
                               max_dq=0.016, grip="hold")
                for _ in range(20):
                    dq = np.zeros(6)
                    dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                        else 0.0
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    self.current_skill, self.current_stage = \
                        "grasp_air", "seat_push"
                    self._execute(dq, "seat_push")
            seat_before = self._seat_local().copy()
            if self.air_hold is not None:
                self.air_hold.release()
            # 坐实 retract：松手后小幅回拉+上抬落座，夹持保持
            if self.AIR_SEAT_ACTION in ("retract", "both") \
                    and self._holding():
                R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                goal = E.tip_pos() - R[:, 0] * self.AIR_RETRACT_DIST \
                    + np.array([0, 0, 0.010])
                self._servo_to(goal, np.radians(G.pitch_of_gripper()),
                               "seat_retract", "grasp_air",
                               max_steps=40, tol=0.006, gain=0.45,
                               max_dq=0.022, grip="hold")
            self._end_pose_correct(end_pose, "grasp_air",
                                   max_steps=170)
        finally:
            self.air_hold = None
            self._hand_track = False
            self.vision.plane_fusion = True
        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(
            cube - np.asarray(end_pose["pos"])))
        goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                           np.radians(end_pose["pitch_deg"]))
        tip_err = float(np.linalg.norm(goal - E.tip_pos()))
        holding = self._holding() and E.cube_pos()[2] > 0.05
        ok = holding and tip_err < 0.07
        seat = self._seat_local()
        return self._result(
            "grasp_air", "success" if ok else "failed", t0, tw,
            reason=None if ok else "empty_grasp/end_miss",
            end_err_est_m=err, tip_err_m=tip_err,
            air_retries=retries, holding=bool(holding),
            seat_depth_cm=float(-seat[0] * 100),
            seat_z_cm=float(seat[2] * 100),
            seat_depth_before_cm=float(-seat_before[0] * 100),
            hand_contact=bool(self.hand_contact_steps > 0),
            hand_contact_steps=int(self.hand_contact_steps),
            hand_min_dist_cm=float(self.hand_min_dist * 100),
            max_penetration_mm=float(self.max_penetration * 1000),
            pitch_deg=G.pitch_of_gripper())


SKILL_SPECS_V076 = copy.deepcopy(SK5.SKILL_SPECS_V075)
SKILL_SPECS_V076["grasp_air"]["description"] += \
    "；v0.7.6 座位加深 + 坐实动作 + 手部包围体避碰约束"


def run_episode_v076(models, cube_xy, target, obstacles, rng=None,
                     dr=None, record=None, use_safety=True,
                     max_attempts=3, finish_home=True):
    """组合链回归（调度同 v0.7.5，运行时 v076）。"""
    rng = rng or np.random.default_rng()
    cb = CerebellumV076(models, target, obstacles, dr=dr,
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
            grasp_ok = g["status"] == "success" or (
                g.get("holding")
                and (g.get("cube_z_est") or 0) > 0.08)
            if not grasp_ok:
                if cb.attempts >= max_attempts:
                    break
                continue
            c = cb.carry_ground_ground(
                np.array([target[0], target[1], 0.018]), 68.0)
            if c["status"] == "success":
                placed_ok = True
                break
            cb._vision_update()
            if cb.cube_est is not None \
                    and np.linalg.norm(cb.cube_est[:2]
                                       - cb._target_est()) < 0.06 \
                    and cb.cube_est[2] < 0.05:
                placed_ok = True
                break
            if cb.attempts >= max_attempts:
                break
        if finish_home:
            cb.home()
        final = E.cube_pos()
        place_err = float(np.linalg.norm(
            final[:2] - np.asarray(target)))
        return {"lifted": bool(cb.lifted),
                "max_cube_z": cb.max_cube_z,
                "place_err": place_err,
                "placed": bool(place_err < 0.06
                               and final[2] < 0.05),
                "scheduler_placed_ok": placed_ok,
                "attempts": cb.attempts,
                "search_err": cb.search_err,
                "hover_err": cb.hover_err,
                "collision_steps": int(cb.collision_steps),
                "collided": bool(cb.collision_steps > 0),
                "skill_calls": cb.skill_calls,
                "steps": cb.step_count}
    finally:
        cb.close()
