"""笨笨 v0.7.4 精度专项（控制/伺服手段，RL 未启动）。

用户指出四短板，诊断（diag_v074.py / diag_air_v074.py /
diag_place_v074.py，真值仅诊断）：
1. grasp_ground 结束位姿：held 时 cube_err 均值 5.96cm 中
   tip_err 6.46cm 主导、方块座位偏差仅 0.86cm、pitch 误差
   21°——MLP move_end 根本没走到结束位姿。改：MLP move_end
   缩短 + 末端 IK 视觉/本体伺服修正段（目标 grasp_tip(end)，
   座位模型 GRASP_LOCAL + 腕部视觉估计融合校正座位偏差），
   容差 8mm、末段降速。
2. grasp_air：held 时 end_err 仅 2.62cm，失败全是空抓
   （held 53%）；close 开始 tip 对准误差 empty 组 2.8cm vs
   held 组 1.55cm，估计误差约 1.4cm。改：观测/对准两处
   多帧中值融合测距、advance 分段（standoff 对准 dwell ->
   慢速终段推进）、close 降速、闭合后本体 q5 夹持确认，
   未夹住不让递物者松手、退回重试（最多 2 次）；move_end
   后同样加结束位姿伺服修正。
3. place_ground：失败主因 MLP place 未下降、120 步预算耗尽
   后在 z~30cm/xy 偏差 20cm+ 高空松开。改：释放前伺服对准
   目标区中心（视觉 target_est）-> 竖直慢降到 cube z~2cm
   -> 松开 -> 慢速竖直撤退防带偏。成功判据不变。
4. home 观察位：旧 HOME 全零关节角相机光轴近水平，桌面
   覆盖率 1.2%、核心区 0%、方块/目标可见率 0%。关节网格
   系统搜索（search_home_v074.py）选 q=[0,-0.8,-0.3,1.55,
   1.57,open]：核心覆盖约 99%、方块/目标可见 100%、障碍
   可见约 80%。home() 改归位到该观察姿态。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import skills_v073 as SK3

HOME_Q074 = np.array([0.0, -0.8, -0.3, 1.55, 1.57, E.GRIP_OPEN])


class CerebellumV074(SK3.CerebellumV073):
    AIR_CLOSE_RATE = 0.03
    AIR_CLOSE_STEPS = 100
    AIR_SEAT_SERVO = False
    AIR_DEEP = 0.0
    AIR_GRIP_HOLD = 0.03
    AIR_SEAT_Z = 0.01  # 座位 z 目标（变体实验最优，见 exp_air_v074）
    AIR_SETTLE = 0
    # ---------------------------------------------------------- 伺服基元
    def _servo_step(self, goal_tip, pitch, stage, skill,
                    gain=0.5, max_dq=0.035, grip="hold", gain_o=0.5):
        dq = E.ik_dq(np.asarray(goal_tip, float), pitch,
                     gain_p=gain, gain_o=gain_o, max_dq=max_dq)
        if grip == "hold":
            dq[5] = -getattr(self, "AIR_GRIP_HOLD", 0.02) if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
        elif grip == "open":
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
        elif grip == "release":
            dq[5] = 0.07 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
        if self.air_hold is not None:
            self.air_hold.apply()
        if self.step_count % 2 == 0:
            self._vision_update()
        self.current_skill, self.current_stage = skill, stage
        self._execute(dq, stage)
        return float(np.linalg.norm(np.asarray(goal_tip) - E.tip_pos()))

    def _servo_to(self, goal_tip, pitch, stage, skill, max_steps=90,
                  tol=0.008, gain=0.5, max_dq=0.035, grip="hold",
                  min_steps=8, gain_o=0.5):
        err = 9.9
        for t in range(max_steps):
            err = self._servo_step(goal_tip, pitch, stage, skill,
                                   gain=gain, max_dq=max_dq, grip=grip,
                                   gain_o=gain_o)
            if err < tol and t >= min_steps:
                break
        return err

    def _seat_cube_est(self):
        """本体座位模型预测的持物方块中心。"""
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        return E.tip_pos() + R @ E.GRASP_LOCAL

    def _end_pose_correct(self, end_pose, skill, max_steps=100):
        """结束位姿伺服修正：座位模型为主、腕部视觉估计融合。

        诊断：座位偏差均值 0.86cm，held 时视觉估计误差 3.58cm，
        故视觉只做阻尼校正——多帧中值估计与座位预测偏差在
        1.5-6cm 间时，按 0.4 倍修正目标（防视觉噪声反噬）。
        """
        end_pos = np.asarray(end_pose["pos"], float)
        pitch = np.radians(end_pose["pitch_deg"])
        samples = []
        for _ in range(6):
            self._vision_update()
            if self.cube_est is not None:
                samples.append(np.asarray(self.cube_est, float))
        offset = np.zeros(3)
        if len(samples) >= 3:
            med = np.median(np.array(samples), axis=0)
            dev = med - self._seat_cube_est()
            if 0.015 < np.linalg.norm(dev) < 0.06:
                offset = 0.4 * dev
        goal = E.grasp_tip(end_pos - offset, pitch)
        # 末段降速：先快后慢两段
        err = self._servo_to(goal, pitch, "move_end_correct", skill,
                             max_steps=max_steps // 2, tol=0.02,
                             gain=0.5, max_dq=0.04)
        err = self._servo_to(goal, pitch, "move_end_correct", skill,
                             max_steps=max_steps // 2, tol=0.007,
                             gain=0.45, max_dq=0.022)
        return err

    # ---------------------------------------------------------- 地面抓取
    def grasp_ground(self, target=None, end_pose=None,
                     timeout_steps=620):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        budget = {"hover": 140, "descend": 150, "close": 61,
                  "lift": 130, "move_end": 60}
        stage, t_stage = "hover", 0
        empty = False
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
                if np.linalg.norm(E.grasp_tip(self.grasp_point)
                                  - tip) < 0.012 \
                        or t_stage > budget[stage]:
                    stage, t_stage = "close", 0
            elif stage == "close":
                if t_stage > 60:
                    stage, t_stage = "lift", 0
            elif stage == "lift":
                if cube[2] > 0.12 or t_stage > budget[stage]:
                    if cube[2] <= 0.055:
                        empty = True
                        break
                    stage, t_stage = "move_end", 0
            elif stage == "move_end":
                goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                                   np.radians(end_pose["pitch_deg"]))
                if (np.linalg.norm(goal - tip) < 0.035 and t_stage > 10) \
                        or t_stage > budget[stage]:
                    break
        if empty:
            r = self._result("grasp_ground", "failed", t0, tw,
                             reason="empty_grasp",
                             hover_err_m=self.hover_err,
                             cube_z_est=float(self._cube()[2]))
            r["holding"] = self._holding()
            r["cube_z_est"] = None if self.cube_est is None \
                else float(self.cube_est[2])
            self.skill_calls[-1] = r
            return r
        # 末端伺服修正段（v0.7.4）
        self._end_pose_correct(end_pose, "grasp_ground")
        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(cube - np.asarray(end_pose["pos"])))
        goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                           np.radians(end_pose["pitch_deg"]))
        tip_err = float(np.linalg.norm(goal - E.tip_pos()))
        holding = self._holding()
        ok = holding and tip_err < 0.07
        r = self._result("grasp_ground",
                         "success" if ok else "failed", t0, tw,
                         reason=None if ok else "end_miss",
                         end_err_est_m=err, tip_err_m=tip_err,
                         pitch_deg=G.pitch_of_gripper(),
                         hover_err_m=self.hover_err)
        r["holding"] = holding
        r["cube_z_est"] = None if self.cube_est is None \
            else float(self.cube_est[2])
        self.skill_calls[-1] = r
        return r

    # ---------------------------------------------------------- 空中抓取
    def _air_dwell_est(self, steps=12):
        """原地多帧融合测距：保持姿态采集 cube_est 中值。"""
        samples = []
        q_hold = E.DATA.qpos[:6].copy()
        for _ in range(steps):
            dq = np.clip((q_hold - E.DATA.qpos[:6]) * 0.5, -0.03, 0.03)
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
            if self.air_hold is not None:
                self.air_hold.apply()
            self._vision_update()
            if self.cube_est is not None:
                samples.append(np.asarray(self.cube_est, float))
            self.current_skill, self.current_stage = \
                "grasp_air", "air_align"
            self._execute(dq, "air_align")
        if len(samples) >= 4:
            return np.median(np.array(samples), axis=0)
        return None

    def _air_goal(self, cube0, pitch0):
        if self.AIR_SEAT_SERVO or self.AIR_SEAT_Z is not None:
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            local = E.GRASP_LOCAL.copy()
            if self.AIR_SEAT_Z is not None:
                local[2] = self.AIR_SEAT_Z
            goal = cube0 - R @ local
        else:
            goal = E.grasp_tip(cube0, pitch0)
        if self.AIR_DEEP:
            Rd = E.desired_frame(cube0, pitch0)
            goal = goal + Rd[:, 0] * self.AIR_DEEP
        return goal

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
        retries = 0
        try:
            # 观测位归位 + 多帧融合（v0.7.4）
            for _ in range(45):
                if self.air_hold is not None:
                    self.air_hold.apply()
                dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH,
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
                # approach：学习模型到 standoff
                stage, t_stage = "approach", 0
                while self.step_count - t0 < timeout_steps:
                    cube0 = self._cube()
                    pitch0 = G.air_pitch_for_height(cube0[2])
                    Rd = E.desired_frame(cube0, pitch0)
                    goal = E.grasp_tip(cube0, pitch0) - Rd[:, 0] * 0.10
                    if stage == "approach":
                        self._act(stage, skill="grasp_air",
                                  end_pose=end_pose)
                    t_stage += 1
                    if (np.linalg.norm(goal - E.tip_pos()) < 0.03
                            and t_stage > 10) or t_stage > 140:
                        break
                # standoff 对准 dwell：多帧融合再终段推进
                fused = self._air_dwell_est(10)
                if fused is not None:
                    self.cube_est = fused
                    self.vision.cube_est = fused
                # advance：慢速终段，连续视觉伺服，容差收紧
                for t in range(130):
                    cube0 = self._cube()
                    pitch0 = G.air_pitch_for_height(cube0[2])
                    goal = self._air_goal(cube0, pitch0)
                    err = self._servo_step(goal, pitch0, "advance",
                                           "grasp_air", gain=0.45,
                                           max_dq=0.028, grip="open")
                    if err < 0.009 and t > 12:
                        break
                # close：降速闭合 + 伺服保持对准
                for t in range(self.AIR_CLOSE_STEPS):
                    cube0 = self._cube()
                    pitch0 = G.air_pitch_for_height(cube0[2])
                    goal = self._air_goal(cube0, pitch0)
                    dq = E.ik_dq(goal, pitch0, gain_p=0.35,
                                 max_dq=0.015)
                    dq[5] = -self.AIR_CLOSE_RATE if E.DATA.qpos[5] > E.GRIP_CLOSE \
                        else 0.0
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    if self.step_count % 2 == 0:
                        self._vision_update()
                    self.current_skill = "grasp_air"
                    self.current_stage = "close"
                    self._execute(dq, "close")
                # 本体夹持确认：q5 停在持物角才让递物者松手
                if E.DATA.qpos[5] > 0.10 or retries >= 2 \
                        or self.step_count - t0 > timeout_steps - 200:
                    break
                retries += 1
                # 退回 standoff 重对准（递物者仍悬持）
                cube0 = self._cube()
                pitch0 = G.air_pitch_for_height(cube0[2])
                Rd = E.desired_frame(cube0, pitch0)
                goal = E.grasp_tip(cube0, pitch0) - Rd[:, 0] * 0.09
                self._servo_to(goal, pitch0, "advance", "grasp_air",
                               max_steps=60, tol=0.015, gain=0.5,
                               max_dq=0.04, grip="open")
            for _ in range(self.AIR_SETTLE):
                dq = np.zeros(6)
                dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
                if self.air_hold is not None:
                    self.air_hold.apply()
                self.current_skill, self.current_stage = \
                    "grasp_air", "close"
                self._execute(dq, "close")
            if self.air_hold is not None:
                self.air_hold.release()
            # move_end 伺服 + 结束位姿修正
            self._end_pose_correct(end_pose, "grasp_air",
                                   max_steps=170)
        finally:
            self.air_hold = None
            self.vision.plane_fusion = True
        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(
            cube - np.asarray(end_pose["pos"])))
        goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                           np.radians(end_pose["pitch_deg"]))
        tip_err = float(np.linalg.norm(goal - E.tip_pos()))
        holding = self._holding()
        ok = holding and tip_err < 0.07
        return self._result(
            "grasp_air", "success" if ok else "failed", t0, tw,
            reason=None if ok else "empty_grasp/end_miss",
            end_err_est_m=err, tip_err_m=tip_err,
            air_retries=retries,
            pitch_deg=G.pitch_of_gripper())

    # ---------------------------------------------------------- 放置
    def place_ground(self, zone=None, timeout_steps=320):
        t0, tw = self.step_count, time.time()
        pitch = E.GRASP_PITCH
        empty_steps = 0

        def slipped():
            nonlocal empty_steps
            if E.DATA.qpos[5] < -0.10:
                empty_steps += 1
            else:
                empty_steps = 0
            return empty_steps > 5

        # 1) 对准+2) 竖直慢降：座位相对修正（专家式 goal=
        # tip+期望方块-座位预测），位置优先 IK（gain_o 低，
        # 防腕限位下姿态误差拖垮位置，诊断 ep19 发散）
        for t in range(190):
            tgt = self._target_est()
            seat = self._seat_cube_est()
            if t < 70 and seat[2] > 0.10:
                desired = np.array([tgt[0], tgt[1],
                                    float(np.clip(seat[2], 0.13, 0.20))])
                max_dq = 0.04
            else:
                desired = np.array([tgt[0], tgt[1], 0.021])
                max_dq = 0.028
            corr = np.clip(desired - seat, -0.06, 0.06)
            goal = E.tip_pos() + corr
            self._servo_step(goal, pitch, "place", "place_ground",
                             gain=0.55, max_dq=max_dq, grip="hold",
                             gain_o=0.08)
            cube = self._cube()
            if slipped() and t > 12:
                if self.cube_est is not None and cube[2] < 0.05 \
                        and np.linalg.norm(cube[:2] - tgt) < 0.09:
                    break
                return self._place_fail(t0, tw)
            if t > 70 and ((self.cube_est is not None
                            and cube[2] < 0.03)
                           or np.linalg.norm(desired - seat) < 0.012):
                break
        # 3) 稳定后松开（保持末端位置）
        tip_hold = E.tip_pos().copy()
        for t in range(30):
            self._servo_step(tip_hold, pitch, "open", "place_ground",
                             gain=0.4, max_dq=0.015, grip="release")
        # 4) 慢速竖直撤退防带偏，再斜撤
        goal = tip_hold + np.array([0, 0, 0.13])
        self._servo_to(goal, pitch, "retreat", "place_ground",
                       max_steps=70, tol=0.015, gain=0.45,
                       max_dq=0.03, grip="open", gain_o=0.08)
        self._vision_update()
        cube, tgt = self._cube(), self._target_est()
        err = float(np.linalg.norm(cube[:2] - tgt))
        ok = err < 0.06 and cube[2] < 0.05
        return self._result("place_ground",
                            "success" if ok else "failed", t0, tw,
                            reason=None if ok else "miss",
                            place_err_est_m=err)

    def _place_fail(self, t0, tw):
        return self._result("place_ground", "failed", t0, tw,
                            reason="slip")

    # ---------------------------------------------------------- home
    def home(self, timeout_steps=260):
        """归位到最优观察姿态 HOME_Q074（覆盖率搜索见
        search_home_v074.py）：先抬升安全高度，再关节插值。"""
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        safe_z = float(np.clip(
            max([o["h"] for o in self.obstacles], default=0.0) + 0.13,
            0.26, 0.34))
        for t in range(70):
            tip = E.tip_pos()
            if tip[2] >= safe_z - 0.01:
                break
            dq = E.ik_dq(np.array([tip[0], tip[1], safe_z]),
                         E.GRASP_PITCH, gain_p=0.5, max_dq=0.045)
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
            self._act_dq(dq, "home_lift", "home")
        q_start = E.DATA.qpos[:6].copy()
        q_mid = np.array([0.0, -0.5, 0.9, 0.6, 1.57, E.GRIP_OPEN])
        steps = 120
        for t in range(1, steps + 1):
            u = t / steps
            u = u * u * (3 - 2 * u)
            if u < 0.5:
                q_goal = (1 - u * 2) * q_start + u * 2 * q_mid
            else:
                q_goal = (2 - u * 2) * q_mid + (u * 2 - 1) * HOME_Q074
            dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.55,
                         -0.06, 0.06)
            self._act_dq(dq, "home_return", "home")
        for t in range(50):
            err = HOME_Q074 - E.DATA.qpos[:6]
            if np.max(np.abs(err)) < 0.025:
                break
            self._act_dq(np.clip(err * 0.5, -0.05, 0.05),
                         "home_settle", "home")
        joint_err = float(np.max(np.abs(HOME_Q074
                                        - E.DATA.qpos[:6])))
        ok = joint_err < 0.08
        return self._result("home", "success" if ok else "failed",
                            t0, tw, joint_err_rad=joint_err,
                            collision_steps=int(self.collision_steps
                                                - col0))


def run_episode_v074(models, cube_xy, target, obstacles, rng=None,
                     dr=None, record=None, use_safety=True,
                     max_attempts=3, finish_home=True):
    """大脑固定串联 v0.7.4（调度同 v0.7.3，运行时 v074）。"""
    rng = rng or np.random.default_rng()
    cb = CerebellumV074(models, target, obstacles, dr=dr,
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
            c = cb.carry_avoid()
            if c["status"] != "success":
                cb._vision_update()
                cube_est, tgt_est = cb.cube_est, cb._target_est()
                if cube_est is not None \
                        and np.linalg.norm(cube_est[:2]
                                           - tgt_est) < 0.06 \
                        and cube_est[2] < 0.05:
                    placed_ok = True
                    break
                if cb.attempts >= max_attempts:
                    break
                continue
            p = cb.place_ground()
            if p["status"] == "success":
                placed_ok = True
                break
            cb._vision_update()
            if cb.cube_est is not None \
                    and np.linalg.norm(cb.cube_est[:2]
                                       - cb._target_est()) < 0.06 \
                    and cb.cube_est[2] < 0.05:
                placed_ok = True
                break
            if cb.attempts >= max_attempts \
                    or p.get("reason") != "slip":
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
