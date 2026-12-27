"""笨笨 v0.7.5：搬运技能按起点/终点分四种（用户 2026-12-26 设计）。

用户设计：搬运也要分空中/地面 x 空中/地面，全部支持指定位置+角度：
1. carry_ground_ground(dest_pos, dest_pitch_deg)
   地面抓起状态 -> 搬到地面指定位置角度放下（组合链主力，
   整合旧 carry_avoid + place_ground，并新增终点 pitch 指定）
2. carry_ground_air(dest_pos, dest_pitch_deg)
   地面抓起状态 -> 空中指定位置角度停住悬持（递给人前置/展示）
3. carry_air_ground(dest_pos, dest_pitch_deg)
   空中接住状态 -> 地面指定位置角度放下
4. carry_air_air(dest_pos, dest_pitch_deg)
   空中接住状态 -> 空中另一指定位置角度悬持（换手/调整递接姿态）

四者共用同一搬运原语（持物状态下起点来源不影响物理，差异在
座位深度/起始 pitch 与终点是放下还是悬持）：
抬升到避障巡航高度 -> 柱坐标弧线搬运（pitch 同步插值到目标角，
视觉障碍斥力修正）-> 末端位姿修正（位置+pitch 闭环）->
地面终点再座位相对伺服慢降/低释放/竖直撤退，空中终点悬持确认。
防滑脱：全程夹持力保持（横纹垫场景）、pitch 变化在巡航高度
平滑完成、q5 空夹滑脱检测即报 structured failure。

pitch 遗留短板攻坚（diag 2026-12-26）：旧 IK 位置权重过高
（resid 位置/1mm vs 姿态/10mrad）把姿态挤掉，随机结束位姿
pitch 误差均值 8-22°。平衡权重（位置/2mm、姿态/4mrad）数值
IK 后 pitch 误差均值 2.9°、tip 误差 1.9cm（30 随机位姿 FK
验证）——位姿本可达，是权重取舍问题。_end_pose_correct 改为
粗伺服接近 + 平衡权重数值 IK 求目标关节角 + 关节轨迹到位，
grasp_ground/grasp_air 的结束位姿修正同步受益。

旧技能兼容：carry_avoid（搬到目标区上方、无 pitch 指定）、
place_ground（地面释放段）、place_air（空中悬持等取走）保留
不变；新四技能为大脑推荐调用，替代关系见 SKILL_SPECS_V075。
RL 未启动。
"""
import copy
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v072 as SK2
import skills_v074 as SK4

CARRY_SKILLS = ["carry_ground_ground", "carry_ground_air",
                "carry_air_ground", "carry_air_air"]

_DEST_SCHEMA = {
    "dest_pos": {"type": "array",
                 "description": "终点方块中心位置 xyz（米）；地面终点 "
                                "z 钳制到桌面，空中终点 z 0.12-0.30"},
    "dest_pitch_deg": {"type": "number",
                       "description": "终点夹爪俯仰角（度，25-80）"}}


def _carry_spec(desc, pre, crit, timeout=620):
    return {"description": desc,
            "parameters": {"type": "object",
                           "properties": dict(_DEST_SCHEMA),
                           "required": ["dest_pos", "dest_pitch_deg"]},
            "preconditions": pre,
            "success_criteria": crit,
            "timeout_steps": timeout,
            "returns": "status/reason(not_holding/slip/end_miss)/"
                       "end_err_est_m/pitch_deg/pitch_err_deg/holding/"
                       "slipped/collision_steps/steps"}


SKILL_SPECS_V075 = copy.deepcopy(SK2.SKILL_SPECS_V072)
SKILL_SPECS_V075.update({
    "carry_ground_ground": _carry_spec(
        "地面抓起状态搬运到地面指定位置和角度放下（避障/防滑脱/"
        "终点位置+pitch 伺服修正/低释放竖直撤退）；整合旧 "
        "carry_avoid+place_ground 并新增 pitch 指定，大脑推荐调用",
        ["grasp_ground 成功、夹爪持物"],
        "方块落入终点（xy 误差<6cm）且释放前 pitch 误差<=15°"),
    "carry_ground_air": _carry_spec(
        "地面抓起状态搬运到空中指定位置和角度停住悬持"
        "（递给人前置/展示；等取走用 place_air）",
        ["grasp_ground 成功、夹爪持物"],
        "持物停到终点位姿（误差<6cm、pitch 误差<=15°）并悬持"),
    "carry_air_ground": _carry_spec(
        "空中接住状态搬运到地面指定位置和角度放下",
        ["grasp_air 成功、夹爪持物"],
        "方块落入终点（xy 误差<6cm）且释放前 pitch 误差<=15°"),
    "carry_air_air": _carry_spec(
        "空中接住状态搬运到空中另一指定位置和角度悬持"
        "（换手/调整递接姿态）",
        ["grasp_air 成功、夹爪持物"],
        "持物停到终点位姿（误差<6cm、pitch 误差<=15°）并悬持"),
})
# 旧技能替代关系注明（保留兼容）
SKILL_SPECS_V075["carry_avoid"]["description"] += \
    "；v0.7.5 起推荐 carry_ground_ground/carry_ground_air" \
    "（带终点 pitch），本技能保留兼容"
SKILL_SPECS_V075["place_ground"]["description"] += \
    "；v0.7.5 起其释放段已整合进 carry_*_ground，本技能保留兼容"
SKILL_SPECS_V075["place_air"]["description"] += \
    "；v0.7.5 起先 carry_*_air 到交接位姿再调用本技能等取走"


class CerebellumV075(SK4.CerebellumV074):
    # 释放变体实验（10 集）：back_then_up 误差 3.3cm 最优
    # （back_up 3.8/vertical 3.9/vertical68 4.3/slow_lift 3.7）
    RELEASE_MODE = "back_then_up"
    # ---------------------------------------------------- 位姿 IK
    def _solve_q_pose(self, goal_tip, pitch_deg):
        """平衡权重数值 IK：位置+pitch 同时闭环（见文件头诊断）。"""
        from scipy.optimize import least_squares
        goal = np.asarray(goal_tip, float)
        Rd = E.desired_frame(goal, np.radians(pitch_deg))
        q_ref = E.DATA.qpos[:5].copy()
        fk = mujoco.MjData(E.MODEL)
        fk.qpos[:] = E.DATA.qpos[:]

        def resid(q5j):
            fk.qpos[:5] = q5j
            mujoco.mj_forward(E.MODEL, fk)
            tip = fk.site("gripperframe").xpos
            R = fk.site("gripperframe").xmat.reshape(3, 3)
            e_o = 0.5 * (np.cross(R[:, 0], Rd[:, 0])
                         + np.cross(R[:, 2], Rd[:, 2]))
            return np.concatenate([(tip - goal) / 0.002,
                                   e_o / 0.004,
                                   (q5j - q_ref) / 1.2])

        sol = least_squares(
            resid, np.clip(q_ref, E.Q_MIN[:5] + 0.02,
                           E.Q_MAX[:5] - 0.02),
            bounds=(E.Q_MIN[:5] + 0.01, E.Q_MAX[:5] - 0.01),
            xtol=1e-10, ftol=1e-10)
        fk.qpos[:5] = sol.x
        mujoco.mj_forward(E.MODEL, fk)
        tip_err = float(np.linalg.norm(
            fk.site("gripperframe").xpos - goal))
        R = fk.site("gripperframe").xmat.reshape(3, 3)
        pitch_err = float(abs(np.degrees(np.arcsin(
            np.clip(-R[2, 0], -1, 1))) - pitch_deg))
        return sol.x, tip_err, pitch_err

    def _drive_q_hold(self, q_goal5, skill, stage, max_dq=0.035):
        """关节轨迹到位（持物夹紧），步数随关节距离。"""
        dist = float(np.max(np.abs(q_goal5 - E.DATA.qpos[:5])))
        steps = int(np.clip(dist / 0.012, 45, 120))
        q_start = E.DATA.qpos[:5].copy()
        for t in range(1, steps + 21):
            u = min(t / steps, 1.0)
            u = u * u * (3 - 2 * u)
            q_interp = (1 - u) * q_start + u * q_goal5
            dq = np.zeros(6)
            dq[:5] = np.clip((q_interp - E.DATA.qpos[:5]) * 0.6,
                             -max_dq, max_dq)
            dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
            self.current_skill, self.current_stage = skill, stage
            self._execute(dq, stage)

    def _end_pose_correct(self, end_pose, skill, max_steps=170):
        """结束位姿修正 v0.7.5：视觉座位偏差阻尼校正（同 v0.7.4）
        + 粗伺服接近 + 平衡权重数值 IK 关节轨迹（pitch 闭环）。"""
        end_pos = np.asarray(end_pose["pos"], float)
        pitch_deg = float(end_pose["pitch_deg"])
        pitch = np.radians(pitch_deg)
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
        if np.linalg.norm(goal - E.tip_pos()) > 0.05:
            self._servo_to(goal, pitch, "move_end_correct", skill,
                           max_steps=max_steps // 3, tol=0.03,
                           gain=0.5, max_dq=0.04, gain_o=0.6)
        q_goal, _, _ = self._solve_q_pose(goal, pitch_deg)
        self._drive_q_hold(q_goal, skill, "move_end_correct")
        return float(np.linalg.norm(goal - E.tip_pos()))

    # ---------------------------------------------------- 搬运原语
    def _obstacle_push(self, tip):
        """视觉障碍斥力（同 safety_filter 口径，pitch 保持）。"""
        push = np.zeros(3)
        for o in self.obs_est or []:
            d = tip[:2] - np.asarray(o["xy"], float)
            dist = np.linalg.norm(d)
            margin = o.get("r", 0.028) + 0.06
            if tip[2] < o["h"] + 0.07 and dist < margin and dist > 1e-6:
                push[:2] += (d / dist) * (margin - dist)
                push[2] += 0.04
        return push

    def _carry_transport(self, dest_pos, dest_pitch_deg, skill,
                         timeout_steps):
        """持物避障搬运到 dest 上方巡航位并完成 pitch 插值；
        返回 (ok, reason)。终点修正由调用方做。"""
        dest_pos = np.asarray(dest_pos, float)
        pitch_dest = np.radians(dest_pitch_deg)
        pitch_start = np.radians(G.pitch_of_gripper())
        seat = self._seat_cube_est()
        obs_h = max([o["h"] for o in self.obstacles], default=0.0)
        transit_z = float(np.clip(
            max(seat[2], dest_pos[2] + 0.02, obs_h + 0.10, 0.20),
            0.20, 0.33))
        # 1) 抬升到巡航高度（保持当前 pitch，防低空 pitch 变化刮擦）
        empty = 0
        for t in range(80):
            tip = E.tip_pos()
            seat = self._seat_cube_est()
            if seat[2] >= transit_z - 0.01 and t > 8:
                break
            goal = tip + np.array([0, 0, transit_z - seat[2]])
            self._servo_step(goal, pitch_start, "carry", skill,
                             gain=0.5, max_dq=0.04, gain_o=0.6)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty > 5:
                    return False, "slip"
            else:
                empty = 0
        # 2) 柱坐标弧线搬运 + pitch 平滑插值
        tip0 = E.tip_pos().copy()
        dest_tip = E.grasp_tip(dest_pos, pitch_dest)
        seat_off = dest_tip - dest_pos
        dest_transit = dest_pos + seat_off
        dest_transit[2] = max(dest_transit[2],
                              dest_tip[2] + (transit_z - dest_pos[2]))
        dist = float(np.linalg.norm(dest_transit - tip0))
        steps = int(np.clip(dist / 0.0032, 70, 190))
        steps = min(steps, max(timeout_steps - 220, 50))
        ra, rb = np.linalg.norm(tip0[:2]), np.linalg.norm(
            dest_transit[:2])
        tha = np.arctan2(tip0[1], tip0[0])
        thb = np.arctan2(dest_transit[1], dest_transit[0])
        dth = (thb - tha + np.pi) % (2 * np.pi) - np.pi
        empty = 0
        for t in range(1, steps + 16):
            u = min(t / steps, 1.0)
            u = u * u * (3 - 2 * u)
            r = (1 - u) * ra + u * rb
            th = tha + u * dth
            goal = np.array([r * np.cos(th), r * np.sin(th),
                             (1 - u) * tip0[2] + u * dest_transit[2]
                             + 0.03 * np.sin(np.pi * u)])
            pitch = (1 - u) * pitch_start + u * pitch_dest
            goal = goal + self._obstacle_push(E.tip_pos())
            self._servo_step(goal, pitch, "carry", skill,
                             gain=0.55, max_dq=0.045, gain_o=0.7)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty > 5 and t > 15:
                    return False, "slip"
            else:
                empty = 0
        return True, None

    def _carry_common(self, skill, dest_pos, dest_pitch_deg,
                      end_kind, timeout_steps=620):
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        dest_pos = np.asarray(dest_pos, float).copy()
        if end_kind == "ground":
            dest_pos[2] = 0.018  # 地面终点 z 钳制桌面
        dest_pitch_deg = float(np.clip(dest_pitch_deg, 25, 80))

        def finish(status, reason, **kw):
            r = self._result(
                skill, status, t0, tw, reason=reason,
                dest_pos=[float(v) for v in dest_pos],
                dest_pitch_deg=dest_pitch_deg,
                pitch_deg=G.pitch_of_gripper(),
                pitch_err_deg=float(abs(
                    G.pitch_of_gripper() - dest_pitch_deg)),
                holding=bool(self._holding()),
                collision_steps=int(self.collision_steps - col0),
                **kw)
            return r

        self._vision_update()
        seat = self._seat_cube_est()
        if not self._holding() or seat[2] < 0.05:
            return finish("failed", "not_holding", slipped=False,
                          end_err_est_m=float(np.linalg.norm(
                              seat - dest_pos)))
        ok, reason = self._carry_transport(
            dest_pos, dest_pitch_deg, skill, timeout_steps)
        if not ok:
            return finish("failed", reason, slipped=True,
                          end_err_est_m=float(np.linalg.norm(
                              self._seat_cube_est() - dest_pos)))
        if end_kind == "air":
            self._end_pose_correct(
                {"pos": dest_pos, "pitch_deg": dest_pitch_deg}, skill)
            # 悬持确认：原地保持 20 步看滑脱/漂移
            q_hold = E.DATA.qpos[:6].copy()
            for _ in range(20):
                dq = np.clip((q_hold - E.DATA.qpos[:6]) * 0.5,
                             -0.03, 0.03)
                dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                    else 0.0
                self.current_skill, self.current_stage = skill, "hold"
                self._execute(dq, "hold")
            seat = self._seat_cube_est()
            err = float(np.linalg.norm(seat - dest_pos))
            pitch_err = abs(G.pitch_of_gripper() - dest_pitch_deg)
            ok = self._holding() and err < 0.06 and pitch_err <= 15
            return finish("success" if ok else "failed",
                          None if ok else
                          ("slip" if not self._holding()
                           else "end_miss"),
                          slipped=bool(not self._holding()),
                          end_err_est_m=err)
        # 地面终点：先到终点上方 7cm 完成 pitch 修正，再慢降释放
        hover = dest_pos + np.array([0, 0, 0.07])
        self._end_pose_correct(
            {"pos": hover, "pitch_deg": dest_pitch_deg}, skill)
        pitch = np.radians(dest_pitch_deg)
        slipped = False
        # 慢降改数值 IK 关节轨迹（伺服慢降 pitch 漂移，评估
        # pitch 判据卡掉约 13%）：座位偏差用视觉中值校正，
        # 到位后 xy 偏差大再修正一轮
        for _round in range(2):
            samples = []
            for _ in range(6):
                self._vision_update()
                if self.cube_est is not None:
                    samples.append(np.asarray(self.cube_est, float))
            offset = np.zeros(3)
            if len(samples) >= 3:
                dev = np.median(np.array(samples), axis=0) \
                    - self._seat_cube_est()
                if np.linalg.norm(dev) < 0.06:
                    offset = dev
            desired = np.array([dest_pos[0], dest_pos[1], 0.021])
            goal = E.grasp_tip(desired - offset, pitch)
            q_goal, _, _ = self._solve_q_pose(goal, dest_pitch_deg)
            self._drive_q_hold(q_goal, skill, "place", max_dq=0.025)
            if E.DATA.qpos[5] < -0.10:
                slipped = True
                break
            seat = self._seat_cube_est()
            if np.linalg.norm(seat[:2] - dest_pos[:2]) < 0.025:
                break
        # 释放前位姿（pitch 判据在此刻）
        seat = self._seat_cube_est()
        pre_err = float(np.linalg.norm(seat[:2] - dest_pos[:2]))
        pre_pitch = G.pitch_of_gripper()
        pre_pitch_err = float(abs(pre_pitch - dest_pitch_deg))
        if not slipped:
            # 慢速松开（快开颚口横扫方块，诊断 final-pre 偏差
            # 可达 20cm）+ 沿夹爪后向抽出再抬升（浅 pitch 时
            # 竖直撤退颚部拖带方块）
            tip_hold = E.tip_pos().copy()
            mode = self.RELEASE_MODE
            open_steps = 90 if mode == "slow_lift" else 45
            for t in range(open_steps):
                goal_o = tip_hold + (np.array([0, 0, 0.012])
                                     * min(t / open_steps, 1.0)
                                     if mode == "slow_lift" else 0)
                dq = E.ik_dq(goal_o, pitch, gain_p=0.4,
                             gain_o=0.45, max_dq=0.015)
                dq[5] = (0.012 if mode == "slow_lift" else 0.025) \
                    if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
                self.current_skill, self.current_stage = skill, "open"
                self._execute(dq, "open")
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            if mode in ("vertical", "slow_lift"):
                goal = tip_hold + np.array([0, 0, 0.13])
                rpitch = pitch
            elif mode == "vertical68":
                goal = tip_hold + np.array([0, 0, 0.13])
                rpitch = E.GRASP_PITCH
            elif mode == "back_then_up":
                goal = tip_hold - R[:, 0] * 0.10
                self._servo_to(goal, pitch, "retreat", skill,
                               max_steps=70, tol=0.015, gain=0.45,
                               max_dq=0.025, grip="open", gain_o=0.3)
                goal = E.tip_pos() + np.array([0, 0, 0.12])
                rpitch = pitch
            else:  # back_up
                goal = tip_hold - R[:, 0] * 0.09 \
                    + np.array([0, 0, 0.10])
                rpitch = pitch
            self._servo_to(goal, rpitch, "retreat", skill,
                           max_steps=80, tol=0.015, gain=0.45,
                           max_dq=0.03, grip="open", gain_o=0.3)
        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(cube[:2] - dest_pos[:2]))
        ok = (not slipped and err < 0.06 and cube[2] < 0.05
              and pre_pitch_err <= 15)
        r = finish("success" if ok else "failed",
                   None if ok else ("slip" if slipped else "end_miss"),
                   slipped=bool(slipped), end_err_est_m=err,
                   pre_release_err_m=pre_err)
        # pitch 判据是释放前时刻，覆盖 finish 的撤退后 pitch
        r["pitch_err_deg"] = pre_pitch_err
        r["pitch_deg"] = float(pre_pitch)
        self.skill_calls[-1] = r
        return r

    # ---------------------------------------------------- 四种搬运
    def carry_ground_ground(self, dest_pos, dest_pitch_deg,
                            timeout_steps=620):
        return self._carry_common("carry_ground_ground", dest_pos,
                                  dest_pitch_deg, "ground",
                                  timeout_steps)

    def carry_ground_air(self, dest_pos, dest_pitch_deg,
                         timeout_steps=620):
        return self._carry_common("carry_ground_air", dest_pos,
                                  dest_pitch_deg, "air",
                                  timeout_steps)

    def carry_air_ground(self, dest_pos, dest_pitch_deg,
                         timeout_steps=620):
        return self._carry_common("carry_air_ground", dest_pos,
                                  dest_pitch_deg, "ground",
                                  timeout_steps)

    def carry_air_air(self, dest_pos, dest_pitch_deg,
                      timeout_steps=620):
        return self._carry_common("carry_air_air", dest_pos,
                                  dest_pitch_deg, "air",
                                  timeout_steps)


def run_episode_v075(models, cube_xy, target, obstacles, rng=None,
                     dr=None, record=None, use_safety=True,
                     max_attempts=3, finish_home=True):
    """大脑固定串联 v0.7.5：search -> grasp_ground ->
    carry_ground_ground(目标区, pitch 68) -> home；失败 retry。"""
    rng = rng or np.random.default_rng()
    cb = CerebellumV075(models, target, obstacles, dr=dr,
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
