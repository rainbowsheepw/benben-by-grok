"""笨笨 v0.7.3：深横纹橡胶垫 + 空中视觉治本 + 失败态 DAgger。

用户补充（2026-12-26）：夹爪颚部改成带深横纹的橡胶垫防滑脱。
- scene_v073.xml：垫总厚 2.2mm（底垫 1.2 + 横纹凸条 1.0，
  条宽 2.2mm/间距 4.4mm/沟深 1.0mm，横纹垂直于滑脱方向
  gf x），凸条内表面与 v0.7.2 光滑垫共面，夹板标定不变。
- 等效摩擦名义 mu=1.7（橡胶实测 0.8-1.5 + 横纹咬合），
  DR mu 1.2-2.2（磨损/材质差异）。对比光滑垫 mu=1.2、
  无垫原颚面 mu=4.0（仿真补偿，非物理）。
- 真机 BOM：深横纹橡胶垫（硅胶/橡胶，18x22x2.2mm x2，
  横纹沟深约 1mm）列入采购清单，粘贴/卡扣固定颚面。

空中视觉（wrist_camera_v4）：方块密网格渲染恢复面积物理
规律 + 包围盒测距融合 + 平面融合高度门控 + DR 跟踪器尊重
plane_fusion 开关。空中 z 偏差 -14.1cm -> -2.7cm（标定集），
grasp_air 去掉 +4.5cm 策略补丁。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import skills_v07 as SK
import skills_v072 as SK2
import domain_randomization_v3 as DR3
from wrist_camera_v4 import VisionTrackerV4

PAD_MU_NOMINAL = 1.7
PAD_MU_DR = (1.2, 2.2)
PAD_GEOMS = [E.MODEL.geom(i).name for i in range(E.MODEL.ngeom)
             if E.MODEL.geom(i).name.startswith("pad_")]


def set_pad_mu(mu):
    for name in PAD_GEOMS:
        gid = E.MODEL.geom(name).id
        E.MODEL.geom_friction[gid] = [mu, 0.05, 0.001]
        E.MODEL.geom_condim[gid] = 4
        E.MODEL.geom_solref[gid] = [0.01, 1.0]
        E.MODEL.geom_solimp[gid] = [0.9, 0.95, 0.001, 0.5, 2]


set_pad_mu(PAD_MU_NOMINAL)


def sample_dr_v073(rng):
    dr = DR3.sample_dr(rng)
    dr["pad_mu"] = float(rng.uniform(*PAD_MU_DR))
    return dr


class CerebellumV073(SK2.CerebellumV072):
    def reset(self, cube_xy, rng=None):
        if self.dr is not None:
            DR3.apply_physics(self.dr)
            set_pad_mu(self.dr.get("pad_mu", PAD_MU_NOMINAL))
        else:
            set_pad_mu(PAD_MU_NOMINAL)
        SK2.set_cube_mode()
        self.board_mode = False
        self.q_des = V.reset_v05(cube_xy, self.target,
                                 self.obstacles, rng=rng)
        self.vision = VisionTrackerV4(self.target, self.obstacles,
                                      dr=self.dr)
        return self

    def close(self):
        if self.dr is not None:
            DR3.restore_physics()
        set_pad_mu(PAD_MU_NOMINAL)
        SK2.set_cube_mode()
        self.board_mode = False

    def grasp_air(self, target=None, end_pose=None, air_cube=None,
                  timeout_steps=620):
        """同 v0.7 混合执行，但视觉 v4 治本后去掉 +4.5cm 补丁。"""
        end_pose = end_pose or G.carry_ready_end_pose(
            self._cube()[:2])
        t0, tw = self.step_count, time.time()
        if air_cube is not None:
            self.air_hold = G.AirHold(air_cube)
        self.vision.plane_fusion = False
        self.cube_est = None
        self.vision.cube_est = None
        if hasattr(self.vision, "_raw_buf"):
            self.vision._raw_buf = []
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
        budget = {"approach": 140, "advance": 120, "close": 61,
                  "move_end": 170}
        stage, t_stage = "approach", 0
        try:
            while self.step_count - t0 < timeout_steps:
                cube0 = self._cube()  # v4 估计，无 +4.5cm 补丁
                pitch0 = G.air_pitch_for_height(cube0[2])
                if stage == "approach":
                    self._act(stage, skill="grasp_air",
                              end_pose=end_pose)
                else:
                    if stage == "advance":
                        goal_s = E.grasp_tip(cube0, pitch0)
                        dq = E.ik_dq(goal_s, pitch0, gain_p=0.5,
                                     max_dq=0.04)
                        dq[5] = np.clip(E.GRIP_OPEN
                                        - E.DATA.qpos[5],
                                        -0.08, 0.08)
                    elif stage == "close":
                        goal_s = E.grasp_tip(cube0, pitch0)
                        dq = E.ik_dq(goal_s, pitch0, gain_p=0.3,
                                     max_dq=0.02)
                        dq[5] = -0.03 if E.DATA.qpos[5] \
                            > E.GRIP_CLOSE else 0.0
                    else:
                        goal_s = E.grasp_tip(
                            np.asarray(end_pose["pos"], float),
                            np.radians(end_pose["pitch_deg"]))
                        dq = E.ik_dq(
                            goal_s,
                            np.radians(end_pose["pitch_deg"]),
                            gain_p=0.45, max_dq=0.04)
                        dq[5] = -0.025 if E.DATA.qpos[5] \
                            > E.GRIP_CLOSE else 0.0
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    if self.step_count % 2 == 0:
                        self._vision_update()
                    self.current_skill = "grasp_air"
                    self.current_stage = stage
                    self._execute(dq, stage)
                t_stage += 1
                tip = E.tip_pos()
                cube = self._cube()
                pitch_air = G.air_pitch_for_height(cube[2])
                if stage == "approach":
                    Rd = E.desired_frame(cube, pitch_air)
                    goal = E.grasp_tip(cube, pitch_air) \
                        - Rd[:, 0] * 0.10
                    if (np.linalg.norm(goal - tip) < 0.025
                            and t_stage > 10) \
                            or t_stage > budget[stage]:
                        stage, t_stage = "advance", 0
                elif stage == "advance":
                    goal = E.grasp_tip(cube, pitch_air)
                    if np.linalg.norm(goal - tip) < 0.02 \
                            or t_stage > budget[stage]:
                        stage, t_stage = "close", 0
                elif stage == "close":
                    if t_stage > 60:
                        if self.air_hold is not None:
                            self.air_hold.release()
                        stage, t_stage = "move_end", 0
                elif stage == "move_end":
                    goal = E.grasp_tip(
                        np.asarray(end_pose["pos"], float),
                        np.radians(end_pose["pitch_deg"]))
                    if (np.linalg.norm(goal - tip) < 0.02
                            and t_stage > 12) \
                            or t_stage > budget[stage]:
                        break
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
        holding = E.DATA.qpos[5] > E.GRIP_CLOSE + 0.03
        ok = holding and tip_err < 0.07
        return self._result(
            "grasp_air", "success" if ok else "failed", t0, tw,
            reason=None if ok else "empty_grasp/end_miss",
            end_err_est_m=err, pitch_deg=G.pitch_of_gripper())


def run_episode_v073(models, cube_xy, target, obstacles, rng=None,
                     dr=None, record=None, use_safety=True,
                     max_attempts=3, finish_home=True):
    """大脑固定串联 v0.7.3（调度同 v0.7.1，运行时 v073）。"""
    rng = rng or np.random.default_rng()
    cb = CerebellumV073(models, target, obstacles, dr=dr,
                        use_safety=use_safety, record=record,
                        rng=rng)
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
