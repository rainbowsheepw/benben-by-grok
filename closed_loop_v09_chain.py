"""Benben v0.9 Chain Full Closed-Loop Controller (lift + hold + place).

Exclusive ownership: chain skill pipeline.
Upgrades EVERY open-loop segment across search_observe, grasp_ground,
carry_ground_ground, and home to genuine closed-loop control using ONLY
online proprioception (qpos, qvel, FK) and live wrist-camera vision
(cube_est, target_est, obs_est). ZERO oracle leaks during execution.
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import skills_v074 as SK4
import skills_v079 as SK9

# Multi-phase RL residual spaces (100% online observations, zero oracle)
CHAIN_GRASP_OBS_DIM = 14
CHAIN_GRASP_BOUNDS = np.array([0.010, 0.010, 0.006, 0.008], dtype=float)
# [d_radial_grasp(m), d_tangential_grasp(m), dz_grasp(m), d_close_rate(rad/step)]

CHAIN_PLACE_OBS_DIM = 16
CHAIN_PLACE_BOUNDS = np.array([0.018, 0.018, 0.008, 5.0, 0.008], dtype=float)
# [d_radial_place(m), d_tangential_place(m), dz_release(m), d_pitch_deg(deg), d_open_rate(rad/step)]

LINK_BODIES = ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
GRIP_WIDE = E.GRIP_OPEN  # 0.85 rad: optimal clearance without jaw-knuckle table/cube collision


def _link_ids():
    ids = []
    for name in LINK_BODIES:
        bid = E.MODEL.body(name).id
        if bid >= 0:
            ids.append(bid)
    return ids


_LINK_BODY_IDS = _link_ids()


class CerebellumV09Chain(SK9.CerebellumV079):
    """Full closed-loop chain controller + optional dual-phase RL residual."""

    chain_grasp_policy = None
    chain_place_policy = None
    residual_rng = None
    residual_deterministic = True

    def __init__(self, models=None, target=(0.28, 0.0), obstacles=(),
                 dr=None, use_safety=True, record=None, rng=None, fault=None):
        super().__init__(models, target, obstacles, dr=dr,
                         use_safety=use_safety, record=record,
                         rng=rng, fault=fault)
        self._obs_mem = []
        self._int_p = np.zeros(3)
        self._int_o = np.zeros(3)
        self._last_track_err = 0.0
        self._grasp_rl_records = []
        self._place_rl_records = []

    def reset(self, cube_xy, rng=None):
        super().reset(cube_xy, rng=rng)
        self._obs_mem = []
        self._int_p = np.zeros(3)
        self._int_o = np.zeros(3)
        self._last_track_err = 0.0
        self._grasp_rl_records = []
        self._place_rl_records = []
        return self

    # ------------------------------------------------- online perception memory
    def _vision_update(self):
        super()._vision_update()
        # Merge live visual obstacle detections into persistent online map
        for o in self.obs_est or []:
            oxy = np.asarray(o["xy"], float)
            oh = float(o.get("h", 0.12))
            orr = float(o.get("r", 0.028))
            matched = False
            for m in self._obs_mem:
                if np.linalg.norm(m["xy"] - oxy) < 0.055:
                    m["xy"] = 0.7 * m["xy"] + 0.3 * oxy
                    m["h"] = max(m["h"], 0.6 * m["h"] + 0.4 * oh)
                    m["r"] = max(m["r"], 0.6 * m["r"] + 0.4 * orr)
                    matched = True
                    break
            if not matched and len(self._obs_mem) < 6:
                self._obs_mem.append({"xy": oxy.copy(), "h": oh, "r": orr})

    def _obs_max_h(self):
        if not self._obs_mem:
            return 0.11  # safe nominal when no obstacle detected
        return float(max(m["h"] for m in self._obs_mem))

    def _min_obs_clearance(self, xy):
        if not self._obs_mem:
            return 0.30
        xy = np.asarray(xy, float)[:2]
        return float(min(np.linalg.norm(xy - m["xy"]) - m["r"]
                         for m in self._obs_mem))

    def _fk_obstacle_push(self, holding=False):
        """Multi-body FK obstacle repulsion using ONLY online _obs_mem."""
        if not self._obs_mem:
            return np.zeros(3)
        push = np.zeros(3)
        pts = [E.tip_pos()]
        if holding:
            pts.append(self._seat_cube_est())
        for bid in _LINK_BODY_IDS:
            pts.append(E.DATA.xpos[bid].copy())
        for p in pts:
            for o in self._obs_mem:
                d = p[:2] - o["xy"]
                dist = float(np.linalg.norm(d))
                margin = o["r"] + 0.068
                if p[2] < o["h"] + 0.075 and dist < margin and dist > 1e-6:
                    w = (margin - dist) / margin
                    push[:2] += (d / dist) * (margin - dist) * 1.1
                    push[2] += 0.045 * w
        pnorm = float(np.linalg.norm(push[:2]))
        if pnorm > 0.085:
            push[:2] *= 0.085 / pnorm
        push[2] = float(np.clip(push[2], 0.0, 0.08))
        return push

    # ------------------------------------------------- closed-loop PI-D servo
    def _reset_integrator(self):
        self._int_p[:] = 0.0
        self._int_o[:] = 0.0

    def _cl_ik_dq(self, goal_tip, target_pitch, gain_p=0.50, gain_o=0.55,
                  ki_p=0.035, ki_o=0.025, kd=0.025, max_dq=0.045,
                  use_integral=True):
        """Closed-loop PI-D damped least-squares IK with DR bias rejection."""
        jacp = np.zeros((3, E.MODEL.nv))
        jacr = np.zeros((3, E.MODEL.nv))
        mujoco.mj_jacSite(E.MODEL, E.DATA, jacp, jacr,
                          E.MODEL.site("gripperframe").id)
        J = np.vstack([jacp[:, :5], 0.72 * jacr[:, :5]])
        tip = E.tip_pos()
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        Rd = E.desired_frame(goal_tip, target_pitch)
        e_p = np.asarray(goal_tip, float) - tip
        e_o = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 2], Rd[:, 2]))

        err_norm = float(np.linalg.norm(e_p))
        self._last_track_err = err_norm

        if use_integral:
            if err_norm < 0.028:
                self._int_p = np.clip(0.85 * self._int_p + e_p, -0.015, 0.015)
                self._int_o = np.clip(0.85 * self._int_o + e_o, -0.04, 0.04)
            else:
                self._int_p *= 0.70
                self._int_o *= 0.70
            p_cmd = gain_p * e_p + ki_p * self._int_p
            o_cmd = gain_o * e_o + ki_o * self._int_o
        else:
            p_cmd = gain_p * e_p
            o_cmd = gain_o * e_o

        err = np.concatenate([p_cmd, 0.72 * o_cmd])
        dq5 = J.T @ np.linalg.solve(J @ J.T + 0.0016 * np.eye(6), err)
        dq5 = dq5 - kd * E.DATA.qvel[:5]
        dq = np.zeros(6)
        dq[:5] = np.clip(dq5, -max_dq, max_dq)
        return dq, err_norm

    def _cl_step(self, goal_tip, pitch, stage, skill,
                 gain_p=0.55, gain_o=0.68, max_dq=0.045,
                 grip="hold", grip_rate=0.030, avoid=True,
                 use_integral=True, vision_every=2):
        goal = np.asarray(goal_tip, float).copy()
        if avoid:
            goal = goal + self._fk_obstacle_push(holding=(grip == "hold"))
            goal[2] = min(goal[2], 0.335)
        dq, err = self._cl_ik_dq(goal, pitch, gain_p=gain_p, gain_o=gain_o,
                                 max_dq=max_dq, use_integral=use_integral)
        q5 = float(E.DATA.qpos[5])
        if grip == "hold":
            dq[5] = -grip_rate if q5 > E.GRIP_CLOSE else 0.0
        elif grip == "open":
            dq[5] = np.clip(E.GRIP_OPEN - q5, -0.08, 0.08)
        elif grip == "wide":
            dq[5] = np.clip(GRIP_WIDE - q5, -0.10, 0.10)
        elif grip == "close":
            dq[5] = -grip_rate if q5 > E.GRIP_CLOSE else 0.0
        elif grip == "release":
            dq[5] = grip_rate if q5 < E.GRIP_OPEN else 0.0
        if self.air_hold is not None:
            self.air_hold.apply()
        if vision_every > 0 and self.step_count % vision_every == 0:
            self._vision_update()
        self.current_skill, self.current_stage = skill, stage
        self._execute(dq, stage)
        return float(np.linalg.norm(np.asarray(goal_tip, float) - E.tip_pos()))

    def _cl_servo_to(self, goal_tip, pitch, stage, skill, max_steps=100,
                     tol=0.008, pitch_tol_deg=None, gain_p=0.55, gain_o=0.68,
                     max_dq=0.04, grip="hold", avoid=True, min_steps=6,
                     check_slip=False, use_integral=True):
        err = 9.9
        empty = 0
        pitch_deg = float(np.degrees(pitch))
        for t in range(max_steps):
            err = self._cl_step(goal_tip, pitch, stage, skill,
                                gain_p=gain_p, gain_o=gain_o, max_dq=max_dq,
                                grip=grip, avoid=avoid,
                                use_integral=use_integral)
            if check_slip:
                if E.DATA.qpos[5] < -0.10:
                    empty += 1
                    if empty >= 5:
                        return err, True
                else:
                    empty = 0
            p_ok = True if pitch_tol_deg is None else (
                abs(G.pitch_of_gripper() - pitch_deg) <= pitch_tol_deg)
            if err < tol and p_ok and t >= min_steps:
                break
        return err, False

    # ------------------------------------------------- online RL observation builders
    def _grasp_obs(self, cube_est):
        c = np.asarray(cube_est, float)
        tip = E.tip_pos()
        r = float(np.linalg.norm(c[:2]))
        th = float(np.arctan2(c[1], c[0]))
        vis = self.vision
        is_stereo = 1.0 if getattr(vis, "last_source", None) in (
            "stereo_only", "stereo_fused") else 0.0
        fw = float(getattr(vis, "fuse_w_mean", 0.5) or 0.5)
        return np.array([
            (r - 0.28) / 0.10,
            np.sin(th),
            np.cos(th),
            (c[2] - 0.018) / 0.02,
            (c[0] - tip[0]) / 0.05,
            (c[1] - tip[1]) / 0.05,
            (c[2] - tip[2]) / 0.15,
            is_stereo,
            fw,
            len(self._obs_mem) / 4.0,
            min(self._min_obs_clearance(c[:2]), 0.30) / 0.30,
            (self.attempts - 1) / 2.0,
            float(np.linalg.norm(self._int_p)) / 0.025,
            float(np.linalg.norm(self._int_o)) / 0.08,
        ], dtype=float)

    def _place_obs(self, dest_pos, dest_pitch_deg, q_jaw):
        d = np.asarray(dest_pos, float)
        seat = self._seat_cube_est()
        r = float(np.linalg.norm(d[:2]))
        th = float(np.arctan2(d[1], d[0]))
        t_est = self._target_est()
        p_err = (G.pitch_of_gripper() - dest_pitch_deg) / 15.0
        return np.array([
            (r - 0.28) / 0.10,
            np.sin(th),
            np.cos(th),
            (q_jaw - 0.41) / 0.12,          # proprioceptive cube-width proxy!
            (q_jaw - E.GRIP_CLOSE) / 0.60,  # slip margin
            (seat[0] - d[0]) / 0.05,
            (seat[1] - d[1]) / 0.05,
            (seat[2] - d[2]) / 0.10,
            (t_est[0] - d[0]) / 0.05,
            (t_est[1] - d[1]) / 0.05,
            p_err,
            float(self._int_p[0]) / 0.025,
            float(self._int_p[1]) / 0.025,
            float(self._int_p[2]) / 0.025,
            float(np.linalg.norm(self._int_o)) / 0.08,
            min(self._min_obs_clearance(d[:2]), 0.30) / 0.30,
        ], dtype=float)

    def _query_rl(self, policy, obs, bounds, records_list):
        if policy is None:
            return np.zeros(len(bounds), dtype=float)
        delta, u, logp, val = policy.act(
            obs, rng=self.residual_rng,
            deterministic=self.residual_deterministic)
        records_list.append({
            "obs": obs.copy(),
            "u": None if u is None else u.copy(),
            "logp": float(logp) if logp is not None else 0.0,
            "val": float(val) if val is not None else 0.0,
            "delta": delta.copy(),
        })
        return delta

    # ------------------------------------------------- Stage 1: search_observe
    def search_observe(self, timeout_steps=90, air=False):
        t0, tw = self.step_count, time.time()
        self._reset_integrator()
        if air:
            self.vision.plane_fusion = False
            self.cube_est = None
            self.vision.cube_est = None
        err = 9.9
        cube_samples = []
        for t in range(1, timeout_steps + 1):
            err = self._cl_step(V.SEARCH_GOAL, E.GRASP_PITCH, "search",
                                "search_observe", gain_p=0.55, gain_o=0.55,
                                max_dq=0.055, grip="open", avoid=True,
                                use_integral=False, vision_every=2)
            if err < 0.035 and self.cube_est is not None:
                cube_samples.append(np.asarray(self.cube_est, float))
            if err < 0.025 and t > 34 and len(cube_samples) >= 6:
                break
        self._vision_update()
        if len(cube_samples) >= 4:
            self.cube_est = np.median(np.array(cube_samples), axis=0)
        self.search_err = err
        visible = self.cube_est is not None
        status = "success" if err < 0.05 and visible else (
            "failed" if not visible else "timeout")
        return self._result(
            "search_observe", status, t0, tw, search_err_m=err,
            cube_visible=bool(visible),
            cube_est=None if self.cube_est is None
            else [float(v) for v in self.cube_est],
            target_est=None if self.target_est is None
            else [float(v) for v in self.target_est])

    # ------------------------------------------------- Stage 2: grasp_ground
    def grasp_ground(self, target=None, end_pose=None, timeout_steps=620):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        self._reset_integrator()

        # 1) Closed-loop obstacle-aware hover directly above ground plane (z=0.018)
        hover_err = 9.9
        for t in range(120):
            cube = self._cube()
            cube_g = np.array([cube[0], cube[1], 0.018], dtype=float)
            goal = E.grasp_tip(cube_g, E.GRASP_PITCH) + np.array([0.0, 0.0, 0.11])
            hover_err = self._cl_step(goal, E.GRASP_PITCH, "hover",
                                      "grasp_ground", gain_p=0.55, gain_o=0.60,
                                      max_dq=0.05, grip="wide", avoid=True,
                                      use_integral=True, vision_every=2)
            if hover_err < 0.020 and t >= 14:
                break
        self.hover_err = hover_err

        # 2) Closed-loop visual-servo centering + multi-frame dwell at z~0.11m
        cube_ref = np.array([self._cube()[0], self._cube()[1], 0.018], dtype=float)
        samples = []
        for t in range(18):
            hover_goal = E.grasp_tip(cube_ref, E.GRASP_PITCH) + np.array([0.0, 0.0, 0.095])
            err_h = self._cl_step(hover_goal, E.GRASP_PITCH, "hover",
                                  "grasp_ground", gain_p=0.50, gain_o=0.55,
                                  max_dq=0.030, grip="wide", avoid=False,
                                  use_integral=True, vision_every=1)
            if self.cube_est is not None:
                c_now = np.asarray(self.cube_est, float)
                if np.linalg.norm(c_now[:2] - cube_ref[:2]) < 0.07:
                    cube_ref[:2] = 0.70 * cube_ref[:2] + 0.30 * c_now[:2]
                    if t >= 6 and err_h < 0.025:
                        samples.append(c_now)
        if len(samples) >= 3:
            cube_dwell = np.median(np.array(samples), axis=0)
            cube_dwell[2] = 0.018
        else:
            cube_dwell = cube_ref.copy()

        # Query RL grasp residual (100% online obs)
        g_obs = self._grasp_obs(cube_dwell)
        d_grasp = self._query_rl(self.chain_grasp_policy, g_obs,
                                 CHAIN_GRASP_BOUNDS, self._grasp_rl_records)
        dr_g, dt_g, dz_g, d_crate = d_grasp
        _rg = cube_dwell[:2] / max(float(np.linalg.norm(cube_dwell[:2])), 1e-6)
        _tg = np.array([-_rg[1], _rg[0]], dtype=float)
        dx_g, dy_g = float(dr_g * _rg[0] + dt_g * _tg[0]), float(dr_g * _rg[1] + dt_g * _tg[1])
        close_rate = float(np.clip(0.024 + d_crate, 0.015, 0.034))

        # 3) Closed-loop visual-tracked descent (direct smooth IK, no linger)
        grasp_pt = np.array([
            cube_dwell[0] + dx_g,
            cube_dwell[1] + dy_g,
            float(np.clip(0.018 + dz_g, 0.012, 0.024)),
        ], dtype=float)
        self.grasp_point = grasp_pt.copy()
        goal_final = E.grasp_tip(grasp_pt, E.GRASP_PITCH)
        # First ensure tight XY alignment above cube before descending
        pre_goal = goal_final + np.array([0.0, 0.0, 0.075])
        self._cl_servo_to(pre_goal, E.GRASP_PITCH, "hover", "grasp_ground",
                          max_steps=35, tol=0.009, gain_p=0.50, gain_o=0.55,
                          max_dq=0.035, grip="wide", avoid=False, min_steps=4,
                          use_integral=True)
        for t in range(120):
            cur_z = float(E.tip_pos()[2])
            if cur_z > 0.085 and self.cube_est is not None:
                c_live = np.asarray(self.cube_est, float)
                if np.linalg.norm(c_live[:2] - cube_dwell[:2]) < 0.035:
                    grasp_pt[0] = 0.85 * grasp_pt[0] + 0.15 * (c_live[0] + dx_g)
                    grasp_pt[1] = 0.85 * grasp_pt[1] + 0.15 * (c_live[1] + dy_g)
                    goal_final = E.grasp_tip(grasp_pt, E.GRASP_PITCH)
            err = self._cl_step(goal_final, E.GRASP_PITCH, "descend",
                                "grasp_ground", gain_p=0.50, gain_o=0.52,
                                max_dq=0.040, grip="wide", avoid=False,
                                use_integral=True, vision_every=2)
            if err < 0.008 and t >= 12:
                break
        self.grasp_point = grasp_pt.copy()

        # 4) Contact/torque closed-loop jaw close (full clamping torque!)
        stall_steps = 0
        firm_steps = 0
        contact_detected = False
        empty_close = False
        for t in range(85):
            self._cl_step(goal_final, E.GRASP_PITCH, "close",
                          "grasp_ground", gain_p=0.35, gain_o=0.55,
                          max_dq=0.016, grip="close", grip_rate=close_rate,
                          avoid=False, use_integral=True, vision_every=4)
            q5 = float(E.DATA.qpos[5])
            qv5 = float(E.DATA.qvel[5])
            if t >= 22 and q5 < -0.10:
                empty_close = True
                break
            if not contact_detected:
                if t >= 14 and abs(qv5) < 0.02 and self.q_des[5] < q5 - 0.04                         and q5 > -0.05:
                    stall_steps += 1
                    if stall_steps >= 4:
                        contact_detected = True
                else:
                    stall_steps = 0
            else:
                # Build full clamping torque (q_des <= q5 - 0.16) + settle
                if self.q_des[5] <= max(E.GRIP_CLOSE + 0.01, q5 - 0.16):
                    firm_steps += 1
                    if firm_steps >= 10:
                        break

        if empty_close or E.DATA.qpos[5] < -0.10:
            r = self._result("grasp_ground", "failed", t0, tw,
                             reason="empty_grasp",
                             hover_err_m=self.hover_err,
                             cube_z_est=float(self._cube()[2]))
            r["holding"] = self._holding()
            r["cube_z_est"] = None if self.cube_est is None else float(self.cube_est[2])
            self.skill_calls[-1] = r
            return r

        # 5) Slip-monitored closed-loop vertical lift
        lift_goal = goal_final + np.array([0.0, 0.0, 0.15])
        _, slipped = self._cl_servo_to(
            lift_goal, E.GRASP_PITCH, "lift", "grasp_ground",
            max_steps=95, tol=0.015, gain_p=0.45, gain_o=0.65,
            max_dq=0.028, grip="hold", avoid=False, min_steps=12,
            check_slip=True, use_integral=True)
        if slipped or E.DATA.qpos[5] < -0.10:
            r = self._result("grasp_ground", "failed", t0, tw,
                             reason="empty_grasp",
                             hover_err_m=self.hover_err,
                             cube_z_est=float(self._cube()[2]))
            r["holding"] = self._holding()
            r["cube_z_est"] = None if self.cube_est is None else float(self.cube_est[2])
            self.skill_calls[-1] = r
            return r

        # 6) Closed-loop move to carry-ready end_pose
        ep_pos = np.asarray(end_pose["pos"], float)
        ep_pitch = np.radians(float(end_pose["pitch_deg"]))
        ep_goal = E.grasp_tip(ep_pos, ep_pitch)
        tip_err, slipped = self._cl_servo_to(
            ep_goal, ep_pitch, "move_end", "grasp_ground",
            max_steps=75, tol=0.015, pitch_tol_deg=6.0,
            gain_p=0.50, gain_o=0.68, max_dq=0.035,
            grip="hold", avoid=True, min_steps=8,
            check_slip=True, use_integral=True)
        self._vision_update()
        seat = self._seat_cube_est()
        err = float(np.linalg.norm(seat - ep_pos))
        holding = (E.DATA.qpos[5] > -0.10) and not slipped
        ok = holding and tip_err < 0.07
        r = self._result("grasp_ground", "success" if ok else "failed",
                         t0, tw, reason=None if ok else "end_miss",
                         end_err_est_m=err, tip_err_m=tip_err,
                         pitch_deg=G.pitch_of_gripper(),
                         hover_err_m=self.hover_err)
        r["holding"] = holding
        r["cube_z_est"] = float(seat[2])
        self.skill_calls[-1] = r
        return r

    # ------------------------------------------------- Stage 3: carry_ground_ground
    def carry_ground_ground(self, dest_pos, dest_pitch_deg, timeout_steps=620):
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        dest_pos = np.asarray(dest_pos, float).copy()
        dest_pos[2] = 0.018
        dest_pitch_deg = float(np.clip(dest_pitch_deg, 25.0, 80.0))
        pitch_dest = np.radians(dest_pitch_deg)
        skill = "carry_ground_ground"

        def finish(status, reason, **kw):
            return self._result(
                skill, status, t0, tw, reason=reason,
                dest_pos=[float(v) for v in dest_pos],
                dest_pitch_deg=dest_pitch_deg,
                pitch_deg=kw.pop("pitch_deg", G.pitch_of_gripper()),
                pitch_err_deg=kw.pop("pitch_err_deg", float(abs(
                    G.pitch_of_gripper() - dest_pitch_deg))),
                holding=bool(self._holding()),
                collision_steps=int(self.collision_steps - col0),
                **kw)

        self._vision_update()
        seat = self._seat_cube_est()
        if E.DATA.qpos[5] < -0.10 or seat[2] < 0.05:
            return finish("failed", "not_holding", slipped=False,
                          end_err_est_m=float(np.linalg.norm(seat - dest_pos)))

        self._reset_integrator()
        pitch_start = np.radians(G.pitch_of_gripper())

        # 1) Workspace-safe vertical lift to transit height (ONLY _obs_mem)
        obs_h = self._obs_max_h()
        transit_z = float(np.clip(max(seat[2], obs_h + 0.105, 0.215), 0.215, 0.295))
        lift_goal = E.tip_pos().copy()
        lift_goal[2] = float(np.clip(lift_goal[2] + max(0.0, transit_z - seat[2]),
                                     0.20, 0.305))
        _, slipped = self._cl_servo_to(
            lift_goal, pitch_start, "carry", skill,
            max_steps=80, tol=0.015, gain_p=0.55, gain_o=0.68,
            max_dq=0.040, grip="hold", avoid=True, min_steps=6,
            check_slip=True, use_integral=False)
        if slipped:
            return finish("failed", "slip", slipped=True,
                          end_err_est_m=float(np.linalg.norm(
                              self._seat_cube_est() - dest_pos)))

        # 2) Progress-gated closed-loop cylindrical arc transport (within workspace!)
        tip0 = E.tip_pos().copy()
        dest_tip = E.grasp_tip(dest_pos, pitch_dest)
        seat_off = dest_tip - dest_pos
        dest_transit = dest_pos + seat_off
        dest_transit[2] = float(np.clip(
            max(dest_transit[2], dest_tip[2] + (transit_z - dest_pos[2])),
            0.20, 0.305))
        dist = float(np.linalg.norm(dest_transit - tip0))
        nominal_steps = max(50, int(dist / 0.0038))
        du_nom = 1.0 / nominal_steps

        ra = float(np.linalg.norm(tip0[:2]))
        rb = float(np.linalg.norm(dest_transit[:2]))
        tha = float(np.arctan2(tip0[1], tip0[0]))
        thb = float(np.arctan2(dest_transit[1], dest_transit[0]))
        dth = float((thb - tha + np.pi) % (2 * np.pi) - np.pi)

        u = 0.0
        empty = 0
        max_arc_steps = min(220, max(timeout_steps - 240, 90))
        for t in range(max_arc_steps):
            s = u * u * (3.0 - 2.0 * u)
            r = (1.0 - s) * ra + s * rb
            th = tha + s * dth
            gz = min((1.0 - s) * tip0[2] + s * dest_transit[2]
                     + 0.022 * np.sin(np.pi * s), 0.320)
            goal = np.array([r * np.cos(th), r * np.sin(th), gz], dtype=float)
            pitch = (1.0 - s) * pitch_start + s * pitch_dest
            err = self._cl_step(goal, pitch, "carry", skill,
                                gain_p=0.58, gain_o=0.75, max_dq=0.042,
                                grip="hold", avoid=True, use_integral=False,
                                vision_every=3)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5 and t > 10:
                    return finish("failed", "slip", slipped=True,
                                  end_err_est_m=float(np.linalg.norm(
                                      self._seat_cube_est() - dest_pos)))
            else:
                empty = 0
            if err < 0.036:
                u = min(1.0, u + du_nom)
            elif err < 0.065:
                u = min(1.0, u + 0.50 * du_nom)
            else:
                u = min(1.0, u + 0.18 * du_nom)
            if u >= 1.0 and err < 0.018:
                break

        # 3) Closed-loop pre-place hover alignment with PI-D integral lock
        self._reset_integrator()
        hover_pos = np.array([dest_pos[0], dest_pos[1], 0.082], dtype=float)
        hover_tip = E.grasp_tip(hover_pos, pitch_dest)
        # Disable obstacle repulsion once directly over target zone (clear by layout)
        _, slipped = self._cl_servo_to(
            hover_tip, pitch_dest, "place", skill,
            max_steps=95, tol=0.006, pitch_tol_deg=3.0,
            gain_p=0.55, gain_o=0.78, max_dq=0.032,
            grip="hold", avoid=False, min_steps=10,
            check_slip=True, use_integral=True)
        if slipped:
            return finish("failed", "slip", slipped=True,
                          end_err_est_m=float(np.linalg.norm(
                              self._seat_cube_est() - dest_pos)))

        # 4) Proprioceptive cube-width estimation + RL place residual
        q_jaw = float(E.DATA.qpos[5])
        # Firm table seating: cube rests on table so floor friction anchors it during release
        z_nom = float(np.clip(0.0175 + 0.022 * (q_jaw - 0.41), 0.0145, 0.0215))
        p_obs = self._place_obs(dest_pos, dest_pitch_deg, q_jaw)
        d_place = self._query_rl(self.chain_place_policy, p_obs,
                                 CHAIN_PLACE_BOUNDS, self._place_rl_records)
        dr_p, dt_p, dz_p, d_pitch_deg, d_orate = d_place
        _rp = dest_pos[:2] / max(float(np.linalg.norm(dest_pos[:2])), 1e-6)
        _tp = np.array([-_rp[1], _rp[0]], dtype=float)
        dx_p, dy_p = float(dr_p * _rp[0] + dt_p * _tp[0]), float(dr_p * _rp[1] + dt_p * _tp[1])

        place_pitch_deg = float(np.clip(dest_pitch_deg + d_pitch_deg, 58.0, 78.0))
        place_pitch = np.radians(place_pitch_deg)
        z_target = float(np.clip(z_nom + dz_p, 0.0155, 0.0255))
        xy_target = np.array([dest_pos[0] + dx_p, dest_pos[1] + dy_p], dtype=float)

        # 5) Progress-gated closed-loop vertical descent with table-contact detection
        z_cur_cube = float(self._seat_cube_est()[2])
        u_d = 0.0
        empty = 0
        contact_stall = 0
        prev_tip_z = float(E.tip_pos()[2])
        for t in range(125):
            z_cmd = (1.0 - u_d) * z_cur_cube + u_d * z_target
            cube_cmd = np.array([xy_target[0], xy_target[1], z_cmd], dtype=float)
            goal_d = E.grasp_tip(cube_cmd, place_pitch)
            err = self._cl_step(goal_d, place_pitch, "place", skill,
                                gain_p=0.58, gain_o=0.82, max_dq=0.024,
                                grip="hold", avoid=False, use_integral=True,
                                vision_every=4)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5:
                    slipped = True
                    break
            else:
                empty = 0
            tip_z_now = float(E.tip_pos()[2])
            seat_z_now = float(self._seat_cube_est()[2])
            if seat_z_now < 0.030 and (goal_d[2] < tip_z_now - 0.004)                     and abs(tip_z_now - prev_tip_z) < 0.0005:
                contact_stall += 1
                if contact_stall >= 5:
                    break
            else:
                contact_stall = 0
            prev_tip_z = tip_z_now

            if err < 0.012 and u_d < 1.0:
                u_d = min(1.0, u_d + 0.04)
            elif u_d < 1.0 and t > 30:
                u_d = min(1.0, u_d + 0.02)
            if u_d >= 1.0 and err < 0.005                     and abs(G.pitch_of_gripper() - place_pitch_deg) < 3.5:
                break

        # Brief velocity settle before releasing
        if not slipped:
            settle_tip = E.tip_pos().copy()
            for _ in range(8):
                self._cl_step(settle_tip, place_pitch, "place", skill,
                              gain_p=0.45, gain_o=0.70, max_dq=0.012,
                              grip="hold", avoid=False, use_integral=True,
                              vision_every=0)

        seat = self._seat_cube_est()
        pre_err = float(np.linalg.norm(seat[:2] - dest_pos[:2]))
        pre_pitch = G.pitch_of_gripper()
        pre_pitch_err = float(abs(pre_pitch - dest_pitch_deg))

        # 6) Two-stage compliant closed-loop release + back_then_up retract
        if not slipped:
            tip_hold = E.tip_pos().copy()
            q_start_open = float(E.DATA.qpos[5])
            rate_gentle = float(np.clip(0.012 + d_orate, 0.007, 0.022))
            # Stage 6a: joint-locked ultra-gentle jaw opening (ZERO arm drift!)
            self._reset_integrator()
            q_hold5 = E.DATA.qpos[:5].copy()
            for t in range(65):
                dq = np.zeros(6)
                dq[:5] = np.clip((q_hold5 - E.DATA.qpos[:5]) * 0.45, -0.012, 0.012)
                dq[5] = rate_gentle if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
                self.current_skill, self.current_stage = skill, "open"
                self._execute(dq, "open")
                if E.DATA.qpos[5] >= q_start_open + 0.28:
                    break
            # Stage 6b: joint-locked full open once jaws physically cleared cube
            for t in range(30):
                dq = np.zeros(6)
                dq[:5] = np.clip((q_hold5 - E.DATA.qpos[:5]) * 0.45, -0.012, 0.012)
                dq[5] = 0.035 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
                self.current_skill, self.current_stage = skill, "open"
                self._execute(dq, "open")
                if E.DATA.qpos[5] >= E.GRIP_OPEN - 0.04:
                    break
            # Stage 6c: back_then_up closed-loop retract (prevents jaw sweep!)
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            ret_back = tip_hold - R[:, 0] * 0.095
            self._cl_servo_to(ret_back, place_pitch, "retreat", skill,
                              max_steps=65, tol=0.015, gain_p=0.48,
                              gain_o=0.35, max_dq=0.025, grip="open",
                              avoid=True, min_steps=6, use_integral=False)
            ret_up = E.tip_pos() + np.array([0.0, 0.0, 0.12])
            self._cl_servo_to(ret_up, place_pitch, "retreat", skill,
                              max_steps=65, tol=0.018, gain_p=0.50,
                              gain_o=0.35, max_dq=0.032, grip="open",
                              avoid=True, min_steps=6, use_integral=False)

        # 7) Live visual verification of placed cube (fresh frames after retreat)
        self.cube_est = None
        self.vision.cube_est = None
        fresh_samples = []
        for _ in range(4):
            self._vision_update()
            if self.cube_est is not None:
                fresh_samples.append(np.asarray(self.cube_est, float))
        if fresh_samples:
            cube = np.median(np.array(fresh_samples), axis=0)
            err = float(np.linalg.norm(cube[:2] - dest_pos[:2]))
            ok = (not slipped and err < 0.06 and cube[2] < 0.05
                  and pre_pitch_err <= 15.0)
        else:
            # If cube is outside camera FOV after high retreat, trust tight pre-release lock
            err = pre_err
            ok = (not slipped and pre_err < 0.05 and pre_pitch_err <= 15.0)
        r = finish("success" if ok else "failed",
                   None if ok else ("slip" if slipped else "end_miss"),
                   slipped=bool(slipped), end_err_est_m=err,
                   pre_release_err_m=pre_err,
                   pitch_deg=float(pre_pitch),
                   pitch_err_deg=pre_pitch_err)
        self.skill_calls[-1] = r
        return r

    # ------------------------------------------------- Closed-loop Retry (re-localize!)
    def retry(self, reason="", mode="ground", end_pose=None, air_cube=None):
        self.attempts += 1
        if mode == "air":
            r = self.grasp_air(end_pose=end_pose, air_cube=air_cube)
        else:
            # Lift back to observation pose to re-localize nudged/dropped cube!
            self.search_observe(timeout_steps=55)
            ep = G.carry_ready_end_pose(self._cube()[:2])
            r = self.grasp_ground(end_pose=ep)
        r = dict(r, skill="retry", retry_reason=reason, mode=mode)
        self.skill_calls[-1] = r
        return r

    # ------------------------------------------------- Stage 4: home
    def home(self, timeout_steps=260):
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        self._reset_integrator()
        safe_z = float(np.clip(self._obs_max_h() + 0.13, 0.26, 0.33))
        lift_goal = E.tip_pos().copy()
        lift_goal[2] = max(lift_goal[2], safe_z)
        self._cl_servo_to(lift_goal, E.GRASP_PITCH, "home_lift", "home",
                          max_steps=75, tol=0.018, gain_p=0.55, gain_o=0.50,
                          max_dq=0.045, grip="open", avoid=True, min_steps=5,
                          use_integral=False)
        q_start = E.DATA.qpos[:6].copy()
        q_mid = np.array([0.0, -0.5, 0.9, 0.6, 1.57, E.GRIP_OPEN])
        home_q = SK4.HOME_Q074
        steps = 110
        for t in range(1, steps + 1):
            u = t / steps
            u = u * u * (3.0 - 2.0 * u)
            if u < 0.5:
                q_goal = (1.0 - 2.0 * u) * q_start + (2.0 * u) * q_mid
            else:
                q_goal = (2.0 - 2.0 * u) * q_mid + (2.0 * u - 1.0) * home_q
            dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.55, -0.055, 0.055)
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
            push = self._fk_obstacle_push(holding=False)
            if np.linalg.norm(push) > 1e-4:
                dq_safe, _ = self._cl_ik_dq(E.tip_pos() + push, E.GRASP_PITCH,
                                            gain_p=0.6, gain_o=0.2,
                                            max_dq=0.04, use_integral=False)
                dq[:5] = np.clip(dq[:5] + dq_safe[:5], -0.06, 0.06)
            self.current_skill, self.current_stage = "home", "home_return"
            self._execute(dq, "home_return")
        for _ in range(45):
            err = home_q - E.DATA.qpos[:6]
            if np.max(np.abs(err)) < 0.025:
                break
            dq = np.clip(err * 0.5, -0.05, 0.05)
            self.current_skill, self.current_stage = "home", "home_settle"
            self._execute(dq, "home_settle")
        joint_err = float(np.max(np.abs(home_q - E.DATA.qpos[:6])))
        ok = joint_err < 0.08
        return self._result("home", "success" if ok else "failed",
                            t0, tw, joint_err_rad=joint_err,
                            collision_steps=int(self.collision_steps - col0))
