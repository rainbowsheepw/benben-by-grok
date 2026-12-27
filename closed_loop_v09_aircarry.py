"""Benben v0.9 air-origin carry: carry_air_ground / carry_air_air.

Full closed-loop control + bounded residual PPO corrections.
Observations used by the controller and the residual policy are ONLY
wrist-camera vision estimates (cube_est / obs_est) and proprioception
(qpos, qvel, FK tip/seat model). No simulator ground truth is read.

Pickup: closed_loop_v09_air.CerebellumV09Air.grasp_air (read-only import),
optionally followed by a closed-loop ground re-grasp recovery
(closed_loop_v09_chain.CerebellumV09Chain.grasp_ground, read-only import)
when the air pickup dropped the cube onto the table.
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import closed_loop_v09_air as A9
import closed_loop_v09_chain as C9

HERE = os.path.dirname(os.path.abspath(__file__))

CARRY_OBS_DIM = 18
# residual = [d_radial(m), d_tangential(m), d_z(m), d_pitch(deg), d_release_z(m)]
CARRY_BOUNDS = np.array([0.012, 0.012, 0.008, 4.0, 0.004], dtype=float)

LINK_BODIES = ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")


def _link_ids():
    ids = []
    for name in LINK_BODIES:
        try:
            ids.append(E.MODEL.body(name).id)
        except Exception:
            pass
    return ids


_LINK_BODY_IDS = _link_ids()


def smoothstep(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)  # quintic: zero vel+acc at ends


class CerebellumV09AirCarry(A9.CerebellumV09Air, C9.CerebellumV09Chain):
    """Air pickup (v0.9 air) + closed-loop air-origin carry."""

    carry_policy = None
    carry_rng = None
    carry_deterministic = True
    carry_residual_scale = 1.0
    use_ground_recovery = True
    use_air_policy = True
    dq_slew = 0.006
    dq_lp = 0.55

    def __init__(self, models=None, target=(0.28, 0.0), obstacles=(),
                 dr=None, use_safety=True, record=None, rng=None, fault=None):
        super().__init__(models, target, obstacles, dr=dr,
                         use_safety=use_safety, record=record,
                         rng=rng, fault=fault)
        self._obs_mem = []
        self._int_p = np.zeros(3)
        self._int_o = np.zeros(3)
        self._carry_records = []
        self._seat_bias = np.zeros(3)
        self.pickup_info = {}

    def reset(self, cube_xy, rng=None):
        super().reset(cube_xy, rng=rng)
        self._obs_mem = []
        self._int_p = np.zeros(3)
        self._int_o = np.zeros(3)
        self._carry_records = []
        self._seat_bias = np.zeros(3)
        self.pickup_info = {}
        return self

    # ------------------------------------------------------------ pickup
    def load_air_policy(self, path=None):
        path = path or os.path.join(HERE, "policy_v09_air.npz")
        if os.path.exists(path):
            self.residual_air_policy = A9.ClosedLoopResidualPolicy.from_file(path)
            self.residual_deterministic = True
        return self

    def _held_prop(self):
        return bool(-0.10 < E.DATA.qpos[5] < 0.75)

    def pickup_air(self, air_cube, end_pose=None):
        """v0.9 closed-loop air grasp, with ground-drop recovery."""
        end_pose = end_pose or G.carry_ready_end_pose(np.asarray(air_cube["pos"])[:2])
        g = self.grasp_air(end_pose=end_pose, air_cube=air_cube)
        info = {"air_status": g.get("status"), "recovered": False}
        if not self._held_prop() and self.use_ground_recovery:
            # AirHold no longer applied once grasp_air returns; a dropped cube
            # rests on the table. Re-localize with vision and re-grasp.
            self.air_hold = None
            self.cube_est = None
            self.vision.cube_est = None
            self.search_observe(timeout_steps=55)
            # The hand has released, so an unheld cube is on the table even
            # when the monocular z estimate is biased high.
            c = self._cube()
            for attempt in range(2):
                gg = self.grasp_ground(
                    end_pose=G.carry_ready_end_pose(np.asarray(c[:2], float)))
                info["ground_status"] = gg.get("status")
                if self._held_prop():
                    break
                self.search_observe(timeout_steps=45)
                c = self._cube()
            info["recovered"] = bool(self._held_prop())
        info["held_prop"] = self._held_prop()
        self.pickup_info = info
        return info

    # ------------------------------------------------------------ perception
    def _vision_update(self):
        C9.CerebellumV09Chain._vision_update(self)

    def _obs_max_h(self):
        if not self._obs_mem:
            return 0.11
        return float(max(m["h"] for m in self._obs_mem))

    def _min_obs_clearance(self, xy):
        if not self._obs_mem:
            return 0.30
        xy = np.asarray(xy, float)[:2]
        return float(min(np.linalg.norm(xy - m["xy"]) - m["r"] for m in self._obs_mem))

    def _obstacle_push(self, holding=True):
        if not self._obs_mem:
            return np.zeros(3)
        push = np.zeros(3)
        pts = [E.tip_pos()]
        if holding:
            pts.append(self._seat_cube_est())
            pts.append(self._seat_cube_est() + np.array([0.0, 0.0, -0.02]))
        for bid in _LINK_BODY_IDS:
            pts.append(E.DATA.xpos[bid].copy())
        for p in pts:
            for o in self._obs_mem:
                d = p[:2] - o["xy"]
                dist = float(np.linalg.norm(d))
                margin = o["r"] + 0.075
                if p[2] < o["h"] + 0.085 and dist < margin and dist > 1e-6:
                    w = (margin - dist) / margin
                    push[:2] += (d / dist) * (margin - dist) * 1.2
                    push[2] += 0.05 * w
        pn = float(np.linalg.norm(push[:2]))
        if pn > 0.09:
            push[:2] *= 0.09 / pn
        push[2] = float(np.clip(push[2], 0.0, 0.08))
        return push

    # ------------------------------------------------------------ servo
    def _reset_integrator(self):
        self._int_p[:] = 0.0
        self._int_o[:] = 0.0

    def _ik(self, goal_tip, pitch, gain_p=0.55, gain_o=0.75, ki_p=0.04,
            ki_o=0.05, kd=0.02, max_dq=0.04, use_integral=True, w_o=0.6):
        """PI-D damped least squares, 5-DOF with joint-limit projection."""
        jacp = np.zeros((3, E.MODEL.nv))
        jacr = np.zeros((3, E.MODEL.nv))
        mujoco.mj_jacSite(E.MODEL, E.DATA, jacp, jacr,
                          E.MODEL.site("gripperframe").id)
        tip = E.tip_pos()
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        Rd = E.desired_frame(np.asarray(goal_tip, float), pitch)
        e_p = np.asarray(goal_tip, float) - tip
        e_o = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 2], Rd[:, 2]))
        en = float(np.linalg.norm(e_p))
        if use_integral:
            if en < 0.03:
                self._int_p = np.clip(0.88 * self._int_p + e_p, -0.02, 0.02)
                self._int_o = np.clip(0.88 * self._int_o + e_o, -0.06, 0.06)
            else:
                self._int_p *= 0.7
                self._int_o *= 0.7
            p_cmd = gain_p * e_p + ki_p * self._int_p
            o_cmd = gain_o * e_o + ki_o * self._int_o
        else:
            p_cmd = gain_p * e_p
            o_cmd = gain_o * e_o
        J = np.vstack([jacp[:, :5], w_o * jacr[:, :5]])
        err = np.concatenate([p_cmd, w_o * o_cmd])
        q = E.DATA.qpos[:5]
        mask = np.ones(5)
        dq5 = np.zeros(5)
        for _ in range(3):
            Jm = J * mask[None, :]
            dq5 = Jm.T @ np.linalg.solve(Jm @ Jm.T + 0.0012 * np.eye(6), err)
            blocked = (((q >= E.Q_MAX[:5] - 0.012) & (dq5 > 0))
                       | ((q <= E.Q_MIN[:5] + 0.012) & (dq5 < 0)))
            if not np.any(blocked & (mask > 0)):
                break
            mask[blocked] = 0.0
        dq5 = dq5 - kd * E.DATA.qvel[:5]
        dq = np.zeros(6)
        dq[:5] = np.clip(dq5, -max_dq, max_dq)
        return dq, en

    def _clamp_cmd(self, grip_rate):
        q5 = float(E.DATA.qpos[5])
        return -grip_rate if q5 > E.GRIP_CLOSE else 0.0

    def _step(self, goal_tip, pitch, stage, skill, grip="hold", grip_rate=0.04,
              avoid=True, max_dq=0.04, gain_p=0.55, gain_o=0.78,
              use_integral=True, vision_every=3, w_o=0.6):
        goal = np.asarray(goal_tip, float).copy()
        if avoid:
            goal = goal + self._obstacle_push(holding=(grip == "hold"))
            goal[2] = min(goal[2], 0.34)
        dq, en = self._ik(goal, pitch, gain_p=gain_p, gain_o=gain_o,
                          max_dq=max_dq, use_integral=use_integral, w_o=w_o)
        q5 = float(E.DATA.qpos[5])
        if grip == "hold":
            dq[5] = self._clamp_cmd(grip_rate)
        elif grip == "open":
            dq[5] = np.clip(E.GRIP_OPEN - q5, -0.08, 0.08)
        if grip == "hold":
            dq[:5] = self._smooth_dq(dq[:5])
        if self.air_hold is not None:
            self.air_hold.apply()
        if vision_every > 0 and self.step_count % vision_every == 0:
            self._vision_update()
        self.current_skill, self.current_stage = skill, stage
        self._execute(dq, stage)
        return float(np.linalg.norm(np.asarray(goal_tip, float) - E.tip_pos()))

    def _smooth_dq(self, dq5):
        """Slew-rate limit + low-pass on held-object joint increments.
        Suppresses the delay/low-gain limit cycle seen under DR (tip shaking
        ~2 cm) that shakes marginal grasps out of the jaws."""
        dq5 = np.asarray(dq5, float)
        prev = getattr(self, "_prev_dq", None)
        if prev is None:
            prev = np.zeros(5)
        slew = self.dq_slew
        out = prev + np.clip(dq5 - prev, -slew, slew)
        out = self.dq_lp * out + (1.0 - self.dq_lp) * prev
        self._prev_dq = out.copy()
        return out

    def _servo(self, goal_tip, pitch, stage, skill, max_steps=100, tol=0.006,
               pitch_tol_deg=None, ramp=10, **kw):
        """Closed-loop servo with slip monitoring and start-up speed ramp."""
        base_max = kw.pop("max_dq", 0.04)
        empty = 0
        err = 9.9
        pdeg = float(np.degrees(pitch))
        for t in range(max_steps):
            mdq = base_max * min(1.0, 0.35 + 0.65 * t / max(ramp, 1))
            err = self._step(goal_tip, pitch, stage, skill, max_dq=mdq, **kw)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5:
                    return err, True
            else:
                empty = 0
            p_ok = pitch_tol_deg is None or abs(G.pitch_of_gripper() - pdeg) <= pitch_tol_deg
            if err < tol and p_ok and t >= 6:
                break
        return err, False

    def _hold_still(self, steps, skill, stage="settle", grip_rate=0.045):
        q = E.DATA.qpos[:5].copy()
        for _ in range(steps):
            dq = np.zeros(6)
            dq[:5] = np.clip((q - E.DATA.qpos[:5]) * 0.5, -0.012, 0.012)
            dq[5] = self._clamp_cmd(grip_rate)
            self.current_skill, self.current_stage = skill, stage
            self._execute(dq, stage)

    # ------------------------------------------------------------ seat bias
    def _estimate_seat_bias(self):
        """Held-cube offset vs proprioceptive seat model, from wrist vision.

        Only trusted when several fresh stereo estimates agree and the
        deviation is small (< 3.5 cm); otherwise zero.
        """
        samples = []
        for _ in range(8):
            self._vision_update()
            if self.cube_est is None:
                continue
            src = getattr(self.vision, "last_source", None)
            c = np.asarray(self.cube_est, float)
            if src in ("stereo_only", "stereo_fused") and c[2] > 0.06:
                samples.append(c.copy())
        if len(samples) < 4:
            return np.zeros(3)
        arr = np.array(samples)
        med = np.median(arr, axis=0)
        spread = float(np.median(np.linalg.norm(arr - med, axis=1)))
        dev = med - self._seat_cube_est()
        if spread > 0.012 or np.linalg.norm(dev) > 0.035:
            return np.zeros(3)
        return dev

    def _seat(self):
        return self._seat_cube_est() + self._seat_bias

    def _project_reachable_air(self, aim, pitch_deg, dest_pitch_deg):
        """If the requested air pose is outside the 5-DOF workspace, choose the
        closest feasible pose whose cube error stays < 6 cm and whose pitch
        stays within 15 deg of the request (FK/IK only, no ground truth)."""
        aim = np.asarray(aim, float).copy()

        def score(cand, p):
            goal = E.grasp_tip(cand, np.radians(p))
            q, _, _ = self._solve_q_pose(goal, p)
            fk = mujoco.MjData(E.MODEL)
            fk.qpos[:] = E.DATA.qpos[:]
            fk.qpos[:5] = q
            mujoco.mj_forward(E.MODEL, fk)
            R = fk.site("gripperframe").xmat.reshape(3, 3)
            seat = fk.site("gripperframe").xpos + R @ E.GRASP_LOCAL
            pit = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))
            return seat, pit

        seat, pit = score(aim, pitch_deg)
        base_err = float(np.linalg.norm(seat - aim))
        if base_err < 0.018 and abs(pit - pitch_deg) < 3.0:
            return aim, pitch_deg
        best = (base_err + 0.002 * abs(pit - dest_pitch_deg), aim, pitch_deg)
        rdir = aim[:2] / max(float(np.linalg.norm(aim[:2])), 1e-6)
        for dp in np.arange(-14.0, 14.01, 2.0):
            p = float(np.clip(pitch_deg + dp, 20.0, 84.0))
            if abs(p - dest_pitch_deg) > 13.5:
                continue
            for dr in (0.0, -0.015, -0.03, 0.015):
                for dz in (0.0, -0.015, 0.015):
                    cand = aim.copy()
                    cand[:2] += dr * rdir
                    cand[2] += dz
                    seat, pit = score(cand, p)
                    err = float(np.linalg.norm(seat - aim))
                    perr = abs(pit - dest_pitch_deg)
                    if perr > 14.0:
                        continue
                    sc = err + 0.0015 * perr
                    if sc < best[0]:
                        best = (sc, cand, p)
        return best[1], float(best[2])

    def _drive_pose(self, goal_tip, pitch_deg, skill, stage, max_dq=0.022,
                   grip_rate=0.04, settle=12):
        """Joint-space move to the balanced-weight numerical IK solution
        (robust across the low-pitch fold where DLS servo diverges), then
        closed-loop PI-D polish. Returns slipped flag."""
        goal_tip = np.asarray(goal_tip, float)
        q_goal, _, _ = self._solve_q_pose(goal_tip, float(pitch_deg))
        q_start = E.DATA.qpos[:5].copy()
        dist = float(np.max(np.abs(q_goal - q_start)))
        steps = int(np.clip(dist / 0.010, 40, 150))
        empty = 0
        pitch = np.radians(pitch_deg)
        for t in range(1, steps + 10):
            uu = smoothstep(t / steps)
            qi = (1 - uu) * q_start + uu * q_goal
            dq = np.zeros(6)
            dq[:5] = np.clip((qi - E.DATA.qpos[:5]) * 0.55, -max_dq, max_dq)
            dq[5] = self._clamp_cmd(grip_rate)
            if self.step_count % 4 == 0:
                self._vision_update()
            self.current_skill, self.current_stage = skill, stage
            self._execute(dq, stage)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5:
                    return True
            else:
                empty = 0
            if t > steps and np.max(np.abs(q_goal - E.DATA.qpos[:5])) < 0.02:
                break
        self._reset_integrator()
        _, slipped = self._servo(goal_tip, pitch, stage, skill,
                                 max_steps=50 + settle, tol=0.003, pitch_tol_deg=1.2,
                                 max_dq=0.016, gain_p=0.5, gain_o=0.9,
                                 avoid=False, use_integral=True, ramp=8)
        return slipped

    # ------------------------------------------------------------ residual
    def _carry_obs(self, dest_pos, dest_pitch_deg, end_kind, q_jaw):
        d = np.asarray(dest_pos, float)
        seat = self._seat()
        r = float(np.linalg.norm(d[:2]))
        th = float(np.arctan2(d[1], d[0]))
        vis = self.vision
        stereo = 1.0 if getattr(vis, "last_source", None) in ("stereo_only", "stereo_fused") else 0.0
        return np.array([
            (r - 0.27) / 0.10,
            np.sin(th), np.cos(th),
            (d[2] - 0.15) / 0.10,
            (dest_pitch_deg - 52.0) / 28.0,
            (G.pitch_of_gripper() - dest_pitch_deg) / 20.0,
            (seat[0] - d[0]) / 0.10,
            (seat[1] - d[1]) / 0.10,
            (seat[2] - d[2]) / 0.10,
            (q_jaw - 0.41) / 0.12,
            (q_jaw + 0.10) / 0.50,
            1.0 if end_kind == "air" else 0.0,
            stereo,
            float(np.linalg.norm(self._seat_bias)) / 0.03,
            min(self._min_obs_clearance(d[:2]), 0.30) / 0.30,
            len(self._obs_mem) / 3.0,
            float(np.linalg.norm(self._int_p)) / 0.02,
            float(np.linalg.norm(self._int_o)) / 0.06,
        ], dtype=float)

    def _query_carry_rl(self, obs):
        pol = self.carry_policy
        if pol is None:
            return np.zeros(len(CARRY_BOUNDS))
        delta, u, logp, val = pol.act(obs, rng=self.carry_rng,
                                      deterministic=self.carry_deterministic)
        self._carry_records.append({"obs": np.asarray(obs, float).copy(),
                                    "u": None if u is None else np.asarray(u, float).copy(),
                                    "logp": float(logp), "val": float(val)})
        return np.asarray(delta, float) * float(self.carry_residual_scale)

    # ------------------------------------------------------------ carry core
    def _carry_air_common(self, skill, dest_pos, dest_pitch_deg, end_kind,
                          timeout_steps=700):
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        dest_pos = np.asarray(dest_pos, float).copy()
        if end_kind == "ground":
            dest_pos[2] = 0.018
        dest_pitch_deg = float(np.clip(dest_pitch_deg, 25.0, 80.0))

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
        self._seat_bias = np.zeros(3)
        seat = self._seat_cube_est()
        if not self._held_prop() or seat[2] < 0.05:
            return finish("failed", "not_holding", slipped=False,
                          end_err_est_m=float(np.linalg.norm(seat - dest_pos)))

        # 0) settle + firm clamp, then estimate held-cube seat bias from vision
        self._hold_still(10, skill)
        self._seat_bias = self._estimate_seat_bias()
        self._reset_integrator()
        pitch_start = np.radians(G.pitch_of_gripper())

        # residual query (decision at carry start, after settling)
        q_jaw = float(E.DATA.qpos[5])
        obs = self._carry_obs(dest_pos, dest_pitch_deg, end_kind, q_jaw)
        dres = self._query_carry_rl(obs)
        dr_r, dt_r, dz_r, dp_r, drel_r = [float(v) for v in dres]
        rdir = dest_pos[:2] / max(float(np.linalg.norm(dest_pos[:2])), 1e-6)
        tdir = np.array([-rdir[1], rdir[0]])
        dxy = dr_r * rdir + dt_r * tdir

        aim = dest_pos.copy()
        aim[:2] += dxy
        if end_kind == "air":
            aim[2] = float(np.clip(dest_pos[2] + dz_r, 0.10, 0.32))
        aim_pitch_deg = float(np.clip(dest_pitch_deg + dp_r, 22.0, 82.0))
        if end_kind == "air":
            aim, aim_pitch_deg = self._project_reachable_air(aim, aim_pitch_deg, dest_pitch_deg)
        pitch_dest = np.radians(aim_pitch_deg)

        slipped = False

        def slip_fail():
            return finish("failed", "slip", slipped=True,
                          end_err_est_m=float(np.linalg.norm(self._seat() - dest_pos)))

        # 1) gentle lift to cruise height (keep current pitch)
        obs_h = self._obs_max_h()
        seat = self._seat()
        cruise_cube_z = float(np.clip(max(seat[2] + 0.02, obs_h + 0.115,
                                          aim[2] + 0.05, 0.215), 0.215, 0.30))
        if seat[2] < cruise_cube_z - 0.008:
            lift_cube = np.array([seat[0], seat[1], cruise_cube_z])
            goal = E.grasp_tip(lift_cube, pitch_start) + (self._seat_cube_est() - seat)
            _, slipped = self._servo(goal, pitch_start, "carry_lift", skill,
                                     max_steps=90, tol=0.012, max_dq=0.026,
                                     gain_p=0.5, gain_o=0.7, avoid=True,
                                     use_integral=False, ramp=18)
            if slipped:
                return slip_fail()

        # 2) jerk-limited cylindrical arc, pitch synced, progress gated
        tip0 = E.tip_pos().copy()
        seat_tip_off = E.tip_pos() - self._seat()   # tip relative to held cube
        dest_tip = aim + seat_tip_off
        # recompute tip target from desired pitch: grasp_tip uses pitch
        # Transit keeps the pickup pitch (pitch changes happen at cruise height
        # only through the final pose drive); avoids the low-pitch fold.
        transit_pitch = float(pitch_start)
        dest_tip = E.grasp_tip(aim, transit_pitch) + (self._seat_cube_est() - self._seat())
        dest_cruise = dest_tip.copy()
        dest_cruise[2] = float(np.clip(max(dest_tip[2], dest_tip[2] + (cruise_cube_z - aim[2])),
                                       0.18, 0.32))
        ra, rb = float(np.linalg.norm(tip0[:2])), float(np.linalg.norm(dest_cruise[:2]))
        tha = float(np.arctan2(tip0[1], tip0[0]))
        thb = float(np.arctan2(dest_cruise[1], dest_cruise[0]))
        dth = float((thb - tha + np.pi) % (2 * np.pi) - np.pi)
        dist = float(np.linalg.norm(dest_cruise - tip0))
        nominal = max(60, int(dist / 0.0030))
        du = 1.0 / nominal
        u = 0.0
        empty = 0
        for t in range(min(300, max(timeout_steps - 300, 120))):
            s = smoothstep(u)
            r = (1 - s) * ra + s * rb
            th = tha + s * dth
            gz = min((1 - s) * tip0[2] + s * dest_cruise[2] + 0.015 * np.sin(np.pi * s), 0.325)
            goal = np.array([r * np.cos(th), r * np.sin(th), gz])
            pitch = transit_pitch
            # anti-slip: slow down if jaw is creeping closed (cube sliding)
            creep = float(E.DATA.qvel[5]) < -0.25
            err = self._step(goal, pitch, "carry", skill, grip="hold",
                             grip_rate=0.045, avoid=True,
                             max_dq=0.022 if creep else 0.034,
                             gain_p=0.55, gain_o=0.78, use_integral=False,
                             vision_every=3)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5 and t > 8:
                    return slip_fail()
            else:
                empty = 0
            if err < 0.030:
                u = min(1.0, u + du)
            elif err < 0.060:
                u = min(1.0, u + 0.45 * du)
            else:
                u = min(1.0, u + 0.15 * du)
            if u >= 1.0 and err < 0.015:
                break

        tip_off = self._seat_cube_est() - self._seat()

        if end_kind == "air":
            # 3a) precision pose + pitch servo at the air destination
            self._reset_integrator()
            goal = E.grasp_tip(aim, pitch_dest) + tip_off
            slipped = self._drive_pose(goal, aim_pitch_deg, skill, "air_align")
            if slipped:
                return slip_fail()
            self._hold_still(14, skill, "hold")
            seat = self._seat()
            err = float(np.linalg.norm(seat - dest_pos))
            pitch_err = float(abs(G.pitch_of_gripper() - dest_pitch_deg))
            ok = self._held_prop() and err < 0.06 and pitch_err <= 15
            return finish("success" if ok else "failed",
                          None if ok else ("slip" if not self._held_prop() else "end_miss"),
                          slipped=bool(not self._held_prop()), end_err_est_m=err)

        # 3b) ground destination: hover above dest, lock xy + pitch
        self._reset_integrator()
        hover_cube = np.array([aim[0], aim[1], 0.080])
        goal_h = E.grasp_tip(hover_cube, pitch_dest) + tip_off
        slipped = self._drive_pose(goal_h, aim_pitch_deg, skill, "place_hover")
        if slipped:
            return slip_fail()

        # 4) slow vertical descent with table-contact stall detection
        q_jaw = float(E.DATA.qpos[5])
        z_nom = float(np.clip(0.0175 + 0.022 * (q_jaw - 0.41), 0.0145, 0.0215))
        z_target = float(np.clip(z_nom + drel_r, 0.0145, 0.0245))
        z0 = float(self._seat()[2])
        ud = 0.0
        empty = 0
        stall = 0
        prev_tip_z = float(E.tip_pos()[2])
        for t in range(150):
            zc = (1 - ud) * z0 + ud * z_target
            cube_cmd = np.array([aim[0], aim[1], zc])
            goal_d = E.grasp_tip(cube_cmd, pitch_dest) + tip_off
            err = self._step(goal_d, pitch_dest, "place", skill, grip="hold",
                             grip_rate=0.04, avoid=False, max_dq=0.018,
                             gain_p=0.55, gain_o=0.88, use_integral=True,
                             vision_every=6)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5:
                    slipped = True
                    break
            else:
                empty = 0
            tip_z = float(E.tip_pos()[2])
            if self._seat()[2] < 0.030 and goal_d[2] < tip_z - 0.004 and abs(tip_z - prev_tip_z) < 0.0005:
                stall += 1
                if stall >= 5:
                    break
            else:
                stall = 0
            prev_tip_z = tip_z
            if err < 0.010 and ud < 1.0:
                ud = min(1.0, ud + 0.035)
            elif ud < 1.0 and t > 40:
                ud = min(1.0, ud + 0.015)
            if ud >= 1.0 and err < 0.004 and abs(G.pitch_of_gripper() - aim_pitch_deg) < 2.5:
                break
        if not slipped:
            self._hold_still(8, skill, "place", grip_rate=0.035)

        seat = self._seat()
        pre_err = float(np.linalg.norm(seat[:2] - dest_pos[:2]))
        pre_pitch = float(G.pitch_of_gripper())
        pre_pitch_err = float(abs(pre_pitch - dest_pitch_deg))

        # 5) joint-locked gentle opening, then back-then-up retreat
        if not slipped:
            tip_hold = E.tip_pos().copy()
            q_open0 = float(E.DATA.qpos[5])
            q_hold5 = E.DATA.qpos[:5].copy()
            for t in range(70):
                dq = np.zeros(6)
                dq[:5] = np.clip((q_hold5 - E.DATA.qpos[:5]) * 0.45, -0.010, 0.010)
                dq[5] = 0.011 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
                self.current_skill, self.current_stage = skill, "open"
                self._execute(dq, "open")
                if E.DATA.qpos[5] >= q_open0 + 0.28:
                    break
            for t in range(30):
                dq = np.zeros(6)
                dq[:5] = np.clip((q_hold5 - E.DATA.qpos[:5]) * 0.45, -0.010, 0.010)
                dq[5] = 0.035 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
                self.current_skill, self.current_stage = skill, "open"
                self._execute(dq, "open")
                if E.DATA.qpos[5] >= E.GRIP_OPEN - 0.04:
                    break
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            # Vertical joint-space lift-out: at shallow release pitch the
            # back-then-up retreat sweeps the released cube sideways.
            up_goal = tip_hold + np.array([0.0, 0.0, 0.11])
            q_up, _, _ = self._solve_q_pose(up_goal, float(G.pitch_of_gripper()))
            q_s = E.DATA.qpos[:5].copy()
            steps = 70
            for t in range(1, steps + 8):
                uu = smoothstep(t / steps)
                qi = (1 - uu) * q_s + uu * q_up
                dq = np.zeros(6)
                dq[:5] = np.clip((qi - E.DATA.qpos[:5]) * 0.5, -0.022, 0.022)
                dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
                self.current_skill, self.current_stage = skill, "retreat"
                self._execute(dq, "retreat")

        self.cube_est = None
        self.vision.cube_est = None
        fresh = []
        for _ in range(4):
            self._vision_update()
            if self.cube_est is not None:
                fresh.append(np.asarray(self.cube_est, float))
        if fresh:
            cube = np.median(np.array(fresh), axis=0)
            err = float(np.linalg.norm(cube[:2] - dest_pos[:2]))
            ok = (not slipped and err < 0.06 and cube[2] < 0.05 and pre_pitch_err <= 15)
        else:
            err = pre_err
            ok = (not slipped and pre_err < 0.05 and pre_pitch_err <= 15)
        r = finish("success" if ok else "failed",
                   None if ok else ("slip" if slipped else "end_miss"),
                   slipped=bool(slipped), end_err_est_m=err,
                   pre_release_err_m=pre_err,
                   pitch_deg=pre_pitch, pitch_err_deg=pre_pitch_err)
        self.skill_calls[-1] = r
        return r

    def _servo_open(self, goal, pitch, skill, max_steps, max_dq):
        for t in range(max_steps):
            err = self._step(goal, pitch, "retreat", skill, grip="open",
                             avoid=True, max_dq=max_dq, gain_p=0.48,
                             gain_o=0.35, use_integral=False, vision_every=4)
            if err < 0.015 and t >= 6:
                break

    def carry_air_ground(self, dest_pos, dest_pitch_deg, timeout_steps=700):
        return self._carry_air_common("carry_air_ground", dest_pos,
                                      dest_pitch_deg, "ground", timeout_steps)

    def carry_air_air(self, dest_pos, dest_pitch_deg, timeout_steps=700):
        return self._carry_air_common("carry_air_air", dest_pos,
                                      dest_pitch_deg, "air", timeout_steps)
