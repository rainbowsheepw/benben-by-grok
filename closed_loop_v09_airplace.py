"""Benben v0.9 airplace: full closed-loop search_observe, carry_ground_air, place_air.

Observations used by the controller: wrist-camera estimates (cube_est, obs_est),
proprioception (qpos, qvel) and forward kinematics. Ground-truth object poses are
never read by the controller.

carry_ground_air upgrades:
  * slip-monitored closed-loop lift + progress-gated arc transport with online
    obstacle map repulsion (from closed_loop_v09_chain primitives)
  * terminal hover solved as a multi-start constrained IK on the proprioceptive
    seat model: minimise seat-cube -> dest distance subject to |pitch-dest| <= band,
    with the wrist roll free (success only constrains pitch), then a joint-space
    trajectory + PI-D pose lock and a hover confirmation.
  * optional bounded residual PPO correction of the IK target (position / pitch band).
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco
from scipy.optimize import least_squares, minimize

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import closed_loop_v09_chain as CL9
import skills_v079 as SK9
import wrist_stereo_v078 as ST8

AIRPLACE_OBS_DIM = 14
AIRPLACE_ACT_DIM = 4
# [dx, dy, dz (m), d_pitch_band (deg)]
AIRPLACE_BOUNDS = np.array([0.020, 0.020, 0.020, 3.0], dtype=float)
PITCH_BAND = 13.5

_FK = mujoco.MjData(E.MODEL)


def _fk_seat(q5, q_full):
    _FK.qpos[:] = q_full
    _FK.qpos[:5] = q5
    mujoco.mj_kinematics(E.MODEL, _FK)
    tip = _FK.site("gripperframe").xpos
    R = _FK.site("gripperframe").xmat.reshape(3, 3)
    seat = tip + R @ E.GRASP_LOCAL
    pitch = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))
    return seat.copy(), pitch


def solve_air_hover(dest, pitch_deg, q_now, q_full, pitch_band=PITCH_BAND,
                    n_random=18, seed=0):
    """Multi-start constrained IK for the held cube seat (FK only)."""
    dest = np.asarray(dest, float)
    lo, hi = E.Q_MIN[:5] + 0.01, E.Q_MAX[:5] - 0.01
    rs = np.random.default_rng(seed)
    starts = [np.asarray(q_now, float)]
    starts += [rs.uniform(lo, hi) for _ in range(n_random)]
    best = None
    for q0 in starts:
        def resid(q):
            c, p = _fk_seat(q, q_full)
            return np.concatenate([(c - dest) / 0.002, [(p - pitch_deg) / 0.01]])
        s = least_squares(resid, np.clip(q0, lo, hi), bounds=(lo, hi))

        def f(q):
            c, p = _fk_seat(q, q_full)
            return float(np.sum((c - dest) ** 2))

        cons = [{"type": "ineq",
                 "fun": lambda q: pitch_band - abs(_fk_seat(q, q_full)[1] - pitch_deg)}]
        m = minimize(f, s.x, bounds=list(zip(lo, hi)), constraints=cons,
                     method="SLSQP", options={"maxiter": 120, "ftol": 1e-12})
        q = m.x
        c, p = _fk_seat(q, q_full)
        if abs(p - pitch_deg) > pitch_band + 0.4:
            q = s.x
            c, p = _fk_seat(q, q_full)
        err = float(np.linalg.norm(c - dest))
        cost = err + 0.004 * max(0.0, abs(p - pitch_deg) - 14.0)
        # prefer staying near current posture when costs tie
        cost += 0.0005 * float(np.linalg.norm(q - q_now))
        if best is None or cost < best[0]:
            best = (cost, q.copy(), err, abs(p - pitch_deg))
        if best[2] < 0.002 and best[3] <= pitch_band + 0.2 and len(starts) > 4:
            # good enough exact solution found; still cheap to stop early
            if q0 is not starts[0] or best[2] < 0.002:
                break
    return best[1], best[2], best[3]



# ==== v0.95 ground-grasp helpers (ported from closed_loop_v095_ground, zero residual) ====
HOVER_SETTLE_MAX = 45
STAGED_DESCENT = True
STAGED_DZ = 0.012
HOVER_GAIN_O = 0.9
GROUND_CL_ACT_DIM = 4
TABLE_CUBE_Z = 0.018

def _g_project_to_table(cube_est, center=SK9.CerebellumV079.STEREO_CENTER,
                     tilt_deg=SK9.CerebellumV079.STEREO_TILT_DEG,
                     baseline=SK9.CerebellumV079.STEREO_BASELINE,
                     table_z=TABLE_CUBE_Z):
    """用 v0.7.9 名义左眼相机位姿将视觉估计射线投影到桌面平面 z=table_z。"""
    if cube_est is None:
        return None
    c = np.asarray(cube_est, dtype=float)
    (cam_l, _), _ = ST8.stereo_poses(center, tilt_deg, baseline)
    ray = c - cam_l
    if ray[2] < -0.04 and cam_l[2] > table_z + 0.02:
        t = (table_z - cam_l[2]) / ray[2]
        if 0.04 < t < 2.5:
            p = cam_l + t * ray
            if 0.05 < p[0] < 0.52 and abs(p[1]) < 0.42:
                return np.array([p[0], p[1], table_z], dtype=float)
    return np.array([c[0], c[1], table_z], dtype=float)



def _g_adaptive_ground_pitch(cube_xy):
    """远距方块（如 realistic r=0.37m）适度降低下俯角，避免 5DOF 关节限位。"""
    r = float(np.linalg.norm(cube_xy[:2]))
    drop_deg = float(np.clip((r - 0.30) * 130.0, 0.0, 13.0))
    return float(np.radians(68.0 - drop_deg))


class CerebellumV09AirPlace(CL9.CerebellumV09Chain):
    cl_policy = None
    cl_rng = None
    cl_deterministic = True
    airplace_policy = None
    residual_deterministic = True
    residual_rng = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._air_rl_records = []
        self._g_obs_map = []
        self._rl_traj = []

    def reset(self, cube_xy, rng=None):
        super().reset(cube_xy, rng=rng)
        self._air_rl_records = []
        self._g_obs_map = []
        self._rl_traj = []
        return self

    # ------------------------------------------------------------ helpers
    def _drive_q_hold(self, q_goal5, skill, stage, max_dq=0.03, settle=20):
        q_goal5 = np.asarray(q_goal5, float)
        dist = float(np.max(np.abs(q_goal5 - E.DATA.qpos[:5])))
        steps = int(np.clip(dist / 0.010, 40, 150))
        q_start = E.DATA.qpos[:5].copy()
        empty = 0
        slipped = False
        for t in range(1, steps + settle + 1):
            u = min(t / steps, 1.0)
            u = u * u * (3 - 2 * u)
            qi = (1 - u) * q_start + u * q_goal5
            dq = np.zeros(6)
            dq[:5] = np.clip((qi - E.DATA.qpos[:5]) * 0.6, -max_dq, max_dq)
            dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
            if self.step_count % 3 == 0:
                self._vision_update()
            self.current_skill, self.current_stage = skill, stage
            self._execute(dq, stage)
            if E.DATA.qpos[5] < -0.10:
                empty += 1
                if empty >= 5:
                    slipped = True
                    break
            else:
                empty = 0
        return slipped

    def _air_obs(self, dest, pitch_deg, pred_err, pred_pitch_err):
        d = np.asarray(dest, float)
        seat = self._seat_cube_est()
        r = float(np.linalg.norm(d[:2]))
        th = float(np.arctan2(d[1], d[0]))
        q = E.DATA.qpos[:5]
        return np.array([
            (r - 0.27) / 0.09,
            np.sin(th), np.cos(th),
            (d[2] - 0.21) / 0.09,
            (pitch_deg - 52.0) / 28.0,
            (seat[0] - d[0]) / 0.08,
            (seat[1] - d[1]) / 0.08,
            (seat[2] - d[2]) / 0.08,
            pred_err / 0.06,
            pred_pitch_err / 15.0,
            (q[3] - 1.0) / 0.6,
            np.sin(q[4]), np.cos(q[4]),
            (float(E.DATA.qpos[5]) - 0.41) / 0.12,
        ], dtype=float)


    # ==== v0.95 verified ground grasp (DR-robust lift/retry) ported into airplace ====
    def _g_proj(self, cube_est):
        return _g_project_to_table(
            cube_est, center=self.STEREO_CENTER,
            tilt_deg=self.STEREO_TILT_DEG, baseline=self.STEREO_BASELINE)

    # -------------------------------------------------- 在线障碍物地图
    def _g_update_obs_map(self):
        for o in (self.obs_est or []):
            xy = np.asarray(o["xy"], dtype=float)
            if not (0.08 < xy[0] < 0.48 and abs(xy[1]) < 0.35):
                continue
            h = float(np.clip(o.get("h", 0.09), 0.04, 0.14))
            r = float(np.clip(o.get("r", 0.028), 0.018, 0.042))
            matched = False
            for m in self._g_obs_map:
                if np.linalg.norm(m["xy"] - xy) < 0.075:
                    m["xy"] = 0.7 * m["xy"] + 0.3 * xy
                    m["h"] = max(m["h"], h)
                    m["r"] = max(m["r"], r)
                    m["hits"] += 1
                    matched = True
                    break
            if not matched and len(self._g_obs_map) < 6:
                self._g_obs_map.append({"xy": xy.copy(), "h": h, "r": r, "hits": 1})

    def _g_safe_z(self):
        max_h = max((o["h"] for o in self._g_obs_map), default=0.10)
        return float(np.clip(max_h + 0.08, 0.19, 0.22))

    def _g_vision_update(self):
        CL9.CerebellumV09Chain._vision_update(self)
        self._g_update_obs_map()


    # -------------------------------------------------- 闭环避障安全滤波
    def _g_apply_obs_avoid(self, goal_tip, stage_name):
        if not self.use_safety or not self._g_obs_map:
            return goal_tip
        if stage_name in ("descend_low", "close", "fine_align", "search"):
            return goal_tip
        tip = E.tip_pos()
        g = np.asarray(goal_tip, dtype=float).copy()
        for o in self._g_obs_map:
            oxy = o["xy"]
            oh = o["h"]
            margin = o["r"] + 0.045
            d_tip = tip[:2] - oxy
            dist_tip = float(np.linalg.norm(d_tip))
            if tip[2] < oh + 0.06 and dist_tip < margin and dist_tip > 1e-5:
                push = (d_tip / dist_tip) * (margin - dist_tip) * 0.85
                g[:2] += push
                g[2] = max(g[2], min(oh + 0.08, 0.22))
            if stage_name in ("hover", "move_end", "lift"):
                seg = g[:2] - tip[:2]
                seg_len2 = float(np.dot(seg, seg))
                if seg_len2 > 1e-6:
                    t_proj = float(np.clip(np.dot(oxy - tip[:2], seg) / seg_len2, 0.0, 1.0))
                    closest = tip[:2] + t_proj * seg
                    d_seg = float(np.linalg.norm(oxy - closest))
                    if d_seg < margin and min(tip[2], g[2]) < oh + 0.055:
                        g[2] = max(g[2], min(oh + 0.08, 0.22))
        return g

    def _g_ik_step(self, goal_tip, pitch, grip_cmd, stage_name,
                 gain_p=0.55, gain_o=0.55, max_dq=0.05, int_err=None):
        g = self._g_apply_obs_avoid(goal_tip, stage_name)
        if int_err is not None:
            g = g + int_err
        dq = E.ik_dq(g, pitch, gain_p=gain_p, gain_o=gain_o, max_dq=max_dq)
        q5 = float(E.DATA.qpos[5])
        if grip_cmd == "open":
            dq[5] = np.clip(E.GRIP_OPEN - q5, -0.08, 0.08)
        elif grip_cmd == "hold":
            dq[5] = -0.03 if q5 > E.GRIP_CLOSE else 0.0
        elif isinstance(grip_cmd, (int, float)):
            dq[5] = float(grip_cmd) if q5 > E.GRIP_CLOSE else 0.0
        self.current_skill = "grasp_ground"
        self.current_stage = stage_name
        if self.step_count % 2 == 0:
            self._g_vision_update()
        self._execute(dq, stage_name)
        return float(np.linalg.norm(np.asarray(goal_tip, float) - E.tip_pos()))

    # -------------------------------------------------- RL 观测与决策
    def _g_cl_obs(self, phase_id, est_cube, end_pose, pitch_nom):
        tip = E.tip_pos()
        q = E.DATA.qpos[:6]
        ep = np.asarray(end_pose["pos"], dtype=float)
        c = np.asarray(est_cube, dtype=float)
        r = float(np.linalg.norm(c[:2]))
        th = float(np.arctan2(c[1], c[0]))
        min_obs_d = 0.5
        for o in self._g_obs_map:
            min_obs_d = min(min_obs_d, float(np.linalg.norm(tip[:2] - o["xy"])))
        phase_oh = np.zeros(4, dtype=float)
        phase_oh[phase_id] = 1.0
        return np.concatenate([
            [r - 0.28, np.sin(th), np.cos(th), c[2] - 0.018],
            tip - c,
            ep - c,
            [np.radians(end_pose["pitch_deg"]) - 1.0,
             pitch_nom - E.GRASP_PITCH,
             float(q[5]),
             min_obs_d,
             len(self._g_obs_map) / 3.0,
             1.0 if self.dr is not None else 0.0],
            phase_oh,
        ])

    def _g_query_rl(self, phase_id, est_cube, end_pose, pitch_nom):
        obs = self._g_cl_obs(phase_id, est_cube, end_pose, pitch_nom)
        if self.cl_policy is None:
            delta = np.zeros(GROUND_CL_ACT_DIM, dtype=float)
            item = {"obs": obs, "u": None, "logp": None,
                    "val": 0.0, "delta": delta, "phase": phase_id,
                    "step_rew": 0.0, "col_start": int(self.collision_steps)}
            self._rl_traj.append(item)
            return delta, item
        delta, u, logp, val = self.cl_policy.act(
            obs, rng=self.cl_rng, deterministic=self.cl_deterministic)
        item = {"obs": obs, "u": u, "logp": logp,
                "val": val, "delta": delta, "phase": phase_id,
                "step_rew": 0.0, "col_start": int(self.collision_steps)}
        self._rl_traj.append(item)

    def grasp_ground(self, target=None, end_pose=None, timeout_steps=720):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        self._rl_traj = []

        est_cube = self._g_proj(self._cube())
        if est_cube is None:
            est_cube = np.array([0.28, 0.0, TABLE_CUBE_Z], dtype=float)

        max_attempts = 2
        holding_est = False
        grasp_pitch = _g_adaptive_ground_pitch(est_cube[:2])

        for attempt in range(max_attempts):
            if self.step_count - t0 >= timeout_steps - 160:
                break
            grasp_pitch = _g_adaptive_ground_pitch(est_cube[:2])
            safe_z = self._g_safe_z()

            # ---- Phase 1: 高空安全过渡 + 悬停闭环视觉精对准 ----
            hover_goal = E.grasp_tip(est_cube, grasp_pitch) + np.array([0.0, 0.0, 0.105])
            far_buf = []
            for t in range(105):
                if self.step_count - t0 >= timeout_steps - 170:
                    break
                tip = E.tip_pos()
                horiz = float(np.linalg.norm(tip[:2] - hover_goal[:2]))
                g = hover_goal.copy()
                if horiz > 0.055:
                    g[2] = max(g[2], safe_z)
                self._g_ik_step(g, grasp_pitch, "open", "hover",
                              gain_p=0.55, max_dq=0.055)
                if self.cube_est is not None and horiz < 0.10:
                    p = self._g_proj(self.cube_est)
                    if p is not None:
                        d_p = float(np.linalg.norm(p[:2] - est_cube[:2]))
                        if d_p < 0.075:
                            est_cube = 0.72 * est_cube + 0.28 * p
                            far_buf.clear()
                        elif d_p < 0.16:
                            far_buf.append(p)
                            if len(far_buf) >= 3 and np.max(np.linalg.norm(
                                    np.array(far_buf) - far_buf[-1], axis=1)) < 0.03:
                                est_cube = np.median(np.array(far_buf), axis=0)
                                far_buf.clear()
                        grasp_pitch = _g_adaptive_ground_pitch(est_cube[:2])
                        hover_goal = E.grasp_tip(est_cube, grasp_pitch) + np.array([0.0, 0.0, 0.105])
                if np.linalg.norm(hover_goal - tip) < 0.015 and t >= 12:
                    break

            # 悬停多帧驻留视觉融合 + RL 节点 0 (hover_refine)
            samps = []
            for _ in range(10):
                self._g_ik_step(hover_goal, grasp_pitch, "open", "hover_refine",
                              gain_p=0.45, max_dq=0.025)
                self._g_vision_update()
                if self.cube_est is not None:
                    p = self._g_proj(self.cube_est)
                    if p is not None and np.linalg.norm(p[:2] - est_cube[:2]) < 0.065:
                        samps.append(p)
            if len(samps) >= 3:
                est_cube = np.median(np.array(samps), axis=0)
            grasp_pitch = _g_adaptive_ground_pitch(est_cube[:2])
            # v0.95: 悬停姿态收敛门控——俯仰未到位不下探（否则浅俯仰下探时固定颚压住方块顶面卡死）
            for _ in range(HOVER_SETTLE_MAX):
                if G.pitch_of_gripper() >= np.degrees(grasp_pitch) - 4.0:
                    break
                hover_goal = E.grasp_tip(est_cube, grasp_pitch) + np.array([0.0, 0.0, 0.105])
                self._g_ik_step(hover_goal, grasp_pitch, "open", "hover_refine",
                              gain_p=0.40, gain_o=HOVER_GAIN_O, max_dq=0.035)

            d_hover, item_h = self._g_query_rl(0, est_cube, end_pose, grasp_pitch)
            target_cube = est_cube + np.array([d_hover[0], d_hover[1], d_hover[2]])
            target_cube[2] = float(np.clip(target_cube[2], 0.008, 0.032))
            pitch_cmd = float(np.clip(grasp_pitch + d_hover[3],
                                      np.radians(48.0), np.radians(78.0)))

            # ---- Phase 2: 闭环视觉伺服下探 ----
            desc_int = np.zeros(3, dtype=float)
            d_desc, item_d = self._g_query_rl(1, target_cube, end_pose, pitch_cmd)
            for t in range(100):
                if self.step_count - t0 >= timeout_steps - 150:
                    break
                tip = E.tip_pos()
                if tip[2] > 0.075 and self.cube_est is not None:
                    p = self._g_proj(self.cube_est)
                    if p is not None and np.linalg.norm(p[:2] - est_cube[:2]) < 0.04:
                        est_cube[:2] = 0.85 * est_cube[:2] + 0.15 * p[:2]
                        target_cube[:2] = est_cube[:2] + d_hover[:2]
                cur_cube = target_cube + np.array([d_desc[0], d_desc[1], d_desc[2]])
                cur_cube[2] = float(np.clip(cur_cube[2], 0.008, 0.032))
                cur_pitch = float(np.clip(pitch_cmd + d_desc[3],
                                          np.radians(48.0), np.radians(78.0)))
                goal_tip = E.grasp_tip(cur_cube, cur_pitch)
                final_goal = goal_tip.copy()
                if STAGED_DESCENT:
                    # v0.95: 分段下探——目标 z 每步最多比当前低 STAGED_DZ，保持姿态不翻分支
                    goal_tip = goal_tip.copy()
                    goal_tip[2] = max(goal_tip[2], tip[2] - STAGED_DZ)
                desc_int = np.clip(desc_int + 0.03 * (goal_tip - tip), -0.012, 0.012)
                st_name = "descend_low" if tip[2] < 0.075 else "descend"
                err = self._g_ik_step(goal_tip, cur_pitch, "open", st_name,
                                    gain_p=0.50, max_dq=0.038, int_err=desc_int)
                # v0.95 fix: 终止判据必须对最终抓取目标，而非分段下探的中间路点
                # （否则中间路点距当前 tip 仅 ~STAGED_DZ，err<8mm 会在半空提前结束下探）
                err_final = float(np.linalg.norm(final_goal - E.tip_pos()))
                if err_final < 0.008 and t >= 12:
                    break
            col_d = int(self.collision_steps) - item_d["col_start"]
            item_h["step_rew"] = -0.008 * min(col_d, 15)
            item_d["step_rew"] = -0.008 * min(col_d, 15)

            # ---- Phase 3: 闭环接触检测夹爪闭合 ----
            d_close, item_c = self._g_query_rl(2, target_cube, end_pose, pitch_cmd)
            close_cube = target_cube + np.array([d_close[0], d_close[1], d_close[2]])
            close_cube[2] = float(np.clip(close_cube[2], 0.008, 0.032))
            close_goal = E.grasp_tip(close_cube, pitch_cmd)
            close_rate = float(np.clip(0.024 + 0.08 * d_close[3], 0.015, 0.038))
            prev_q5 = float(E.DATA.qpos[5])
            stable_steps = 0
            empty_detected = False
            for t in range(65):
                self._g_ik_step(close_goal, pitch_cmd, -close_rate, "close",
                              gain_p=0.35, max_dq=0.018, int_err=desc_int * 0.5)
                q5 = float(E.DATA.qpos[5])
                if q5 <= E.GRIP_CLOSE + 0.010 and t >= 30:
                    empty_detected = True
                    break
                if abs(q5 - prev_q5) < 0.0018 and t >= 20 and q5 > E.GRIP_CLOSE + 0.016:
                    stable_steps += 1
                    if stable_steps >= 14:
                        break
                else:
                    stable_steps = 0
                prev_q5 = q5

            if empty_detected:
                item_c["step_rew"] = -0.25
                for _ in range(28):
                    self._g_ik_step(hover_goal + np.array([0, 0, 0.03]),
                                  E.GRASP_PITCH, "open", "retry_up",
                                  gain_p=0.55, max_dq=0.055)
                self._g_vision_update()
                if self.cube_est is not None:
                    p = self._g_proj(self.cube_est)
                    if p is not None:
                        est_cube = p
                continue

            # ---- Phase 4: 闭环竖直抬起 + 实时滑脱监测 ----
            lift_goal = close_goal.copy()
            lift_goal[2] = max(lift_goal[2] + 0.12, safe_z)
            slip_steps = 0
            slipped = False
            for t in range(85):
                err = self._g_ik_step(lift_goal, pitch_cmd, "hold", "lift",
                                    gain_p=0.42, max_dq=0.028)
                if float(E.DATA.qpos[5]) < E.GRIP_CLOSE + 0.008:
                    slip_steps += 1
                    if slip_steps >= 10 and t >= 12:
                        slipped = True
                        break
                else:
                    slip_steps = 0
                if (E.tip_pos()[2] >= lift_goal[2] - 0.020 and t >= 15) or err < 0.018:
                    break

            if slipped:
                item_c["step_rew"] = -0.25
                for _ in range(26):
                    self._g_ik_step(hover_goal + np.array([0, 0, 0.03]),
                                  E.GRASP_PITCH, "open", "retry_up",
                                  gain_p=0.55, max_dq=0.055)
                self._g_vision_update()
                if self.cube_est is not None:
                    p = self._g_proj(self.cube_est)
                    if p is not None:
                        est_cube = p
                continue

            # 训练期中段稀疏成型（仅写入 reward，绝不进入 obs）
            lifted_ok = bool(E.cube_pos()[2] > 0.055)
            col_c = int(self.collision_steps) - item_c["col_start"]
            item_c["step_rew"] = (0.35 if lifted_ok else -0.2) - 0.008 * min(col_c, 15)
            holding_est = bool(E.DATA.qpos[5] > E.GRIP_CLOSE + 0.008)
            if holding_est:
                break

        # ---- Phase 5: 避障平稳两段搬运 + 积分闭环末端精对准 ----
        if holding_est:
            end_pos = np.asarray(end_pose["pos"], dtype=float)
            end_pitch = float(np.radians(end_pose["pitch_deg"]))
            d_end, item_e = self._g_query_rl(3, est_cube, end_pose, end_pitch)
            cmd_pos = end_pos + np.array([d_end[0], d_end[1], d_end[2]])
            cmd_pitch = float(np.clip(end_pitch + d_end[3],
                                      np.radians(24.0), np.radians(82.0)))
            final_tip = E.grasp_tip(cmd_pos, cmd_pitch)
            safe_z = self._g_safe_z()

            # 段 5a：高空避障平稳直达（低速防甩脱，防肘腕翻转）
            high_tip = final_tip.copy()
            high_tip[2] = max(final_tip[2], safe_z)
            for t in range(95):
                if self.step_count - t0 >= timeout_steps - 80:
                    break
                tip = E.tip_pos()
                if np.linalg.norm(tip[:2] - final_tip[:2]) < 0.055:
                    break
                self._g_ik_step(high_tip, cmd_pitch, "hold", "move_end",
                              gain_p=0.45, gain_o=0.52, max_dq=0.032)

            # 段 5b：直接闭环伺服到 final_tip + 座位中心积分精对准
            end_int = np.zeros(3, dtype=float)
            for t in range(110):
                if self.step_count - t0 >= timeout_steps:
                    break
                tip = E.tip_pos()
                R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                seat_pos = tip + R @ E.GRASP_LOCAL
                seat_err = cmd_pos - seat_pos
                goal_t = final_tip + np.clip(seat_err - (final_tip - tip), -0.025, 0.025)
                if np.linalg.norm(final_tip - tip) < 0.06:
                    end_int = np.clip(end_int + 0.05 * (goal_t - tip), -0.022, 0.022)
                self._g_ik_step(goal_t, cmd_pitch, "hold", "fine_align",
                              gain_p=0.48, gain_o=0.55, max_dq=0.030,
                              int_err=end_int)
                if float(np.linalg.norm(seat_err)) < 0.005 and t >= 15:
                    break

        # 严格按原始 end_pose 口径汇报（与 v0.8 完全一致，零投机）
        self._g_vision_update()
        cube_true = E.cube_pos()
        end_err_true_m = float(np.linalg.norm(
            cube_true - np.asarray(end_pose["pos"], dtype=float)))
        holding_true = bool(cube_true[2] > 0.055)
        ok = holding_true and end_err_true_m < 0.06
        r = self._result(
            "grasp_ground", "success" if ok else "failed", t0, tw,
            reason=None if ok else ("empty_grasp" if not holding_true else "end_miss"),
            end_err_true_m=end_err_true_m,
            holding_true=holding_true,
            holding=bool(E.DATA.qpos[5] > E.GRIP_CLOSE + 0.008),
            pitch_deg=G.pitch_of_gripper(),
        )
        return r

    # ------------------------------------------------------------ search
    def search_observe(self, timeout_steps=90, air=False):
        t0, tw = self.step_count, time.time()
        self._reset_integrator()
        if air:
            self.vision.plane_fusion = False
            self.cube_est = None
            self.vision.cube_est = None
        err = 9.9
        samples = []
        for t in range(1, timeout_steps + 1):
            err = self._cl_step(V.SEARCH_GOAL, E.GRASP_PITCH, "search",
                                "search_observe", gain_p=0.55, gain_o=0.55,
                                max_dq=0.055, grip="open", avoid=True,
                                use_integral=False, vision_every=2)
            if err < 0.04 and self.cube_est is not None:
                samples.append(np.asarray(self.cube_est, float))
            if err < 0.025 and t > 34 and len(samples) >= 6:
                break
        # If the cube is not yet localised, keep dwelling at the observation
        # pose (closed-loop) for a few more frames before giving up.
        if len(samples) < 3:
            for t in range(24):
                err = self._cl_step(V.SEARCH_GOAL, E.GRASP_PITCH, "search",
                                    "search_observe", gain_p=0.5, gain_o=0.5,
                                    max_dq=0.03, grip="open", avoid=False,
                                    use_integral=False, vision_every=1)
                if self.cube_est is not None:
                    samples.append(np.asarray(self.cube_est, float))
                if len(samples) >= 5:
                    break
        self._vision_update()
        if self.cube_est is not None:
            samples.append(np.asarray(self.cube_est, float))
        if samples:
            self.cube_est = np.median(np.array(samples[-10:]), axis=0)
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

    # ------------------------------------------------------------ carry_ground_air
    def carry_ground_air(self, dest_pos, dest_pitch_deg, timeout_steps=620,
                         use_rl=True):
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        skill = "carry_ground_air"
        dest_pos = np.asarray(dest_pos, float).copy()
        dest_pitch_deg = float(np.clip(dest_pitch_deg, 25.0, 80.0))

        def finish(status, reason, **kw):
            return self._result(
                skill, status, t0, tw, reason=reason,
                dest_pos=[float(v) for v in dest_pos],
                dest_pitch_deg=dest_pitch_deg,
                pitch_deg=G.pitch_of_gripper(),
                pitch_err_deg=float(abs(G.pitch_of_gripper() - dest_pitch_deg)),
                holding=bool(self._holding()),
                collision_steps=int(self.collision_steps - col0),
                **kw)

        self._vision_update()
        seat = self._seat_cube_est()
        if not self._holding() or seat[2] < 0.05:
            return finish("failed", "not_holding", slipped=False,
                          end_err_est_m=float(np.linalg.norm(seat - dest_pos)))

        # 1) lift to transit height (slip monitored)
        self._reset_integrator()
        pitch_start = np.radians(G.pitch_of_gripper())
        obs_h = self._obs_max_h()
        transit_z = float(np.clip(max(seat[2], obs_h + 0.105, 0.215), 0.215, 0.295))
        lift_goal = E.tip_pos().copy()
        lift_goal[2] = float(np.clip(lift_goal[2] + max(0.0, transit_z - seat[2]),
                                     0.20, 0.305))
        _, slipped = self._cl_servo_to(
            lift_goal, pitch_start, "carry", skill,
            max_steps=80, tol=0.015, gain_p=0.5, gain_o=0.65,
            max_dq=0.032, grip="hold", avoid=True, min_steps=6,
            check_slip=True, use_integral=False)
        if slipped:
            return finish("failed", "slip", slipped=True,
                          end_err_est_m=float(np.linalg.norm(
                              self._seat_cube_est() - dest_pos)))

        # 2) progress-gated arc transport toward the destination column
        pitch_dest = np.radians(dest_pitch_deg)
        tip0 = E.tip_pos().copy()
        dest_tip = E.grasp_tip(dest_pos, pitch_dest)
        dest_transit = dest_pos + (dest_tip - dest_pos)
        dest_transit[2] = float(np.clip(
            max(dest_transit[2], dest_tip[2] + (transit_z - dest_pos[2])),
            0.20, 0.305))
        dist = float(np.linalg.norm(dest_transit - tip0))
        du_nom = 1.0 / max(50, int(dist / 0.0036))
        ra, rb = float(np.linalg.norm(tip0[:2])), float(np.linalg.norm(dest_transit[:2]))
        tha, thb = float(np.arctan2(tip0[1], tip0[0])), float(np.arctan2(dest_transit[1], dest_transit[0]))
        dth = float((thb - tha + np.pi) % (2 * np.pi) - np.pi)
        u = 0.0
        empty = 0
        for t in range(min(220, max(timeout_steps - 260, 90))):
            s = u * u * (3.0 - 2.0 * u)
            r = (1.0 - s) * ra + s * rb
            th = tha + s * dth
            gz = min((1.0 - s) * tip0[2] + s * dest_transit[2]
                     + 0.022 * np.sin(np.pi * s), 0.320)
            goal = np.array([r * np.cos(th), r * np.sin(th), gz])
            pitch = (1.0 - s) * pitch_start + s * pitch_dest
            err = self._cl_step(goal, pitch, "carry", skill,
                                gain_p=0.55, gain_o=0.72, max_dq=0.036,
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
                u = min(1.0, u + 0.5 * du_nom)
            else:
                u = min(1.0, u + 0.18 * du_nom)
            if u >= 1.0 and err < 0.02:
                break

        # 3) terminal hover: constrained multi-start IK on the seat model
        q_now = E.DATA.qpos[:5].copy()
        q_sol, pred_err, pred_pe = solve_air_hover(
            dest_pos, dest_pitch_deg, q_now, E.DATA.qpos.copy())
        delta = np.zeros(AIRPLACE_ACT_DIM)
        if use_rl and self.airplace_policy is not None:
            obs = self._air_obs(dest_pos, dest_pitch_deg, pred_err, pred_pe)
            delta = self._query_rl(self.airplace_policy, obs, AIRPLACE_BOUNDS,
                                   self._air_rl_records)
            if np.any(np.abs(delta) > 1e-6):
                tgt = dest_pos + delta[:3]
                band = float(np.clip(PITCH_BAND + delta[3], 8.0, 14.5))
                q2, e2, p2 = solve_air_hover(tgt, dest_pitch_deg, q_sol,
                                             E.DATA.qpos.copy(), pitch_band=band,
                                             n_random=6)
                # accept only if the FK prediction for the ORIGINAL dest is not worse
                c2, pp2 = _fk_seat(q2, E.DATA.qpos.copy())
                err2 = float(np.linalg.norm(c2 - dest_pos))
                if err2 <= pred_err + 0.002 and abs(pp2 - dest_pitch_deg) <= 14.8:
                    q_sol, pred_err, pred_pe = q2, err2, abs(pp2 - dest_pitch_deg)
        slipped = self._drive_q_hold(q_sol, skill, "move_end_correct")

        # 4) PI-D pose lock on the FK tip target of the chosen joint solution
        if not slipped:
            _FK.qpos[:] = E.DATA.qpos[:]
            _FK.qpos[:5] = q_sol
            mujoco.mj_kinematics(E.MODEL, _FK)
            tip_goal = _FK.site("gripperframe").xpos.copy()
            _, pp = _fk_seat(q_sol, E.DATA.qpos.copy())
            self._reset_integrator()
            _, sl2 = self._cl_servo_to(
                tip_goal, np.radians(pp), "hold", skill,
                max_steps=30, tol=0.003, pitch_tol_deg=1.0,
                gain_p=0.5, gain_o=0.7, max_dq=0.015, grip="hold",
                avoid=False, min_steps=8, check_slip=True, use_integral=True)
            slipped = slipped or sl2
            # hover confirmation
            q_hold = E.DATA.qpos[:6].copy()
            for _ in range(12):
                dq = np.clip((q_hold - E.DATA.qpos[:6]) * 0.5, -0.02, 0.02)
                dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
                self.current_skill, self.current_stage = skill, "hold"
                self._execute(dq, "hold")

        seat = self._seat_cube_est()
        err = float(np.linalg.norm(seat - dest_pos))
        pitch_err = abs(G.pitch_of_gripper() - dest_pitch_deg)
        holding = bool(self._holding()) and E.DATA.qpos[5] >= -0.10 and not slipped
        ok = holding and err < 0.06 and pitch_err <= 15
        return finish("success" if ok else "failed",
                      None if ok else ("slip" if not holding else "end_miss"),
                      slipped=bool(not holding), end_err_est_m=err,
                      pred_err_m=float(pred_err), rl_delta=[float(v) for v in delta])

    # ------------------------------------------------------------ place_air
    def place_air(self, pose, hold_timeout_steps=300, takeaway_after=60,
                  timeout_steps=700):
        """Closed-loop handover: PI-D pose lock at the handover pose, stable
        hold, take-away detection from wrist vision + jaw proprioception,
        then release and retreat. takeaway_after emulates the receiver (as in
        the v0.7 protocol); detection itself uses only vision/proprioception."""
        t0, tw = self.step_count, time.time()
        skill = "place_air"
        pos = np.asarray(pose["pos"], float)
        pitch_deg = float(pose["pitch_deg"])
        pitch = np.radians(pitch_deg)
        goal = E.grasp_tip(pos, pitch)

        # 1) closed-loop move to handover pose
        self._reset_integrator()
        for t in range(170):
            err = self._cl_step(goal, pitch, "move_end", skill,
                                gain_p=0.55, gain_o=0.7, max_dq=0.04,
                                grip="hold", avoid=False, use_integral=True,
                                vision_every=3)
            if err < 0.004 and abs(G.pitch_of_gripper() - pitch_deg) < 2.0 and t > 12:
                break
        # refine with constrained IK if the servo stalls short of the pose
        if np.linalg.norm(goal - E.tip_pos()) > 0.012:
            q_sol, _, _ = solve_air_hover(pos, pitch_deg, E.DATA.qpos[:5].copy(),
                                         E.DATA.qpos.copy(), n_random=10)
            self._drive_q_hold(q_sol, skill, "move_end_correct", settle=15)
            for t in range(25):
                self._cl_step(goal, pitch, "move_end", skill, gain_p=0.5,
                              gain_o=0.7, max_dq=0.015, grip="hold",
                              avoid=False, use_integral=True, vision_every=3)
        self._vision_update()
        arrival_err = float(np.linalg.norm(goal - E.tip_pos()))

        # 2) hold and watch for take-away
        hold_pos = []
        taken = False
        take_hold = None
        q_hold = E.DATA.qpos[:5].copy()
        jaw_ref = float(E.DATA.qpos[5])
        seat_ref = self._seat_cube_est().copy()
        vis_ref = None
        vis_samples = []
        moved_count = 0
        for t in range(hold_timeout_steps):
            if takeaway_after is not None and t == takeaway_after:
                spec = {"pos": E.cube_pos().copy(),
                        "quat": E.DATA.qpos[9:13].copy(),
                        "sway_amp": 0.0, "sway_freq": 1.0,
                        "sway_phase": np.zeros(3)}
                take_hold = G.AirHold(spec)
                self.air_hold = take_hold
            if take_hold is not None:
                take_hold.spec["pos"] = take_hold.spec["pos"] + np.array([0.0012, 0.0, 0.0006])
            # pose lock (joint hold + PI-D toward goal)
            self._cl_step(goal, pitch, "hold", skill, gain_p=0.45, gain_o=0.65,
                          max_dq=0.012, grip="hold", avoid=False,
                          use_integral=True, vision_every=1)
            if take_hold is None:
                hold_pos.append(E.tip_pos().copy())
                if self.cube_est is not None:
                    vis_samples.append(np.asarray(self.cube_est, float))
                    if len(vis_samples) >= 3:
                        vis_ref = np.median(np.array(vis_samples[-8:]), axis=0)
                jaw_ref = 0.9 * jaw_ref + 0.1 * float(E.DATA.qpos[5])
                seat_ref = self._seat_cube_est().copy()
            else:
                moved = False
                if self.cube_est is not None:
                    ce = np.asarray(self.cube_est, float)
                    if np.linalg.norm(ce - pos) > 0.025:
                        moved = True
                    if vis_ref is not None and np.linalg.norm(ce - vis_ref) > 0.025:
                        moved = True
                # jaw proprioception: cube pulled out -> jaws close further
                if float(E.DATA.qpos[5]) < jaw_ref - 0.06:
                    moved = True
                moved_count = moved_count + 1 if moved else 0
                if moved_count >= 2:
                    taken = True
                    break
        hold_std = float(np.std(np.array(hold_pos), axis=0).mean()) if len(hold_pos) > 5 else 0.0

        # 3) release and retreat
        for t in range(30):
            dq = np.zeros(6)
            dq[:5] = np.clip((q_hold - E.DATA.qpos[:5]) * 0.4, -0.012, 0.012)
            dq[5] = 0.03 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
            if self.air_hold is not None:
                self.air_hold.apply()
            self.current_skill, self.current_stage = skill, "open"
            self._execute(dq, "open")
        tip_now = E.tip_pos().copy()
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        self._cl_servo_to(tip_now - R[:, 0] * 0.08, pitch, "retreat", skill,
                          max_steps=50, tol=0.015, gain_p=0.45, gain_o=0.35,
                          max_dq=0.025, grip="open", avoid=False, use_integral=False)
        if take_hold is not None:
            take_hold.release()
            self.air_hold = None
        ok = arrival_err < 0.06 and taken
        return self._result(skill, "success" if ok else "failed", t0, tw,
                            reason=None if ok else ("not_taken" if not taken else "arrival_miss"),
                            arrival_err_est_m=arrival_err, hold_std_m=hold_std,
                            taken=bool(taken), pitch_deg=G.pitch_of_gripper(),
                            pitch_err_deg=float(abs(G.pitch_of_gripper() - pitch_deg)))
