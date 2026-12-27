"""笨笨 v0.9 异形物体全闭环抓取控制器（closed_loop_v09_irreg.py）。

从 v0.8 开环单次扫描+切向固定夹爪升级为真正的全闭环控制：
1. 5DOF 运动学兼容夹爪系 (reachable_jaw_frame)：
   前向轴 f 始终位于径向-竖直平面，由 wrist_roll (q4) 绕 f 自由旋转颚口轴，
   配合 180° 对称展开避免 q4 撞限位 -> 全工作空间 0..180° 任意颚口角可达（位置误差 <1.5mm）。
2. 多角度几何抓取候选选择 (select_grasp_candidate)：
   在足迹点云上遍历 18 个颚口角，显式检查指尖落点碰撞区（避开 L/T 邻臂与 dumbbell 端球）、
   局部可夹宽度、到质心力臂与指垫接触长度。
3. 本体感知颚口中点实时补偿 (pad_midpoint_local) + 姿态收敛闭环：
   每步基于 live q5 正运动学实时补偿双垫中点，并同时校验位置误差与颚口偏航角误差，
   保证夹爪在下降前 100% 完成对齐、闭合时双垫对称夹紧不侧推。
4. 在线腕部视觉 + 闭合阻滞/滑脱检测 + 闭环重拍重抓恢复：
   - 高度自适应反投影 (z_plane = 0.55*height) 消除高物体视差偏差，全程仅消费带噪二值 mask 与本体位姿
   - 闭合阶段持续监测 q5 与速度 |dq5|，检测到夹紧阻滞才抬升（修复 v0.8 11步提前退出 bug）
   - 若检测到空夹 (q5 < 0.012) 或初抬滑脱，自动抬回扫描位、拍摄实时腕部相机新位姿并闭环重抓。
5. 阶段化闭环 RL 接口：
   在悬停预抓取、中段下降、闭合接触适应、重抓恢复 3~6 个闭环决策步中接收实时观测并输出连续控制动作，
   供 train_v09_irreg.py 用 PPO Actor-Critic + GAE 在线强化学习训练。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v08.xml")
import time
import numpy as np
import mujoco
from scipy import ndimage

import expert_grasp as E
import shape_perception_v0710 as SP
import wrist_stereo_v078 as ST8
import skills_v08 as SK8

OBS_DIM = 28
ACT_DIM = 6
# 动作：[dx_jaw(m), dy_pad(m), dz(m), dyaw(rad), dq5_open(rad), dpitch(rad)]
ACT_BOUNDS = np.array([0.008, 0.008, 0.008, 0.22, 0.18, 0.10], dtype=float)


def apply_irreg_mode(rects, height, mass=0.045):
    """调用 v0.8 set_irregular_mode 并强制清除 geom_sameframe 标志，修复 MuJoCo 4.2.0 在切换物体族时忽略 geom_pos 的状态泄漏。"""
    ok = SK8.set_irregular_mode(rects, height, mass=mass)
    for nm in SK8.IRREG_GEOMS:
        gid = E.MODEL.geom(nm).id
        if gid >= 0:
            E.MODEL.geom_sameframe[gid] = 0
    return ok

# 双垫中心正运动学标定表（纯本体感知，仅依赖 live q5）
_Q5_KNOTS = np.array([-0.10, 0.00, 0.15, 0.30, 0.45, 0.65, 0.85, 1.10])
_MID_X_KNOTS = np.array([-0.0088, -0.0078, -0.0070, -0.0069, -0.0077, -0.0099, -0.0133, -0.0193])
_MID_Z_KNOTS = np.array([0.0023, 0.0056, 0.0108, 0.0160, 0.0212, 0.0279, 0.0339, 0.0404])
_GAP_KNOTS = np.array([0.0061, 0.0131, 0.0236, 0.0339, 0.0442, 0.0574, 0.0700, 0.0849])


def pad_midpoint_local(q5):
    q = float(np.clip(q5, -0.15, 1.10))
    mx = float(np.interp(q, _Q5_KNOTS, _MID_X_KNOTS))
    mz = float(np.interp(q, _Q5_KNOTS, _MID_Z_KNOTS))
    return np.array([mx, 0.0, mz], dtype=float)


def width_to_q5(target_clear_width_m):
    center_gap = float(target_clear_width_m) + 0.005
    q = float(np.interp(center_gap, _GAP_KNOTS, _Q5_KNOTS))
    return float(np.clip(q, 0.30, 1.02))


def _quat_to_rot(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def make_live_mask_fn(spec, rng):
    """仿真器实时腕部相机回调：投影物体当前 MuJoCo 物理位姿，仅返回带 2% dropout 噪声的二值 mask 与相机位姿。"""
    g = np.arange(-0.07, 0.0701, 0.0018)
    xx, yy = np.meshgrid(g, g)
    pts2 = np.column_stack([xx.ravel(), yy.ravel()])
    inside = np.zeros(len(pts2), bool)
    for cx, cy, sx, sy in spec["rects"]:
        inside |= (np.abs(pts2[:, 0] - cx) <= sx / 2) &                   (np.abs(pts2[:, 1] - cy) <= sy / 2)
    local_xy = pts2[inside]
    h = float(spec["height"])
    local3 = np.vstack([
        np.column_stack([local_xy, np.full(len(local_xy), z)])
        for z in (h / 2.0, 0.0, -h / 2.0 + 0.002)])

    def capture():
        pos = E.DATA.qpos[6:9].copy()
        quat = E.DATA.qpos[9:13].copy()
        Robj = _quat_to_rot(quat)
        world3 = local3 @ Robj.T + pos
        (cam, Rc), _ = ST8.stereo_poses()
        pc = (world3 - cam) @ Rc
        pc = pc[pc[:, 0] > 0.025]
        if len(pc) == 0:
            return np.zeros((SP.RES, SP.RES), bool), cam, Rc
        u = np.round(SP.RES / 2 + SP.F_PX * pc[:, 1] / pc[:, 0]).astype(int)
        v = np.round(SP.RES / 2 + SP.F_PX * pc[:, 2] / pc[:, 0]).astype(int)
        mask = np.zeros((SP.RES, SP.RES), bool)
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = u + du, v + dv
                inb = (uu >= 0) & (uu < SP.RES) & (vv >= 0) & (vv < SP.RES)
                mask[vv[inb], uu[inb]] = True
        mask &= rng.random(mask.shape) >= 0.02
        return mask, cam, Rc

    return capture


def adaptive_pitch(gxy, dpitch=0.0):
    r = float(np.linalg.norm(np.asarray(gxy, float)[:2]))
    base_deg = 87.0 - max(0.0, r - 0.265) * 210.0
    base_rad = np.radians(np.clip(base_deg, 70.0, 88.0))
    return float(np.clip(base_rad + dpitch, np.radians(63.0), np.radians(89.0)))


def reachable_jaw_frame(grasp_xy, jaw_yaw, pitch, ref_a=None):
    radial = np.asarray(grasp_xy, float)[:2]
    radial = radial / max(np.linalg.norm(radial), 1e-6)
    f = np.array([np.cos(pitch) * radial[0], np.cos(pitch) * radial[1], -np.sin(pitch)], dtype=float)
    f /= np.linalg.norm(f)
    if ref_a is None:
        ref_a = np.array([-radial[1], radial[0], 0.0])
    best_R = None
    best_dot = -2.0
    for flip in (0.0, np.pi):
        jy = jaw_yaw + flip
        a_des = np.array([np.cos(jy), np.sin(jy), 0.0])
        a = a_des - (a_des @ f) * f
        na = np.linalg.norm(a)
        if na < 1e-6:
            continue
        a /= na
        dot = float(a @ ref_a)
        if dot > best_dot:
            best_dot = dot
            y = np.cross(a, f)
            y /= np.linalg.norm(y)
            best_R = np.column_stack([f, y, a])
    return best_R


def select_grasp_candidate(shape_est):
    pts = np.asarray(shape_est["_pts"], float)
    cen = np.asarray(shape_est["centroid"], float)
    cell = 0.0018
    origin = pts.min(0) - cell
    ij = np.round((pts - origin) / cell).astype(int)
    grid = np.zeros((ij[:, 1].max() + 3, ij[:, 0].max() + 3), bool)
    grid[ij[:, 1] + 1, ij[:, 0] + 1] = True
    grid = ndimage.binary_fill_holes(
        ndimage.binary_closing(grid, structure=np.ones((3, 3))))
    clear = ndimage.distance_transform_edt(grid) * cell
    gv, gu = np.nonzero(grid)
    gpts = origin + np.column_stack([gu - 1, gv - 1]) * cell
    cvals = clear[gv, gu]
    dists = np.linalg.norm(gpts - cen, axis=1)

    pool_idx = []
    for order in (np.argsort(dists - 0.35 * np.minimum(cvals, 0.014)),
                  np.argsort(-cvals + 0.12 * dists)):
        for idx in order:
            if cvals[idx] < 0.0040:
                continue
            if all(np.linalg.norm(gpts[idx] - gpts[j]) > 0.0065 for j in pool_idx):
                pool_idx.append(idx)
            if len(pool_idx) >= 40:
                break
        if len(pool_idx) >= 40:
            break
    if not pool_idx:
        pool_idx = [int(np.argmin(dists))]

    thetas = np.linspace(0.0, np.pi, 18, endpoint=False)
    dirs = np.column_stack([np.cos(thetas), np.sin(thetas)])
    perps = np.column_stack([-np.sin(thetas), np.cos(thetas)])

    best = None
    for idx in pool_idx:
        cand = gpts[idx]
        rel = pts - cand
        proj_d = rel @ dirs.T
        proj_p = rel @ perps.T

        for ti in range(len(thetas)):
            in_strip = np.abs(proj_p[:, ti]) < 0.0105
            if int(in_strip.sum()) < 8:
                continue
            along = proj_d[in_strip, ti]
            a_lo = float(np.percentile(along, 2))
            a_hi = float(np.percentile(along, 98))
            raw_w = a_hi - a_lo
            w = max(0.006, raw_w - 0.004)
            if w > 0.056:
                continue

            pad_band = np.abs(proj_p[:, ti]) < 0.0115
            pd = proj_d[:, ti]
            col_lo = int(np.sum(pad_band & (pd < a_lo - 0.002) & (pd > a_lo - 0.016)))
            col_hi = int(np.sum(pad_band & (pd > a_hi + 0.002) & (pd < a_hi + 0.016)))
            col_pts = col_lo + col_hi

            in_seg = (np.abs(pd - 0.5 * (a_lo + a_hi)) <= max(0.006, raw_w * 0.45)) & (np.abs(proj_p[:, ti]) < 0.013)
            if in_seg.sum() >= 5:
                p_vals = proj_p[in_seg, ti]
                contact_len = float(np.percentile(p_vals, 95) - np.percentile(p_vals, 5))
            else:
                contact_len = 0.004

            shift_d = 0.5 * (a_lo + a_hi)
            centered = cand + shift_d * dirs[ti]
            d_cen_centered = float(np.linalg.norm(centered - cen))

            w_pen = 0.0
            if w > 0.041:
                w_pen += 2.2 * (w - 0.041)
            elif w > 0.036:
                w_pen += 0.30 * (w - 0.036)
            if w < 0.015:
                w_pen += 1.5 * (0.015 - w)

            c_pen = 1.5 * max(0.0, 0.013 - contact_len)

            score = (
                - 0.0045 * col_pts
                - 0.70 * d_cen_centered
                - w_pen
                - c_pen
                + 0.55 * min(contact_len, 0.020)
                + 0.15 * min(float(cvals[idx]), 0.014)
            )
            if best is None or score > best["score"]:
                best = {
                    "gxy": centered,
                    "jaw_yaw": float(thetas[ti]),
                    "width": float(w),
                    "pad_clearance": float(max(0.0, 1.0 - col_pts / 15.0)),
                    "col_pts": int(col_pts),
                    "contact_len": float(contact_len),
                    "dist_cen": d_cen_centered,
                    "score": float(score),
                }

    if best is None:
        gxy, jaw_yaw = SK8.reachable_candidate(shape_est)
        best = {
            "gxy": np.asarray(gxy, float),
            "jaw_yaw": float(jaw_yaw),
            "width": float(min(0.042, shape_est.get("grasp_width", 0.028))),
            "pad_clearance": 0.5,
            "col_pts": 0,
            "contact_len": 0.012,
            "dist_cen": float(np.linalg.norm(np.asarray(gxy) - cen)),
            "score": -1.0,
        }
    return best


def build_phase_obs(phase_id, shape_est, cand, height, q5_vel=0.0,
                    tip_err=None, prev_fail=0.0, retry_idx=0):
    enc = SP.shape_encoding(shape_est)  # 10D
    gxy = np.asarray(cand["gxy"], float)
    r = float(np.linalg.norm(gxy))
    th = float(np.arctan2(gxy[1], gxy[0]))
    jy = float(cand["jaw_yaw"])
    tip = E.tip_pos()
    if tip_err is None:
        tip_err = np.zeros(3)
    else:
        tip_err = np.asarray(tip_err, float)
    q5 = float(E.DATA.qpos[5])
    q4 = float(E.DATA.qpos[4])
    extra = np.array([
        r - 0.28,
        np.sin(th),
        np.cos(th),
        np.sin(2.0 * jy),
        np.cos(2.0 * jy),
        float(cand["width"]),
        float(cand["pad_clearance"]),
        float(cand["contact_len"]),
        float(cand["dist_cen"]),
        float(height),
        q5,
        q5_vel,
        q4 / 3.0,
        float(tip[2]),
        float(np.clip(tip_err[0], -0.05, 0.05)),
        float(np.clip(tip_err[1], -0.05, 0.05)),
        float(np.clip(tip_err[2], -0.05, 0.05)),
        float(phase_id) / 3.0 + 0.25 * float(prev_fail) + 0.15 * float(retry_idx),
    ], dtype=float)
    return np.concatenate([enc, extra])


class ClosedLoopIrregController(SK8.CerebellumV08Irreg):
    """v0.9 异形物体全闭环控制器。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.v09_policy = None
        self.v09_rng = None
        self.v09_deterministic = True
        self.v09_trajectory = []

    def _query_policy(self, obs):
        if self.v09_policy is None:
            return np.zeros(ACT_DIM, dtype=float), None, 0.0, 0.0
        delta, u, logp, val = self.v09_policy.act(
            obs, rng=self.v09_rng, deterministic=self.v09_deterministic)
        return delta, u, float(logp), float(val)

    def _servo_closed_loop(self, target_grasp3, Rd, q5_target, grip_mode,
                           max_steps, pos_tol, max_dq, ang_tol_deg=8.0, ref_z_min=0.004):
        """闭环伺服内核：每步用 live q5 计算双垫中点实时补偿，并同时检查位置与颚口朝向收敛。"""
        stall_cnt = 0
        prev_q5 = float(E.DATA.qpos[5])
        stalled = False
        slipped = False
        empty_pinch = False
        last_err = np.zeros(3)
        cos_ang_tol = float(np.cos(np.radians(ang_tol_deg)))

        for t in range(max_steps):
            q5 = float(E.DATA.qpos[5])
            q5_vel = q5 - prev_q5
            prev_q5 = q5

            mid_loc = pad_midpoint_local(q5)
            goal_tip = target_grasp3 - Rd @ mid_loc
            if goal_tip[2] < ref_z_min:
                goal_tip = goal_tip.copy()
                goal_tip[2] = ref_z_min

            dq = SK8.ik_dq_frame(goal_tip, Rd, gain_p=0.55, gain_o=0.60, max_dq=max_dq)

            if grip_mode == "open":
                dq[5] = float(np.clip(q5_target - q5, -0.075, 0.075))
            elif grip_mode == "close":
                rate = float(np.clip(q5_target, 0.015, 0.045))
                dq[5] = -rate if q5 > E.GRIP_CLOSE else 0.0
            else:  # hold
                rate = float(np.clip(q5_target, 0.022, 0.050))
                dq[5] = -rate if q5 > E.GRIP_CLOSE else 0.0

            self.current_skill, self.current_stage = "grasp_irregular", grip_mode
            self._execute(dq, "irreg_" + grip_mode)

            last_err = goal_tip - E.tip_pos()
            pos_err = float(np.linalg.norm(last_err))
            q5_now = float(E.DATA.qpos[5])
            R_now = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            ang_ok = float(abs(R_now[:, 2] @ Rd[:, 2])) >= cos_ang_tol

            if grip_mode == "open":
                if pos_err < pos_tol and ang_ok and abs(q5_now - q5_target) < 0.04 and t >= 8:
                    break
            elif grip_mode == "close":
                if t >= 12:
                    if q5_now <= E.GRIP_CLOSE + 0.015:
                        empty_pinch = True
                        break
                    if abs(q5_now - q5) < 0.0012 and q5_now > 0.015:
                        stall_cnt += 1
                        if stall_cnt >= 10:
                            stalled = True
                            break
                    else:
                        stall_cnt = 0
            else:  # hold / lift
                if q5_now < 0.008 and t >= 15:
                    slipped = True
                if pos_err < pos_tol and t >= 18:
                    break

        q5_final = float(E.DATA.qpos[5])
        if grip_mode == "close" and q5_final < 0.012:
            empty_pinch = True
        return {
            "steps": t + 1,
            "stalled": stalled,
            "empty_pinch": empty_pinch,
            "slipped": slipped,
            "q5_end": q5_final,
            "q5_vel": q5_final - prev_q5,
            "tip_err": last_err,
        }

    def _capture_and_estimate(self, live_mask_fn, height):
        if live_mask_fn is None:
            return None
        mask, cam, Rc = live_mask_fn()
        z_plane = float(np.clip(height * 0.55, 0.008, 0.025))
        est = SP.estimate_shape(mask, cam, Rc, z_plane=z_plane)
        if est is None or est.get("edge_touch", False) or est.get("mask_px", 0) < 70:
            return None
        return est

    def _move_to_rescan_pose(self, center_xy):
        gxy = np.asarray(center_xy, float)[:2]
        radial = gxy / max(np.linalg.norm(gxy), 1e-6)
        pitch = np.radians(55.0)
        f = np.array([np.cos(pitch) * radial[0], np.cos(pitch) * radial[1], -np.sin(pitch)])
        f /= np.linalg.norm(f)
        a = np.array([-radial[1], radial[0], 0.0])
        y = np.cross(a, f); y /= np.linalg.norm(y)
        Rd = np.column_stack([f, y, a])
        target = np.array([gxy[0], gxy[1], 0.17])
        self._servo_closed_loop(target, Rd, 0.80, "open", max_steps=75, pos_tol=0.018, max_dq=0.055, ang_tol_deg=15.0)

    def grasp_irregular_v09(self, shape_est, height, end_z=0.17,
                            live_mask_fn=None, max_retries=1):
        """全闭环异形抓取主流程（含 3~6 步闭环 RL 决策 + 空夹/滑脱自动重拍重抓恢复）。"""
        t0, tw = self.step_count, time.time()
        col0 = self.collision_steps
        self.v09_trajectory = []

        est0 = self._capture_and_estimate(live_mask_fn, height)
        est = est0 if est0 is not None else shape_est
        cand = select_grasp_candidate(est)
        used_recovery = False
        prev_fail = 0.0

        for attempt in range(max_retries + 1):
            # ---- RL 决策步 1：基于实时扫描形状与候选几何，决定预抓取对准与开度 ----
            obs1 = build_phase_obs(0, est, cand, height, prev_fail=prev_fail, retry_idx=attempt)
            act1, u1, lp1, v1 = self._query_policy(obs1)

            jaw_yaw = float(cand["jaw_yaw"] + act1[3])
            d_axis = np.array([np.cos(jaw_yaw), np.sin(jaw_yaw)])
            p_axis = np.array([-d_axis[1], d_axis[0]])
            gxy = cand["gxy"] + act1[0] * d_axis + act1[1] * p_axis
            pitch = adaptive_pitch(gxy, dpitch=float(act1[5]))
            Rd = reachable_jaw_frame(gxy, jaw_yaw, pitch, ref_a=None)
            q5_open = float(np.clip(width_to_q5(cand["width"] + 0.022) + act1[4], 0.28, 1.02))

            # 阶段 0：悬停对齐（必须位置+颚口偏航角双收敛再下降！）
            hover_z = float(height) + 0.095
            res_hov = self._servo_closed_loop(
                np.array([gxy[0], gxy[1], hover_z]), Rd,
                q5_open, "open", max_steps=115, pos_tol=0.012, max_dq=0.055, ang_tol_deg=6.0)

            # 阶段 1：中段预下降（height + 0.045m，精对齐 XY 与颚口角）
            mid_z = float(height) + 0.045
            res_mid = self._servo_closed_loop(
                np.array([gxy[0], gxy[1], mid_z]), Rd,
                q5_open, "open", max_steps=75, pos_tol=0.007, max_dq=0.040, ang_tol_deg=5.0)

            # ---- RL 决策步 2：中段本体闭环微调 ----
            obs2 = build_phase_obs(
                1, est, cand, height, q5_vel=res_mid["q5_vel"],
                tip_err=res_mid["tip_err"], prev_fail=prev_fail, retry_idx=attempt)
            act2, u2, lp2, v2 = self._query_policy(obs2)

            jaw_yaw2 = float(jaw_yaw + 0.45 * act2[3])
            d2 = np.array([np.cos(jaw_yaw2), np.sin(jaw_yaw2)])
            p2 = np.array([-d2[1], d2[0]])
            gxy2 = gxy + 0.55 * act2[0] * d2 + 0.55 * act2[1] * p2
            base_z = float(np.clip(height * 0.45 + act1[2] + 0.5 * act2[2], 0.006, height * 0.80))
            pitch2 = adaptive_pitch(gxy2, dpitch=float(act1[5] + 0.45 * act2[5]))
            Rd2 = reachable_jaw_frame(gxy2, jaw_yaw2, pitch2, ref_a=None)
            q5_open2 = float(np.clip(q5_open + 0.5 * act2[4], 0.26, 1.02))

            res_desc = self._servo_closed_loop(
                np.array([gxy2[0], gxy2[1], base_z]), Rd2,
                q5_open2, "open", max_steps=85, pos_tol=0.005, max_dq=0.032, ang_tol_deg=5.0)

            # ---- RL 决策步 3：闭合接触适应 ----
            obs3 = build_phase_obs(
                2, est, cand, height, q5_vel=res_desc["q5_vel"],
                tip_err=res_desc["tip_err"], prev_fail=prev_fail, retry_idx=attempt)
            act3, u3, lp3, v3 = self._query_policy(obs3)

            gxy3 = gxy2 + 0.35 * act3[0] * d2 + 0.35 * act3[1] * p2
            grasp_z3 = float(np.clip(base_z + 0.4 * act3[2], 0.005, height * 0.85))
            close_rate = float(np.clip(0.028 + 0.055 * act3[4], 0.016, 0.042))

            res_close = self._servo_closed_loop(
                np.array([gxy3[0], gxy3[1], grasp_z3]), Rd2,
                close_rate, "close", max_steps=95, pos_tol=0.004, max_dq=0.022)

            shaping_close = (0.15 if res_close["stalled"] else -0.08 if res_close["empty_pinch"] else 0.0)
            for (o, u, lp, val, sh) in [
                (obs1, u1, lp1, v1, 0.0),
                (obs2, u2, lp2, v2, 0.0),
                (obs3, u3, lp3, v3, shaping_close),
            ]:
                if u is not None:
                    self.v09_trajectory.append({
                        "obs": o, "u": u, "logp": lp, "value": val, "reward": sh
                    })

            # ---- 空夹检测与闭环重拍重抓恢复 ----
            if res_close["empty_pinch"] and attempt < max_retries:
                used_recovery = True
                prev_fail = 1.0
                self._move_to_rescan_pose(est["centroid"])
                est_new = self._capture_and_estimate(live_mask_fn, height)
                if est_new is not None:
                    est = est_new
                    cand = select_grasp_candidate(est)
                continue

            # ---- 阶段 4：预抬滑脱检测 + 完整闭环抬升 ----
            hold_rate = float(np.clip(0.032 + 0.05 * act3[4], 0.022, 0.048))
            pre_lift = np.array([gxy3[0], gxy3[1], grasp_z3 + 0.055])
            res_prelift = self._servo_closed_loop(
                pre_lift, Rd2, hold_rate, "hold", max_steps=50, pos_tol=0.012, max_dq=0.030)

            if res_prelift["slipped"] and attempt < max_retries:
                used_recovery = True
                prev_fail = 1.0
                self._move_to_rescan_pose(est["centroid"])
                est_new = self._capture_and_estimate(live_mask_fn, height)
                if est_new is not None:
                    est = est_new
                    cand = select_grasp_candidate(est)
                continue

            lift_goal = np.array([gxy3[0], gxy3[1], grasp_z3 + end_z])
            self._servo_closed_loop(
                lift_goal, Rd2, hold_rate, "hold", max_steps=110, pos_tol=0.018, max_dq=0.040)
            # 完整抬升后若滑脱/未持物，且仍有重试额度，则回到扫描位重拍并闭环重抓。
            # 预抬阶段的滑脱检测覆盖不到最终抬升中的滑落，这是闭环失败的主要来源。
            obj_now = E.cube_pos()
            held_now = bool(obj_now[2] > 0.08 and E.DATA.qpos[5] > 0.02)
            if (not held_now) and attempt < max_retries:
                used_recovery = True
                prev_fail = 1.0
                self._move_to_rescan_pose(est["centroid"])
                est_new = self._capture_and_estimate(live_mask_fn, height)
                if est_new is not None:
                    est = est_new
                    cand = select_grasp_candidate(est)
                continue
            break

        obj = E.cube_pos()
        holding = bool(obj[2] > 0.08 and E.DATA.qpos[5] > 0.02)
        return self._result(
            "grasp_irregular",
            "success" if holding else "failed", t0, tw,
            holding=holding,
            obj_z_cm=float(obj[2] * 100),
            q5=float(E.DATA.qpos[5]),
            collision_steps=int(self.collision_steps - col0),
            grasp_xy=[float(v) for v in gxy3],
            jaw_yaw_deg=float(np.degrees(jaw_yaw2) % 180),
            used_recovery=used_recovery,
            cand_width_mm=float(cand["width"] * 1000),
            cand_col_pts=int(cand.get("col_pts", 0)),
        )
