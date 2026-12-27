"""笨笨 v0.8 残差强化学习运行时（用户批准启动）。

骨干冻结：CerebellumV079（模仿 MLP + 视觉伺服 + 双目
对称 3cm 基线锁定 + 座位 1.4cm + Z 偏置 +0.5cm）原样
继承，权重不更新。残差策略（residual_rl_v08.py，
episodic KL-PPO）只输出有界小幅 Δa：

- grasp_air Δa=[切向偏移, z 偏移, pitch 偏移, 闭合速率
  偏移, 持物夹紧偏移]，界 [1.2cm,1.2cm,5.2°,0.02,0.02]。
  不含径向/座深方向——座位 1.4cm 按用户要求不动，
  残差只能靠对准质量改善座位落点，不能改座深参数。
  决策点：首次 advance 目标计算时（dwell 估计已融合），
  观测=低维估计状态。
- grasp_ground Δa=[抓取点 xy 偏移, 结束位姿 z 偏移,
  结束 pitch 偏移]，界 [1cm,1cm,2cm,6°]。xy 偏移作用于
  descend/close 阶段喂给骨干的 cube_est（等价目标偏移），
  骨干 MLP 本身冻结。
- 异形抓取 grasp_irregular：形状感知（v0.7.10）候选点+
  颚口方向伺服抓取，Δa=[候选 xy 修正, 颚口 yaw 修正]，
  观测含 10 维 shape_encoding。复合体物理场景
  scene_v08.xml（cube body 多 box geom 并集，随机
  L/T/bar/dumbbell/随机并集）。

残差为零时行为与 v0.7.9 一致（grasp_air/ground）。
训练/评估见 train_v08.py，指标 metrics_v0.8.json。
GitHub 不 push（等用户批准），采购不花钱。
"""
import copy
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v079 as SK9

AIR_OBS_DIM = 12
AIR_BOUNDS = [0.012, 0.012, 0.09, 0.02, 0.02]
GROUND_OBS_DIM = 10
GROUND_BOUNDS = [0.010, 0.010, 0.020, 0.10]
IRREG_OBS_DIM = 13
IRREG_BOUNDS = [0.010, 0.010, 0.25]


def air_obs(cb, cube0, pitch0):
    cube0 = np.asarray(cube0, float)
    tip = E.tip_pos()
    r = float(np.linalg.norm(cube0[:2]))
    th = float(np.arctan2(cube0[1], cube0[0]))
    vis = cb.vision
    return np.array([
        r - 0.28, np.sin(th), np.cos(th), cube0[2] - 0.19,
        pitch0, tip[2],
        cube0[0] - tip[0], cube0[1] - tip[1], cube0[2] - tip[2],
        1.0 if getattr(vis, "last_source", None) in
        ("stereo_only", "stereo_fused") else 0.0,
        float(getattr(vis, "fuse_w_mean", 0.5) or 0.5),
        1.0 if cb.dr is not None else 0.0])


def ground_obs(cb, end_pose):
    cube = cb._cube()
    r = float(np.linalg.norm(cube[:2]))
    th = float(np.arctan2(cube[1], cube[0]))
    ep = np.asarray(end_pose["pos"], float)
    return np.array([
        r - 0.28, np.sin(th), np.cos(th), cube[2],
        ep[0] - cube[0], ep[1] - cube[1], ep[2] - 0.17,
        np.radians(end_pose["pitch_deg"]) - 1.0,
        len(cb.obstacles) / 3.0,
        1.0 if cb.dr is not None else 0.0])


class CerebellumV08(SK9.CerebellumV079):
    # 残差注入点：训练时由 rollout 设置 (obs, delta) 回调或
    # 固定 delta；评估时设置 policy + deterministic。
    residual_air_policy = None
    residual_ground_policy = None
    residual_irreg_policy = None
    residual_rng = None
    residual_deterministic = True
    # 固定残差覆盖（消融/投机检查用）：dict skill->delta
    residual_fixed = None

    def _residual(self, skill, obs, policy):
        """返回 (delta, u, logp, obs)。无 policy 且无 fixed
        时 delta=0（骨干原行为）。"""
        if self.residual_fixed and skill in self.residual_fixed:
            return (np.asarray(self.residual_fixed[skill], float),
                    None, None, obs)
        if policy is None:
            return None, None, None, obs
        delta, u, logp = policy.act(
            obs, rng=self.residual_rng,
            deterministic=self.residual_deterministic)
        return delta, u, logp, obs

    # ------------------------------------------------ grasp_air
    def grasp_air(self, target=None, end_pose=None, air_cube=None,
                  timeout_steps=800):
        self._air_delta = None
        self._air_residual_info = None
        return super().grasp_air(target=target, end_pose=end_pose,
                                 air_cube=air_cube,
                                 timeout_steps=timeout_steps)

    def _air_pitch(self, cube0):
        p = super()._air_pitch(cube0)
        if getattr(self, "_air_delta", None) is not None:
            p = p + float(self._air_delta[2])
        return p

    def _air_goal(self, cube0, pitch0):
        if getattr(self, "_air_delta", None) is None:
            obs = air_obs(self, cube0, pitch0)
            delta, u, logp, _ = self._residual(
                "grasp_air", obs, self.residual_air_policy)
            self._air_delta = delta if delta is not None \
                else np.zeros(5)
            self._air_residual_info = {
                "obs": obs, "u": u, "logp": logp,
                "delta": self._air_delta.copy()}
            # 闭合速率/持物夹紧残差（实例级，不改类参数）
            self.AIR_CLOSE_RATE = float(np.clip(
                0.03 + self._air_delta[3], 0.008, 0.06))
            self.AIR_GRIP_HOLD = float(np.clip(
                0.03 + self._air_delta[4], 0.005, 0.06))
        goal = super()._air_goal(cube0, pitch0)
        cube0 = np.asarray(cube0, float)
        radial = cube0[:2] / max(np.linalg.norm(cube0[:2]), 1e-6)
        tang = np.array([-radial[1], radial[0], 0.0])
        return goal + tang * self._air_delta[0] \
            + np.array([0.0, 0.0, self._air_delta[1]])

    # ------------------------------------------------ grasp_ground
    def grasp_ground(self, target=None, end_pose=None,
                     timeout_steps=620):
        end_pose = end_pose or G.carry_ready_end_pose(
            self._cube()[:2])
        obs = ground_obs(self, end_pose)
        delta, u, logp, _ = self._residual(
            "grasp_ground", obs, self.residual_ground_policy)
        self._ground_delta = delta if delta is not None \
            else np.zeros(4)
        self._ground_residual_info = {
            "obs": obs, "u": u, "logp": logp,
            "delta": self._ground_delta.copy()}
        ep = {"pos": np.asarray(end_pose["pos"], float)
              + np.array([0.0, 0.0, self._ground_delta[2]]),
              "pitch_deg": float(end_pose["pitch_deg"]
                                 + np.degrees(self._ground_delta[3]))}
        self._ground_offset_active = True
        try:
            r = super().grasp_ground(target=target, end_pose=ep,
                                     timeout_steps=timeout_steps)
        finally:
            self._ground_offset_active = False
        # 终点误差按原 end_pose 口径重报（防残差改判据投机）
        cube = E.cube_pos()
        r = dict(r)
        r["end_err_true_m"] = float(np.linalg.norm(
            cube - np.asarray(end_pose["pos"], float)))
        r["holding_true"] = bool(cube[2] > 0.055)
        self.skill_calls[-1] = r
        return r

    def _vision_update(self):
        super()._vision_update()
        if getattr(self, "_ground_offset_active", False) \
                and self.cube_est is not None \
                and self.current_stage in ("descend", "close"):
            d = getattr(self, "_ground_delta", np.zeros(4))
            self.cube_est = np.asarray(self.cube_est, float) \
                + np.array([d[0], d[1], 0.0])


# ---------------------------------------------------- 异形复合体
IRREG_GEOMS = ["cube_geom", "cube_geom2", "cube_geom3",
               "cube_geom4"]


def set_irregular_mode(rects, height, mass=0.045):
    """复合体：rects=[(cx,cy,sx,sy)...] 局部足迹（m），
    写入 cube body 的 box geoms（scene_v08.xml 需含
    cube_geom2..4；scene_v073 下只有 cube_geom 时退化为
    单盒并集包围盒并返回 False）。"""
    import skills_v072 as SK2
    ok = all(E.MODEL.geom(n).id >= 0 for n in IRREG_GEOMS[1:])
    bid = E.MODEL.body("cube").id
    if not ok:
        xs = [cx - sx / 2 for cx, cy, sx, sy in rects] + \
             [cx + sx / 2 for cx, cy, sx, sy in rects]
        ys = [cy - sy / 2 for cx, cy, sx, sy in rects] + \
             [cy + sy / 2 for cx, cy, sx, sy in rects]
        half = np.array([(max(xs) - min(xs)) / 2,
                         (max(ys) - min(ys)) / 2, height / 2])
        SK2._set_geom_size(E.MODEL.geom("cube_geom").id, half)
        return False
    for i, name in enumerate(IRREG_GEOMS):
        gid = E.MODEL.geom(name).id
        if i < len(rects):
            cx, cy, sx, sy = rects[i]
            E.MODEL.geom_pos[gid] = [cx, cy, 0.0]
            SK2._set_geom_size(gid, np.array(
                [sx / 2, sy / 2, height / 2]))
        else:
            E.MODEL.geom_pos[gid] = [0, 0, 0]  # 藏在物体内部，埋地下会与地板面接触弹飞
            SK2._set_geom_size(gid, np.array([0.001] * 3))
            # 不关 contype：编译后改碰撞开关 mj_setConst 会报错；
            # 未用 geom 缩小藏在物体内部
        E.MODEL.geom_friction[gid] = [4.0, 0.1, 0.005]
        E.MODEL.geom_condim[gid] = 4
        E.MODEL.geom_solref[gid] = [0.004, 1.0]
        E.MODEL.geom_solimp[gid] = [0.95, 0.99, 0.001, 0.5, 2]
    E.MODEL.body_mass[bid] = mass
    E.MODEL.body_inertia[bid] = mass / 6.0 * np.array(
        [0.004, 0.004, 0.006])
    # 不能 mj_setConst：会按 geom 质量重算质心/惯量
    E.MODEL.body_ipos[bid] = [0, 0, 0]
    E.MODEL.body_iquat[bid] = [1, 0, 0, 0]
    return True


def ik_dq_frame(goal_tip, Rd, gain_p=0.5, gain_o=0.5,
                max_dq=0.04):
    """任意期望夹爪系 Rd 的 IK（异形颚口方向对齐用）。"""
    jacp = np.zeros((3, E.MODEL.nv))
    jacr = np.zeros((3, E.MODEL.nv))
    mujoco.mj_jacSite(E.MODEL, E.DATA, jacp, jacr,
                      E.MODEL.site("gripperframe").id)
    J = np.vstack([jacp[:, :5], 0.7 * jacr[:, :5]])
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    e_o = 0.5 * (np.cross(R[:, 0], Rd[:, 0])
                 + np.cross(R[:, 2], Rd[:, 2]))
    err = np.concatenate([gain_p * (np.asarray(goal_tip, float)
                                    - E.tip_pos()),
                          0.7 * gain_o * e_o])
    dq5 = J.T @ np.linalg.solve(J @ J.T + 0.0015 * np.eye(6), err)
    dq = np.zeros(6)
    dq[:5] = np.clip(dq5, -max_dq, max_dq)
    return dq


def jaw_frame(grasp_xy, jaw_yaw, pitch=np.radians(68)):
    """颚口轴（夹爪 z）对齐 jaw_yaw 的期望夹爪系。"""
    a = np.array([np.cos(jaw_yaw), np.sin(jaw_yaw), 0.0])
    fh = np.array([-np.sin(jaw_yaw), np.cos(jaw_yaw), 0.0])
    radial = np.asarray(grasp_xy, float)[:2]
    radial = radial / max(np.linalg.norm(radial), 1e-6)
    if fh[:2] @ radial < 0:
        fh = -fh
    f = np.cos(pitch) * fh + np.array([0, 0, -np.sin(pitch)])
    y = np.cross(a, f)
    y = y / np.linalg.norm(y)
    f = np.cross(y, a)
    return np.column_stack([f, y, a])


def reachable_candidate(shape_est):
    """足迹点云上按切向颚口重选抓取候选。返回 (gxy, jaw_yaw)。
    评分：内切 clearance（栅格距离变换近似用点云近邻密度
    代理太贵，改用候选到足迹边界的最小距离采样）- 切向
    局部宽度超颚口惩罚 - 离质心距离惩罚。"""
    from scipy import ndimage
    pts = np.asarray(shape_est["_pts"], float)
    cen = np.asarray(shape_est["centroid"], float)
    cell = 0.0015
    origin = pts.min(0) - cell
    ij = np.round((pts - origin) / cell).astype(int)
    grid = np.zeros((ij[:, 1].max() + 3, ij[:, 0].max() + 3), bool)
    grid[ij[:, 1] + 1, ij[:, 0] + 1] = True
    grid = ndimage.binary_fill_holes(
        ndimage.binary_closing(grid, structure=np.ones((3, 3))))
    clear = ndimage.distance_transform_edt(grid) * cell
    gv, gu = np.nonzero(grid)
    gpts = origin + np.column_stack([gu - 1, gv - 1]) * cell
    base = np.minimum(clear[gv, gu], 0.0195) \
        - 0.12 * np.linalg.norm(gpts - cen, axis=1)
    order = np.argsort(-base)
    picked = []
    for idx in order:
        if all(np.linalg.norm(gpts[idx] - gpts[j]) > 0.008
               for j in picked):
            picked.append(idx)
        if len(picked) >= 40:
            break
    best = None
    for idx in picked:
        cand = gpts[idx]
        jaw_yaw = float(np.arctan2(cand[1], cand[0]) + np.pi / 2)
        d = np.array([np.cos(jaw_yaw), np.sin(jaw_yaw)])
        p = np.array([-d[1], d[0]])
        rel = pts - cand
        local = np.abs(rel @ p) < 0.009
        if local.sum() < 10:
            continue
        along = rel[local] @ d
        width = float(np.percentile(along, 99)
                      - np.percentile(along, 1)) - 0.006
        score = base[idx] - 0.5 * max(0.0, width - 0.039) \
            - 0.3 * max(0.0, 0.010 - width)
        if best is None or score > best[0]:
            best = (score, cand, jaw_yaw, width)
    _, cand, jaw_yaw, width = best
    return cand, jaw_yaw


class CerebellumV08Irreg(CerebellumV08):
    def grasp_irregular(self, shape_est, height,
                        end_z=0.17, use_candidate=True):
        """异形地面抓取：形状候选点+颚口方向伺服，
        残差修正候选 xy/yaw。shape_est 为 v0.7.10 估计。"""
        import shape_perception_v0710 as SP
        t0, tw = self.step_count, time.time()
        enc = SP.shape_encoding(shape_est)
        cen = np.asarray(shape_est["centroid"], float)
        obs = np.concatenate([enc, [
            float(np.linalg.norm(cen)), np.sin(np.arctan2(
                cen[1], cen[0])),
            1.0 if shape_est["grasp_feasible"] else 0.0]])
        delta, u, logp, _ = self._residual(
            "grasp_irregular", obs, self.residual_irreg_policy)
        delta = delta if delta is not None else np.zeros(3)
        self._irreg_residual_info = {
            "obs": obs, "u": u, "logp": logp,
            "delta": delta.copy()}
        # SO-101 5DOF 在低位抓取姿态下颚口方向不可任意设定
        # （运动学 IK 实测：jaw_yaw 偏离切向 40° 时位置误差
        # 6.25cm 不可达）。故候选按「切向颚口」重选：颚口轴
        # = 候选点切向（骨干自然姿态），在足迹点云上找沿
        # 切向局部宽度可夹、内切 clearance 大的候选；残差
        # dyaw 只做 ±14° 小修正。形状感知 jaw_yaw 仍进观测。
        if use_candidate:
            gxy, jaw_yaw = reachable_candidate(shape_est)
            gxy = gxy + delta[:2]
            jaw_yaw = float(jaw_yaw + delta[2])
        else:  # 质心基线（消融对照）
            gxy = cen + delta[:2]
            jaw_yaw = float(np.arctan2(cen[1], cen[0])
                            + np.pi / 2 + delta[2])
        Rd = jaw_frame(gxy, jaw_yaw)
        local = np.array([-0.014, 0.0, 0.012])
        grasp3 = np.array([gxy[0], gxy[1], height / 2])
        goal = grasp3 - Rd @ local
        col0 = self.collision_steps

        def servo(goal_tip, grip, max_steps, tol, max_dq):
            for t in range(max_steps):
                dq = ik_dq_frame(goal_tip, Rd, gain_p=0.5,
                                 max_dq=max_dq)
                if grip == "open":
                    dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5],
                                    -0.08, 0.08)
                elif grip == "close":
                    dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                        else 0.0
                else:
                    dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                        else 0.0
                self.current_skill, self.current_stage = \
                    "grasp_irregular", grip
                self._execute(dq, "irreg_" + grip)
                if np.linalg.norm(goal_tip - E.tip_pos()) < tol \
                        and t > 10:
                    break

        servo(goal + np.array([0, 0, 0.11]), "open", 140, 0.02,
              0.05)
        servo(goal, "open", 150, 0.008, 0.035)
        servo(goal, "close", 70, 0.004, 0.015)
        lift_goal = goal + np.array([0, 0, end_z])
        servo(lift_goal, "hold", 130, 0.02, 0.04)
        obj = E.cube_pos()
        holding = bool(obj[2] > 0.08
                       and E.DATA.qpos[5] > 0.02)
        return self._result(
            "grasp_irregular",
            "success" if holding else "failed", t0, tw,
            holding=holding, obj_z_cm=float(obj[2] * 100),
            q5=float(E.DATA.qpos[5]),
            collision_steps=int(self.collision_steps - col0),
            grasp_xy=[float(v) for v in gxy],
            jaw_yaw_deg=float(np.degrees(jaw_yaw) % 180))


SKILL_SPECS_V08 = copy.deepcopy(SK9.SKILL_SPECS_V079)
SKILL_SPECS_V08["grasp_air"]["description"] += \
    "；v0.8 残差RL（KL-PPO，骨干冻结）"
SKILL_SPECS_V08["grasp_irregular"] = {
    "description": "异形物体地面抓取：形状感知候选+颚口方向"
                   "+残差修正",
    "parameters": {"type": "object", "properties": {},
                   "required": []},
    "preconditions": ["物体在桌面且已形状扫描"],
    "success_criteria": "物体被抓起持物（z>8cm）",
    "timeout_steps": 500,
    "returns": "status/holding/obj_z_cm/collision_steps"}
