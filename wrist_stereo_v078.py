"""笨笨 v0.7.8 双目腕部相机返工：对称居中挂载 + 小基线。

用户审查 v0.7.7 静态图指出三硬伤（2026-12-26）：
1. 左右目严重不对称：左目在夹爪中心线 z=0 被黄色夹爪底座
   挡下半屏，右目单边外挪 6cm 飘在空处；
2. 6cm 基线近距共同视野差：悬停左目看不到方块、闭合右目
   方块被切、搬运右目方块出画——这是门控回退单目的真因；
3. 验证漏检夹爪本体遮挡（只查大臂/底座 0 像素不够）。

返工：双目相对夹爪中心轴对称居中，各偏 ±b/2（左目 local
z=+b/2、右目 z=-b/2，r=-z 轴），基线缩到 2-3.5cm 扫描选优，
中心位置/光轴倾角一并扫描（scan_mount_v078.py）避开夹爪
底座遮挡。光轴平行（标准双目校正几何，视差即深度；内倾
会让左右目单目几何不对称且近距共同视野收益已被小基线
覆盖，故不用）。座位参数 1.4cm 保持不动（用户确认）。

测距/门控/回退口径同 v0.7.7：左右 mask 质心三角化，触边
或左右面积比 <0.65 判失效回退单目 v4（左目），双目仅空中
模式启用。真机：横杆支架居中、两相机对称安装，基线见
skills_v078 定版值；采购等用户确认，不下单。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np

import expert_grasp as E
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4
import wrist_stereo_v077 as ST7

# 定版挂载（scan_mount_v078 + quick grasp 对比后定，见
# metrics_v0.7.8.json）：中心 local cm、倾角 deg、基线 m
CENTER_LOCAL = np.array([-0.100, -0.080, 0.000])
TILT_DEG = 34.0
BASELINE_M = 0.030
# 双目估计分辨率：真机双目模组 720p 级，合成 96px 时小基线
# 视差仅 5-11px 量化主导误差（z MAE 3.3cm）；192px + bbox
# 中心特征 z MAE 0.93cm（diag_stereo_res_v078.py）。左目
# 降采样到 96px 供单目 v4 回退（同传感器）。
STEREO_RES = 192
# bbox 剪影中心视差校正（96px 坐标，validate 标定：
# 未校正 z 偏差 +0.79cm，校正后 ~0、z MAE 1.22->1.05cm）
DISP_BIAS_PX = -0.25


def eye_locals(center=CENTER_LOCAL, baseline=BASELINE_M):
    """左右目 local 坐标：对称 ±b/2（左 +z、右 -z）。"""
    left = np.asarray(center, dtype=float) + [0, 0, baseline / 2]
    right = np.asarray(center, dtype=float) + [0, 0, -baseline / 2]
    return left, right


def _rc(tilt_deg):
    Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tilt = np.radians(tilt_deg)
    f = Rg @ np.array([np.cos(tilt), np.sin(tilt), 0.0])
    f = f / np.linalg.norm(f)
    r0 = -Rg[:, 2]
    d = np.cross(f, r0)
    d = d / np.linalg.norm(d)
    r = np.cross(d, f)
    return Rg, np.column_stack([f, r, d])


def stereo_poses(center=CENTER_LOCAL, tilt_deg=TILT_DEG,
                 baseline=BASELINE_M):
    """左右目世界位姿（对称居中、光轴平行）。"""
    Rg, Rc = _rc(tilt_deg)
    tip = E.tip_pos()
    left_local, right_local = eye_locals(center, baseline)
    return (tip + Rg @ left_local, Rc), \
        (tip + Rg @ right_local, Rc.copy())


class _cam_ctx:
    """临时把单目几何切到左目（渲染/估计共用同一几何）。"""

    def __init__(self, center=CENTER_LOCAL, tilt_deg=TILT_DEG,
                 baseline=BASELINE_M):
        self.left_local, _ = eye_locals(center, baseline)
        self.tilt_deg = tilt_deg

    def __enter__(self):
        self.old_local = W3.CAM_LOCAL_V3.copy()
        self.old_tilt = W3.EXTRA_TILT_DEG
        W3.CAM_LOCAL_V3 = self.left_local.copy()
        W3.EXTRA_TILT_DEG = self.tilt_deg
        return self

    def __exit__(self, *a):
        W3.CAM_LOCAL_V3 = self.old_local
        W3.EXTRA_TILT_DEG = self.old_tilt


def _cube_uv_info(img):
    """bbox 中心特征（抗遮挡质心偏差，diag 实测优于质心）；
    返回 96px 坐标系 uv。边缘裕量按分辨率等比（2px@192）。"""
    res = img.shape[0]
    m = W3._mask(img, "cube")
    n = int(m.sum())
    if n < 6 * (res // 96) ** 2:
        return None, n, "missing"
    vs, us = np.nonzero(m)
    margin = res // 96
    if us.min() <= margin or us.max() >= res - 1 - margin \
            or vs.min() <= margin or vs.max() >= res - 1 - margin:
        return None, n, "edge"
    uv = np.array([(us.min() + us.max()) / 2,
                   (vs.min() + vs.max()) / 2]) * (96 / res)
    return uv, n, "ok"


def _render_res(cam, Rc, target_zone, obstacles, rng,
                res=STEREO_RES):
    old_img, old_f = W3.IMG, W3.F_PX
    W3.IMG = res
    W3.F_PX = old_f * res / old_img
    try:
        return ST7._render_from(cam, Rc, target_zone, obstacles,
                                rng)
    finally:
        W3.IMG, W3.F_PX = old_img, old_f


def _downsample96(img):
    if img.shape[0] == 96:
        return img
    k = img.shape[0] // 96
    return img.reshape(96, k, 96, k, 3).mean(axis=(1, 3)) \
        .astype(np.uint8)


def estimate_stereo(img_l, img_r, center=CENTER_LOCAL,
                    tilt_deg=TILT_DEG, baseline=BASELINE_M,
                    rng=None, noise_px=0.175, calib=None,
                    max_bbox_w=45):
    """双目三角化方块三维点；失效返回 (None, info)，
    info['gate'] in missing/edge/ratio/ok。"""
    rng = rng or np.random.default_rng()
    (cam_l, Rc), (cam_r, _) = stereo_poses(center, tilt_deg,
                                           baseline)
    uv_l, n_l, g_l = _cube_uv_info(img_l)
    uv_r, n_r, g_r = _cube_uv_info(img_r)
    info = {"n_l": n_l, "n_r": n_r, "gate_l": g_l, "gate_r": g_r}
    if uv_l is None or uv_r is None:
        info["gate"] = g_l if uv_l is None else g_r
        return None, info
    if min(n_l, n_r) / max(n_l, n_r) < 0.65:
        info["gate"] = "ratio"
        return None, info
    # 近场门控：方块充满画面（bbox 宽>45px@96，距离<~12cm）
    # 时颚部遮挡截断 bbox，双目估计系统性偏（阶段诊断
    # move_end err_mean 10.8cm），回退单目/座位模型
    for img in (img_l, img_r):
        m = W3._mask(img, "cube")
        vs, us = np.nonzero(m)
        if len(us) and (us.max() - us.min() + 1) * 96 / img.shape[0] > max_bbox_w:
            info["gate"] = "near"
            return None, info
    # uv 已是 96px 坐标；192px 特征定位噪声 sigma=0.35px@192
    # =0.175px@96
    uv_l = uv_l + rng.normal(0, noise_px, 2)
    uv_r = uv_r + rng.normal(0, noise_px, 2)
    uv_r = uv_r.copy()
    uv_r[0] -= DISP_BIAS_PX
    calib = calib or {}
    b_est = baseline * calib.get("baseline_scale", 1.0)
    f_est = W3.F_PX * calib.get("f_scale", 1.0)
    # 估计端右目位姿：中心 + 右偏 b_est/2（标定残差注入）
    Rg, _ = _rc(tilt_deg)
    _, right_local = eye_locals(center, b_est)
    cam_r_est = E.tip_pos() + Rg @ right_local
    Rc_r = Rc.copy()
    rot = np.radians(calib.get("rot_err_deg", 0.0))
    if rot:
        c, s = np.cos(rot), np.sin(rot)
        Rr = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        Rc_r = Rc @ Rr
    est = ST7.triangulate(cam_l, Rc, uv_l, cam_r_est, Rc_r,
                          uv_r, f_est)
    info["gate"] = "ok"
    info["disparity_px"] = float(uv_l[0] - uv_r[0])
    return est, info


sample_stereo_calib = ST7.sample_stereo_calib


class VisionTrackerStereoV078(W4.VisionTrackerV4):
    """对称双目跟踪：方块走双目三角化，失效回退左目单目 v4；
    目标区/障碍走左目。接口同 VisionTrackerV4。"""

    def __init__(self, target_zone, obstacles, dr=None,
                 center=CENTER_LOCAL, tilt_deg=TILT_DEG,
                 baseline=BASELINE_M, stereo_enabled=True,
                 mono_native=True, mono_eye="left", fuse_weight=0.5,
                 ema_alpha=0.55, stereo_max_bbox_w=45):
        super().__init__(target_zone, obstacles, dr=dr)
        self.center = np.asarray(center, dtype=float)
        self.tilt_deg = tilt_deg
        self.baseline = baseline
        self.calib = None
        self.last_img_r = None
        self.stereo_ok = 0
        self.stereo_fail = 0
        self.gate_counts = {}
        self.stereo_enabled = stereo_enabled
        self.mono_native = mono_native
        # 单目回退用右目（固定颚侧 z<0，遮挡少于活动颚侧左目；
        # 消融：左目单目 held 40% vs 旧单目 65%，n=20）
        self.mono_eye = mono_eye
        self.fuse_weight = fuse_weight
        self.ema_alpha = ema_alpha
        self.stereo_max_bbox_w = stereo_max_bbox_w

    def update(self, gripper_closed=False):
        with _cam_ctx(self.center, self.tilt_deg, self.baseline):
            return self._update_inner(gripper_closed)

    def _update_inner(self, gripper_closed=False):
        left_local, _ = eye_locals(self.center, self.baseline)
        if self.dr is not None:
            import domain_randomization_v3 as DR3
            nom = DR3._nominal()
            # 渲染端注入安装误差（中心整体偏移+倾角误差），
            # 估计端用名义几何，模拟真机标定残差（同 v0.7.7）
            center_r = self.center + self.dr["cam_pos_err"]
            tilt_r = self.tilt_deg + self.dr["cam_tilt_err"]
            W3.CAM_LOCAL_V3 = left_local + self.dr["cam_pos_err"]
            W3.EXTRA_TILT_DEG = tilt_r
            W3.F_PX = (W3.IMG / 2) / np.tan(
                np.radians(self.dr["fov"] / 2))
            W3.COLORS = {k: tuple(np.clip(
                np.array(v) * self.dr["color_gain"], 0, 1))
                for k, v in nom["colors"].items()}
            W4.COLORS = W3.COLORS
            try:
                (cam_l, Rc), (cam_r, _) = stereo_poses(
                    center_r, tilt_r, self.baseline)
                img_l = _render_res(
                    cam_l, Rc, self.target_zone, self.obstacles,
                    self.rng)
                img_r = _render_res(
                    cam_r, Rc, self.target_zone, self.obstacles,
                    self.rng)
                cam_mono = cam_r if self.mono_eye == "right" else cam_l
                img_mono = _render_res(
                    cam_mono, Rc, self.target_zone, self.obstacles,
                    self.rng, res=96) if self.mono_native else None
            finally:
                W3.CAM_LOCAL_V3 = left_local.copy()
                W3.EXTRA_TILT_DEG = self.tilt_deg
                W3.F_PX = nom["f_px"]
                W3.COLORS = dict(nom["colors"])
                W4.COLORS = W3.COLORS
            img_l = DR3._distort(img_l, self.dr["k1"])
            img_r = DR3._distort(img_r, self.dr["k1"])
            if img_mono is not None:
                img_mono = DR3._distort(img_mono, self.dr["k1"])
            if self.calib is None:
                self.calib = sample_stereo_calib(self.rng)
        else:
            (cam_l, Rc), (cam_r, _) = stereo_poses(
                self.center, self.tilt_deg, self.baseline)
            img_l = _render_res(cam_l, Rc, self.target_zone,
                                self.obstacles, self.rng)
            img_r = _render_res(cam_r, Rc, self.target_zone,
                                self.obstacles, self.rng)
            cam_mono = cam_r if self.mono_eye == "right" else cam_l
            img_mono = _render_res(
                cam_mono, Rc, self.target_zone, self.obstacles,
                self.rng, res=96) if self.mono_native else None
        self.last_img, self.last_img_r = img_l, img_r
        est_mono = W4.estimate_v4(
            img_mono if img_mono is not None
            else _downsample96(img_l),
                                  plane_fusion=self.plane_fusion)
        # 双目仅空中启用（地面桌面平面参照单目更稳，同 v0.7.7）
        if self.plane_fusion or gripper_closed \
                or not self.stereo_enabled:
            # 持物后方块在颚内近场遮挡，双目停用（同地面逻辑）
            est_st, info = None, {"gate": "ground/closed"}
        else:
            est_st, info = estimate_stereo(
                img_l, img_r, center=self.center,
                tilt_deg=self.tilt_deg, baseline=self.baseline,
                rng=self.rng,
                calib=self.calib if self.dr is not None else None,
                max_bbox_w=self.stereo_max_bbox_w)
            g = info.get("gate", "?")
            self.gate_counts[g] = self.gate_counts.get(g, 0) + 1
        cube = None
        if est_st is not None and 0.0 < est_st[2] < 0.45:
            if est_mono["cube"] is None or np.linalg.norm(
                    est_st - est_mono["cube"]) < 0.12:
                cube = est_st if est_mono["cube"] is None else \
                    self.fuse_weight * est_st \
                    + (1 - self.fuse_weight) * est_mono["cube"]
                self.stereo_ok += 1
            else:
                self.gate_counts["sanity"] = \
                    self.gate_counts.get("sanity", 0) + 1
        if cube is None:
            cube = est_mono["cube"]
            if not self.plane_fusion and not gripper_closed:
                self.stereo_fail += 1
        prev = self.cube_est
        if cube is not None:
            self._raw_buf.append(cube)
            self._raw_buf = self._raw_buf[-5:]
            med = np.median(np.array(self._raw_buf), axis=0)
            self.cube_est = med if self.cube_est is None \
                else self.ema_alpha * med \
                + (1 - self.ema_alpha) * self.cube_est
        elif gripper_closed:
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            self.cube_est = E.tip_pos() + R @ E.GRASP_LOCAL
        if prev is not None and self.cube_est is not None:
            v = (self.cube_est - prev) * 20.0
            self.cube_vel = 0.7 * self.cube_vel + 0.3 * np.clip(
                v, -0.5, 0.5)
        if est_mono["target"] is not None:
            self.target_est = est_mono["target"] \
                if self.target_est is None else \
                0.5 * est_mono["target"] + 0.5 * self.target_est
        if est_mono["obstacles"]:
            self.obs_est = est_mono["obstacles"][:4]
        return self.cube_est, self.target_est, self.obs_est
