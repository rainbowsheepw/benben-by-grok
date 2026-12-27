"""笨笨 v0.7.7 双目腕部相机（用户 2026-12-26 决定做双目）。

设计：现有腕部相机（左目，位姿同 v3/v4：颚口后 10cm、背侧
5cm、光轴刚性倾 28°）旁加第二相机（右目），基线沿左目
图像横轴 r 方向 5cm（扫描 4/5/6cm），两光轴平行（标准
双目校正几何）。真机可实现性：SO-101 腕部支架横向加一根
约 6cm 横杆即可，两个便宜 USB 相机模块（如 OV2640/普通
720p 模组）或双目一体模块均可，重量几十克级；基线 5cm
在 15-40cm 工作距离下视差约 f*B/Z，96px 合成图 f≈59px
时视差 7-20px，量化误差可控。采购等用户确认，不下单。

测距：左右图方块 mask 质心/包围盒中心 -> 像素量化 +
匹配噪声（质心噪声 sigma_px）-> 双射线三角化（最近点中点）。
标定误差 DR：基线比例误差、右目相对旋转小角、焦距比例
误差在估计端注入（渲染端用真值几何，估计端用扰动参数，
模拟真机标定残差）。空中高度不再用面积反推：双目三角化
直接给三维点；单目 v4 仅作双目失效（单侧遮挡）回退，
目标区/障碍仍走左目单目（桌面平面参照足够）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np

import expert_grasp as E
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4

BASELINE_M = 0.06
# 双目安装位（实测对比）：左目保持既有单目位 [-10,-5,0]cm
# （单目回退/策略观测分布不变），右目沿切向偏移 6cm。
# 外移对中布置 [-8.5,-8,±3]cm 原生画面更干净，但 grasp_air
# 持物率 30%（n=50）远低于左目不变布置 60%（n=20），否决；
# 左目原生渲染中的支架黑条是占位 bracket geom 穿过镜头，
# 真机镜头前表面与支架齐平不入画，静态图隐藏自身支架。
CAM_LOCAL_L = np.array([-0.100, -0.050, 0.000])


class _cam_local_ctx:
    """临时切换左目安装位（渲染/估计共用同一几何）。"""
    def __enter__(self):
        self.old = W3.CAM_LOCAL_V3.copy()
        W3.CAM_LOCAL_V3 = CAM_LOCAL_L.copy()
        return self

    def __exit__(self, *a):
        W3.CAM_LOCAL_V3 = self.old


def stereo_poses(baseline=BASELINE_M):
    """左右目位姿：左=现有腕部相机，右=沿 r 轴平移基线。"""
    cam_l, Rc = W3.camera_pose_v3()
    cam_r = cam_l + Rc[:, 1] * baseline
    return (cam_l, Rc), (cam_r, Rc.copy())


def _render_from(cam, Rc, target_zone, obstacles, rng):
    """从任意位姿渲染合成图（同 v4 场景点云/颜色/遮挡）。"""
    import wrist_camera as W
    IMG = W3.IMG
    groups = []
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.55, 26),
                         np.linspace(-0.35, 0.35, 26))
    groups.append((np.column_stack(
        [gx.ravel(), gy.ravel(), np.zeros(gx.size)]), "floor"))
    th = rng.uniform(0, 2 * np.pi, 140)
    rr = 0.045 * np.sqrt(rng.uniform(0, 1, 140))
    groups.append((np.column_stack(
        [target_zone[0] + rr * np.cos(th),
         target_zone[1] + rr * np.sin(th), np.full(140, 0.003)]),
        "target"))
    for o in obstacles:
        c = np.array([o["xy"][0], o["xy"][1], o["h"] / 2])
        if o["type"] == "box":
            pts = W._box_points(c, np.array(
                [o["r"], o["r"] * 0.85, o["h"] / 2]), rng=rng)
        else:
            pts = W._cyl_points(c, o["r"], o["h"], rng=rng)
        groups.append((pts, "obstacle"))
    cube_c = E.cube_pos()
    cube_R = E.DATA.body("cube").xmat.reshape(3, 3)
    half = float(E.MODEL.geom_size[E.MODEL.geom("cube_geom").id][0])
    local = W4._CUBE_PTS * (half / 0.018)
    groups.append((local @ cube_R.T + cube_c, "cube"))
    groups.append((W3._arm_points(rng), "arm"))
    img = np.tile(np.array([0.55, 0.60, 0.66]), (IMG, IMG, 1))
    depth = np.full((IMG, IMG), 1e9)
    light = rng.uniform(0.85, 1.08)
    for pts, name in groups:
        rel = pts - cam
        pc = rel @ Rc
        ok = pc[:, 0] > 0.03
        if not ok.any():
            continue
        pc = pc[ok]
        u = np.round(IMG / 2 + W3.F_PX * pc[:, 1]
                     / pc[:, 0]).astype(int)
        v = np.round(IMG / 2 + W3.F_PX * pc[:, 2]
                     / pc[:, 0]).astype(int)
        inb = (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
        u, v, dep = u[inb], v[inb], pc[inb, 0]
        order = np.argsort(-dep)
        u, v, dep = u[order], v[order], dep[order]
        color = np.array(W3.COLORS[name]) * (
            light if name != "arm" else 1.0)
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu = np.clip(u + du, 0, IMG - 1)
            vv = np.clip(v + dv, 0, IMG - 1)
            closer = dep < depth[vv, uu]
            idx = np.where(closer)[0]
            img[vv[idx], uu[idx]] = color
            depth[vv[idx], uu[idx]] = dep[idx]
    img = img + rng.normal(0, 0.025, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _cube_uv(img):
    m = W3._mask(img, "cube")
    n = int(m.sum())
    if n < 6:
        return None, n
    vs, us = np.nonzero(m)
    # 截断门控：mask 触边时质心系统性偏移（验证：完整入画
    # z MAE 0.94cm，含截断帧 4.6cm），触边直接判失效回退单目
    if us.min() <= 1 or us.max() >= W3.IMG - 2 \
            or vs.min() <= 1 or vs.max() >= W3.IMG - 2:
        return None, n
    return np.array([us.mean(), vs.mean()]), n


def _ray(cam, Rc, uv, f_px):
    IMG = W3.IMG
    d = Rc @ np.array([1.0, (uv[0] - IMG / 2) / f_px,
                       (uv[1] - IMG / 2) / f_px])
    return d / np.linalg.norm(d)


def triangulate(cam_l, Rc_l, uv_l, cam_r, Rc_r, uv_r, f_px):
    d_l = _ray(cam_l, Rc_l, uv_l, f_px)
    d_r = _ray(cam_r, Rc_r, uv_r, f_px)
    # 两射线最近点
    w0 = cam_l - cam_r
    a, b, c = d_l @ d_l, d_l @ d_r, d_r @ d_r
    d, e = d_l @ w0, d_r @ w0
    denom = a * c - b * b
    if abs(denom) < 1e-9:
        return None
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    if s <= 0 or t <= 0:
        return None
    return 0.5 * ((cam_l + s * d_l) + (cam_r + t * d_r))


def estimate_stereo(img_l, img_r, baseline=BASELINE_M, rng=None,
                    noise_px=0.35, calib=None):
    """双目估计方块三维点。calib: dict(baseline_scale, f_scale,
    rot_err_deg) 估计端标定残差（DR 注入）。"""
    rng = rng or np.random.default_rng()
    with _cam_local_ctx():
        return _estimate_stereo_inner(img_l, img_r, baseline,
                                      rng, noise_px, calib)


def _estimate_stereo_inner(img_l, img_r, baseline, rng,
                           noise_px, calib):
    (cam_l, Rc), (cam_r, _) = stereo_poses(baseline)
    uv_l, n_l = _cube_uv(img_l)
    uv_r, n_r = _cube_uv(img_r)
    if uv_l is None or uv_r is None:
        return None, {"n_l": n_l, "n_r": n_r}
    # 左右面积比门控：单侧遮挡时面积差大，质心不可信
    if min(n_l, n_r) / max(n_l, n_r) < 0.65:
        return None, {"n_l": n_l, "n_r": n_r, "occluded": True}
    # 像素量化 + 匹配噪声
    uv_l = np.round(uv_l) + rng.normal(0, noise_px, 2)
    uv_r = np.round(uv_r) + rng.normal(0, noise_px, 2)
    calib = calib or {}
    b_est = baseline * calib.get("baseline_scale", 1.0)
    f_est = W3.F_PX * calib.get("f_scale", 1.0)
    cam_r_est = cam_l + Rc[:, 1] * b_est
    Rc_r = Rc.copy()
    rot = np.radians(calib.get("rot_err_deg", 0.0))
    if rot:
        # 右目绕 d 轴（竖直）小旋转：等效水平视差偏置
        c, s = np.cos(rot), np.sin(rot)
        Rr = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        Rc_r = Rc @ Rr
    est = triangulate(cam_l, Rc, uv_l, cam_r_est, Rc_r, uv_r, f_est)
    disp = float(uv_l[0] - uv_r[0])
    return est, {"n_l": n_l, "n_r": n_r, "disparity_px": disp,
                 "uv_l": uv_l.tolist(), "uv_r": uv_r.tolist()}


def sample_stereo_calib(rng):
    """标定残差 DR：基线±1.5%、焦距±1%、相对旋转±0.15°。"""
    return {"baseline_scale": float(rng.uniform(0.985, 1.015)),
            "f_scale": float(rng.uniform(0.99, 1.01)),
            "rot_err_deg": float(rng.uniform(-0.15, 0.15))}


class VisionTrackerStereo(W4.VisionTrackerV4):
    """双目跟踪：方块位置走双目三角化，失效回退单目 v4；
    目标区/障碍走左目单目。接口同 VisionTrackerV4。"""

    def __init__(self, target_zone, obstacles, dr=None,
                 baseline=BASELINE_M):
        super().__init__(target_zone, obstacles, dr=dr)
        self.baseline = baseline
        self.calib = None
        self.last_img_r = None
        self.stereo_ok = 0
        self.stereo_fail = 0

    def update(self, gripper_closed=False):
        with _cam_local_ctx():
            return self._update_inner(gripper_closed)

    def _update_inner(self, gripper_closed=False):
        # 左目渲染/估计同 v4（含 DR 相机扰动），右目同几何渲染
        if self.dr is not None:
            import domain_randomization_v3 as DR3
            nom = DR3._nominal()
            W3.CAM_LOCAL_V3 = CAM_LOCAL_L + self.dr["cam_pos_err"]
            W3.EXTRA_TILT_DEG = nom["tilt"] + self.dr["cam_tilt_err"]
            W3.F_PX = (W3.IMG / 2) / np.tan(
                np.radians(self.dr["fov"] / 2))
            W3.COLORS = {k: tuple(np.clip(
                np.array(v) * self.dr["color_gain"], 0, 1))
                for k, v in nom["colors"].items()}
            W4.COLORS = W3.COLORS
            try:
                (cam_l, Rc), (cam_r, _) = stereo_poses(self.baseline)
                img_l = _render_from(cam_l, Rc, self.target_zone,
                                     self.obstacles, self.rng)
                img_r = _render_from(cam_r, Rc, self.target_zone,
                                     self.obstacles, self.rng)
            finally:
                W3.CAM_LOCAL_V3 = CAM_LOCAL_L.copy()
                W3.EXTRA_TILT_DEG = nom["tilt"]
                W3.F_PX = nom["f_px"]
                W3.COLORS = dict(nom["colors"])
                W4.COLORS = W3.COLORS
            img_l = DR3._distort(img_l, self.dr["k1"])
            img_r = DR3._distort(img_r, self.dr["k1"])
            if self.calib is None:
                self.calib = sample_stereo_calib(self.rng)
        else:
            (cam_l, Rc), (cam_r, _) = stereo_poses(self.baseline)
            img_l = _render_from(cam_l, Rc, self.target_zone,
                                 self.obstacles, self.rng)
            img_r = _render_from(cam_r, Rc, self.target_zone,
                                 self.obstacles, self.rng)
        self.last_img, self.last_img_r = img_l, img_r
        est_mono = W4.estimate_v4(img_l,
                                  plane_fusion=self.plane_fusion)
        # 双目仅空中模式启用：地面有桌面平面参照单目更稳，
        # 实测双目全程启用组合链放置 94%->82%
        est_st, info = (None, {}) if self.plane_fusion else \
            estimate_stereo(
            img_l, img_r, baseline=self.baseline, rng=self.rng,
            calib=self.calib if self.dr is not None else None)
        # 双目合理性门控：与单目偏差过大视为误匹配回退
        cube = None
        if est_st is not None and 0.0 < est_st[2] < 0.45:
            if est_mono["cube"] is None or np.linalg.norm(
                    est_st - est_mono["cube"]) < 0.12:
                cube = est_st
                self.stereo_ok += 1
        if cube is None:
            cube = est_mono["cube"]
            self.stereo_fail += 1
        prev = self.cube_est
        if cube is not None:
            self._raw_buf.append(cube)
            self._raw_buf = self._raw_buf[-5:]
            med = np.median(np.array(self._raw_buf), axis=0)
            self.cube_est = med if self.cube_est is None \
                else 0.55 * med + 0.45 * self.cube_est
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
