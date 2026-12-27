"""笨笨腕部合成相机 v4：修空中视觉高度系统性偏低（v0.7.3）。

诊断（diag_air_height_v073.py，观测位空中方块 n=37）：
- v3 估计 z 偏差均值 -12.1cm、中位 -6.1cm，x 偏差 +4.3cm：
  估计点沿下倾射线被推远，根源是测距高估约 33%。
- 面积测距 dist=K/sqrt(n)，K=3.33 在桌面观测位标定；空中
  近距离下反推 K 中位仅 2.50。合成渲染方块每面只撒 60 个
  随机点 + 2x2 splat，近距离时点云填满剪影、远距离时稀疏
  漏像素，mask 面积不服从 1/dist^2 物理规律——这是合成
  渲染伪影，真机相机 mask 面积是物理的。
- 另：DR 跟踪器 estimate_v3 忽略 plane_fusion 开关，空中
  模式仍做桌面平面融合（本次诊断中影响小，但属隐患）。

v4 治本（感知端，不靠策略 +4.5cm 补丁）：
1. 渲染：方块六面确定性密网格（13x13/面）采样，剪影填满，
   mask 面积恢复物理规律；其余组（桌面/目标/障碍/夹爪）
   与 v3 一致，减小分布偏移。
2. 估计：质心射线方向 + 面积测距与包围盒角尺寸测距融合
   （包围盒尺寸对点密度不敏感，两者互校）；常数在空中+
   桌面混合样本上重新标定（calibrate_v4）。
3. 平面融合门控：仅当面积测距估计高度接近桌面（z<6cm）
   才允许桌面平面融合，空中物体永不被拉向桌面；DR 跟踪器
   尊重 plane_fusion 开关。
相机位姿/光轴/右手系同 v3（刚性支架、无镜像）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import wrist_camera as W
import wrist_camera_v3 as W3

IMG, FOV_DEG = W3.IMG, W3.FOV_DEG
COLORS = W3.COLORS
camera_pose_v4 = W3.camera_pose_v3

# 标定值（calibrate_v4 输出，2026-12-26）
CUBE_AREA_K_V4 = 3.00
CUBE_BBOX_S_V4 = 0.067   # 包围盒最大边等效尺寸 m（空中/桌面中位 0.0706/0.0713）


def _cube_grid_points(half=0.018, n=13):
    """方块六面确定性网格点（局部坐标），剪影填满。"""
    g = np.linspace(-half, half, n)
    pts = []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        uu, vv = np.meshgrid(g, g)
        for s in (-half, half):
            p = np.zeros((n * n, 3))
            p[:, axis] = s
            p[:, others[0]] = uu.ravel()
            p[:, others[1]] = vv.ravel()
            pts.append(p)
    return np.vstack(pts)


_CUBE_PTS = _cube_grid_points()


def render_v4(target_zone, obstacles, rng=None, noise=True):
    """v4 渲染：同 v3，但方块密网格采样（面积物理化）。"""
    rng = rng or np.random.default_rng()
    cam, Rc = W3.camera_pose_v3()
    groups = []
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.55, 26),
                         np.linspace(-0.35, 0.35, 26))
    floor = np.column_stack([gx.ravel(), gy.ravel(),
                             np.zeros(gx.size)])
    groups.append((floor, "floor"))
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
    local = _CUBE_PTS * (half / 0.018)
    groups.append((local @ cube_R.T + cube_c, "cube"))
    groups.append((W3._arm_points(rng), "arm"))

    img = np.tile(np.array([0.55, 0.60, 0.66]), (IMG, IMG, 1))
    depth = np.full((IMG, IMG), 1e9)
    light = rng.uniform(0.85, 1.08) if noise else 1.0
    f_px = W3.F_PX
    for pts, name in groups:
        rel = pts - cam
        pc = rel @ Rc
        ok = pc[:, 0] > 0.03
        if not ok.any():
            continue
        pc = pc[ok]
        u = np.round(IMG / 2 + f_px * pc[:, 1] / pc[:, 0]).astype(int)
        v = np.round(IMG / 2 + f_px * pc[:, 2] / pc[:, 0]).astype(int)
        inb = (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
        u, v, dep = u[inb], v[inb], pc[inb, 0]
        order = np.argsort(-dep)
        u, v, dep = u[order], v[order], dep[order]
        color = np.array(COLORS[name]) * (light if name != "arm"
                                          else 1.0)
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu = np.clip(u + du, 0, IMG - 1)
            vv = np.clip(v + dv, 0, IMG - 1)
            closer = dep < depth[vv, uu]
            idx = np.where(closer)[0]
            img[vv[idx], uu[idx]] = color
            depth[vv[idx], uu[idx]] = dep[idx]
    if noise:
        img = img + rng.normal(0, 0.025, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def estimate_v4(img, plane_fusion=True):
    """v4 估计：面积+包围盒融合测距，平面融合高度门控。"""
    cam, Rc = W3.camera_pose_v3()
    out = {"cube": None, "target": None, "obstacles": []}
    m = W3._mask(img, "cube")
    n = int(m.sum())
    if n >= 6:
        vs, us = np.nonzero(m)
        d = W3._ray(cam, Rc, us.mean(), vs.mean())
        dist_area = CUBE_AREA_K_V4 / np.sqrt(n)
        extent = max(us.max() - us.min() + 1,
                     vs.max() - vs.min() + 1)
        dist_bbox = W3.F_PX * CUBE_BBOX_S_V4 / extent
        # 两测距接近取均值；分歧大时信包围盒（抗遮挡/截断：
        # 面积被遮挡减小会高估距离，包围盒最大边更稳健）
        if abs(dist_area - dist_bbox) < 0.25 * dist_bbox:
            dist = 0.25 * dist_area + 0.75 * dist_bbox
        else:
            dist = dist_bbox
        est = cam + d * dist
        # 桌面平面融合：仅估计高度接近桌面时（空中永不拉低）
        if plane_fusion and d[2] < -0.05 and est[2] < 0.06:
            t = (0.018 - cam[2]) / d[2]
            if 0 < t < 1.2 and abs(t - dist) < 0.35 * dist:
                est = cam + d * t
        out["cube"] = est
        out["cube_px"] = n
        out["dist_area"] = float(dist_area)
        out["dist_bbox"] = float(dist_bbox)
    # 目标区/障碍同 v3
    base = W3.estimate_v3(img, plane_fusion=False)
    out["target"] = base["target"]
    out["obstacles"] = base["obstacles"]
    return out


class VisionTrackerV4:
    """v4 跟踪：接口同 V3，plane_fusion 开关有效。"""

    def __init__(self, target_zone, obstacles, dr=None):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.obstacles = obstacles
        self.dr = dr
        self.cube_est = None
        self.target_est = None
        self.obs_est = []
        self.cube_vel = np.zeros(3)
        self.rng = np.random.default_rng(7)
        self.last_img = None
        self.plane_fusion = True
        self._raw_buf = []

    def update(self, gripper_closed=False):
        if self.dr is not None:
            import domain_randomization_v3 as DR3
            nom = DR3._nominal()
            W3.CAM_LOCAL_V3 = nom["cam_local"] + self.dr["cam_pos_err"]
            W3.EXTRA_TILT_DEG = nom["tilt"] + self.dr["cam_tilt_err"]
            W3.F_PX = (IMG / 2) / np.tan(np.radians(self.dr["fov"]
                                                    / 2))
            W3.COLORS = {k: tuple(np.clip(
                np.array(v) * self.dr["color_gain"], 0, 1))
                for k, v in nom["colors"].items()}
            globals()["COLORS"] = W3.COLORS
            try:
                img = render_v4(self.target_zone, self.obstacles,
                                rng=self.rng)
            finally:
                W3.CAM_LOCAL_V3 = nom["cam_local"]
                W3.EXTRA_TILT_DEG = nom["tilt"]
                W3.F_PX = nom["f_px"]
                W3.COLORS = dict(nom["colors"])
                globals()["COLORS"] = W3.COLORS
            img = DR3._distort(img, self.dr["k1"])
        else:
            img = render_v4(self.target_zone, self.obstacles,
                            rng=self.rng)
        self.last_img = img
        est = estimate_v4(img, plane_fusion=self.plane_fusion)
        prev = self.cube_est
        if est["cube"] is not None:
            self._raw_buf.append(est["cube"])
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
        if est["target"] is not None:
            self.target_est = est["target"] if self.target_est \
                is None else 0.5 * est["target"] \
                + 0.5 * self.target_est
        if est["obstacles"]:
            self.obs_est = est["obstacles"][:4]
        return self.cube_est, self.target_est, self.obs_est
