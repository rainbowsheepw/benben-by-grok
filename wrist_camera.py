"""笨笨 v0.5 腕部合成相机（eye-in-hand，用户决定只用腕部相机）。

相机装在腕部、随夹爪运动，看向颚口前方。合成渲染：把桌面/方块/
目标区/障碍物的表面采样点按针孔相机模型投影到 96x96 图像，
按深度排序点泼溅（painter），含遮挡；加光照/噪声增强。
估计：颜色分割质心 + 视面积测距（方块）、射线-桌面求交（目标区/
障碍物），相机位姿来自本体感知 FK（真实机器人同样可得）。
⚠️ 合成图像非真实渲染，真机需真实图像重训；价值是打通
「腕部图像 -> 位置估计 -> 策略」管线并量化误差。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import numpy as np
import expert_grasp as E

IMG = 96
FOV_DEG = 78.0
F_PX = (IMG / 2) / np.tan(np.radians(FOV_DEG / 2))
# 相机在夹爪坐标系中的位置：颚口后方 9cm、上方 3.5cm
CAM_LOCAL = np.array([-0.09, -0.035, 0.0])
COLORS = {"floor": (0.82, 0.84, 0.87), "cube": (0.10, 0.62, 0.92),
          "target": (0.15, 0.80, 0.35), "obstacle": (0.95, 0.45, 0.08)}


def camera_pose():
    """返回相机世界位置与旋转矩阵（列：前向 f、右 r、下 d）。"""
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tip = E.tip_pos()
    cam = tip + R @ CAM_LOCAL
    # 相机光轴相对夹爪前向再下倾 38°（腕部支架固定倾角），
    # 否则观测位时桌面在画面下方之外
    f0 = R[:, 0]
    down = np.array([0.0, 0.0, -1.0])
    down_perp = down - np.dot(down, f0) * f0
    down_perp = down_perp / max(np.linalg.norm(down_perp), 1e-9)
    f = np.cos(np.radians(38)) * f0 + np.sin(np.radians(38)) * down_perp
    a = R[:, 2]                       # 颚口张开方向（水平切向）
    r = a / np.linalg.norm(a)
    d = np.cross(r, f)
    d = d / np.linalg.norm(d)
    r = np.cross(f, d)
    return cam, np.column_stack([f, r, d])


def _box_points(center, half, n_per_face=45, rng=None):
    pts = []
    for axis in range(3):
        for s in (-1, 1):
            u = rng.uniform(-1, 1, (n_per_face, 2))
            p = np.tile(center, (n_per_face, 1)).astype(float)
            others = [i for i in range(3) if i != axis]
            p[:, axis] += s * half[axis]
            p[:, others[0]] += u[:, 0] * half[others[0]]
            p[:, others[1]] += u[:, 1] * half[others[1]]
            pts.append(p)
    return np.vstack(pts)


def _cyl_points(center, radius, height, n=220, rng=None):
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(-height / 2, height / 2, n)
    side = np.column_stack([center[0] + radius * np.cos(th),
                            center[1] + radius * np.sin(th), center[2] + z])
    rr = radius * np.sqrt(rng.uniform(0, 1, n // 2))
    th2 = rng.uniform(0, 2 * np.pi, n // 2)
    top = np.column_stack([center[0] + rr * np.cos(th2),
                           center[1] + rr * np.sin(th2),
                           np.full(n // 2, center[2] + height / 2)])
    return np.vstack([side, top])


def render(target_zone, obstacles, rng=None, noise=True):
    """渲染腕部相机图像，返回 uint8 (96,96,3)。"""
    rng = rng or np.random.default_rng()
    cam, Rc = camera_pose()
    groups = []  # (points, color_name)
    # 桌面
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.55, 26), np.linspace(-0.35, 0.35, 26))
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    groups.append((floor, "floor"))
    # 目标区圆盘
    th = rng.uniform(0, 2 * np.pi, 140)
    rr = 0.045 * np.sqrt(rng.uniform(0, 1, 140))
    groups.append((np.column_stack([target_zone[0] + rr * np.cos(th),
                                    target_zone[1] + rr * np.sin(th),
                                    np.full(140, 0.003)]), "target"))
    # 障碍物
    for o in obstacles:
        c = np.array([o["xy"][0], o["xy"][1], o["h"] / 2])
        if o["type"] == "box":
            pts = _box_points(c, np.array([o["r"], o["r"] * 0.85, o["h"] / 2]),
                              rng=rng)
        else:
            pts = _cyl_points(c, o["r"], o["h"], rng=rng)
        groups.append((pts, "obstacle"))
    # 方块（用真实位姿旋转）
    cube_c = E.cube_pos()
    cube_R = E.DATA.body("cube").xmat.reshape(3, 3)
    local = _box_points(np.zeros(3), np.full(3, 0.018), n_per_face=60, rng=rng)
    groups.append((local @ cube_R.T + cube_c, "cube"))

    img = np.tile(np.array([0.55, 0.60, 0.66]), (IMG, IMG, 1))
    depth = np.full((IMG, IMG), 1e9)
    light = rng.uniform(0.85, 1.08) if noise else 1.0
    for pts, name in groups:
        rel = pts - cam
        pc = rel @ Rc  # x=前向深度, y=右, z=下
        ok = pc[:, 0] > 0.03
        if not ok.any():
            continue
        pc = pc[ok]
        u = np.round(IMG / 2 + F_PX * pc[:, 1] / pc[:, 0]).astype(int)
        v = np.round(IMG / 2 + F_PX * pc[:, 2] / pc[:, 0]).astype(int)
        inb = (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
        u, v, dep = u[inb], v[inb], pc[inb, 0]
        order = np.argsort(-dep)  # 远的先画
        color = np.array(COLORS[name]) * light
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu, vv = np.clip(u + du, 0, IMG - 1), np.clip(v + dv, 0, IMG - 1)
            closer = dep < depth[vv, uu]
            idx = np.where(closer)[0]
            img[vv[idx], uu[idx]] = color
            depth[vv[idx], uu[idx]] = dep[idx]
    if noise:
        img = img + rng.normal(0, 0.025, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _mask(img, name):
    c = np.array(COLORS[name]) * 255
    dist = np.linalg.norm(img.astype(float) - c, axis=2)
    return dist < 70


def _ray(cam, Rc, u, v):
    d_cam = np.array([1.0, (u - IMG / 2) / F_PX, (v - IMG / 2) / F_PX])
    d = Rc @ d_cam
    return d / np.linalg.norm(d)


# 视面积测距标定常数：dist = K / sqrt(N_px)，由标定实验拟合（见 __main__）
CUBE_AREA_K = 3.55


def estimate(img, target_hint=None):
    """从腕部图像估计方块 xyz、目标区 xy、障碍物列表。看不到时返回 None。"""
    cam, Rc = camera_pose()
    out = {"cube": None, "target": None, "obstacles": []}
    m = _mask(img, "cube")
    n = int(m.sum())
    if n >= 6:
        vs, us = np.nonzero(m)
        d = _ray(cam, Rc, us.mean(), vs.mean())
        dist = CUBE_AREA_K / np.sqrt(n)
        out["cube"] = cam + d * dist
        out["cube_px"] = n
    m = _mask(img, "target")
    if m.sum() >= 6:
        vs, us = np.nonzero(m)
        d = _ray(cam, Rc, us.mean(), vs.mean())
        if d[2] < -0.05:
            t = (0.003 - cam[2]) / d[2]
            if 0 < t < 1.2:
                out["target"] = (cam + d * t)[:2]
    # 障碍物：橙色连通域
    from scipy import ndimage
    m = _mask(img, "obstacle")
    lab, nlab = ndimage.label(m)
    for i in range(1, nlab + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 10:
            continue
        d = _ray(cam, Rc, xs.mean(), ys.mean())
        if d[2] >= -0.05:
            continue
        # 质心射线交于障碍物中高平面（近似 z=0.05）
        t = (0.05 - cam[2]) / d[2]
        if not (0 < t < 1.2):
            continue
        xy = (cam + d * t)[:2]
        # 高度近似：像素纵向跨度 -> 角尺寸 -> 物理高
        ang = (ys.max() - ys.min()) / F_PX
        h = float(np.clip(2 * t * np.tan(ang / 2), 0.03, 0.22))
        out["obstacles"].append({"xy": xy, "h": h, "r": 0.028,
                                 "type": "box", "px": int(len(xs))})
    out["obstacles"].sort(key=lambda o: -o["px"])
    return out


class VisionTracker:
    """腕部视觉跟踪：估计 + 时序平滑 + 遮挡兜底（保持上次估计）。"""

    def __init__(self, target_zone, obstacles):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.obstacles = obstacles
        self.cube_est = None
        self.target_est = None
        self.obs_est = []
        self.cube_vel = np.zeros(3)
        self.rng = np.random.default_rng(7)
        self.last_img = None

    def update(self, gripper_closed=False):
        img = render(self.target_zone, self.obstacles, rng=self.rng)
        self.last_img = img
        est = estimate(img)
        prev = self.cube_est
        if est["cube"] is not None:
            if self.cube_est is None:
                self.cube_est = est["cube"]
            else:
                self.cube_est = 0.55 * est["cube"] + 0.45 * self.cube_est
        elif gripper_closed:
            # 夹住时方块在颚口：本体感知兜底
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            self.cube_est = E.tip_pos() + R @ E.GRASP_LOCAL
        if prev is not None and self.cube_est is not None:
            v = (self.cube_est - prev) * 20.0
            self.cube_vel = 0.7 * self.cube_vel + 0.3 * np.clip(v, -0.5, 0.5)
        if est["target"] is not None:
            self.target_est = est["target"] if self.target_est is None else \
                0.5 * est["target"] + 0.5 * self.target_est
        if est["obstacles"]:
            self.obs_est = est["obstacles"][:4]
        return self.cube_est, self.target_est, self.obs_est


if __name__ == "__main__":
    # 标定 + 定位精度测试：在观测位与随机位姿下渲染并估计
    import env_v05 as V
    rng = np.random.default_rng(42)
    errs, terrs, seen = [], [], 0
    for i in range(60):
        cube_xy, target, obstacles = V.random_layout_v05(rng)
        q_des = V.reset_v05(cube_xy, target, obstacles, rng=rng)
        # 到观测位
        for step in range(80):
            dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH)
            q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
            E.DATA.ctrl[:6] = q_des
            for _ in range(E.STEPS_PER_CTRL):
                import mujoco
                mujoco.mj_step(E.MODEL, E.DATA)
        img = render(target, obstacles, rng=rng)
        est = estimate(img)
        if est["cube"] is not None:
            seen += 1
            errs.append(np.linalg.norm(est["cube"][:2] - cube_xy))
            print(f"ep{i}: cube_px={est.get('cube_px')} "
                  f"est={est['cube'].round(3)} true_z=0.018 "
                  f"xy_err={errs[-1]*100:.1f}cm "
                  f"obs_seen={len(est['obstacles'])}/{len(obstacles)}")
        if est["target"] is not None:
            terrs.append(np.linalg.norm(est["target"] - target))
    print(f"方块可见 {seen}/60, xy 定位误差均值 {np.mean(errs)*100:.2f}cm "
          f"中位 {np.median(errs)*100:.2f}cm; 目标区误差 {np.mean(terrs)*100:.2f}cm")
