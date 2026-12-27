"""笨笨 v0.4 合成俯视相机。

把桌面场景栅格化渲染成 RGB 图像，模拟固定在桌面上方的顶视相机：
- 覆盖范围 x∈[-0.05,0.45]m, y∈[-0.25,0.25]m，128×128 像素（约 3.9mm/px）
- 有限相机高度（0.85m）的透视缩放：物体越高看起来越大，可由此估高度
- 绘制顺序模拟真实遮挡：桌面方块会被机械臂遮挡，被夹起的方块在臂上方可见
- 随机增强：光照/色温抖动、噪声、模糊、干扰物、随机遮挡条、暗角

⚠️ 这是合成俯视图，不是 MuJoCo 真实渲染，更不是真机相机：
没有真实纹理、阴影、镜头畸变和深度。真机迁移时需要用真实相机
图像重新训练/微调，本模块的价值是打通「图像→位置估计→策略」管线。
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMG = 128
X_MIN, X_MAX = -0.05, 0.45
Y_MIN, Y_MAX = -0.25, 0.25
CAM_H = 0.85          # 相机高度 m
CUBE_SIZE = 0.036     # 方块边长 m
TARGET_R = 0.045      # 目标区半径 m
PX_PER_M = IMG / (X_MAX - X_MIN)


def world_to_px(x, y):
    return ((x - X_MIN) * PX_PER_M, (Y_MAX - y) * PX_PER_M)


def px_to_world(u, v):
    return (u / PX_PER_M + X_MIN, Y_MAX - v / PX_PER_M)


def _scale(z):
    """有限高度相机的透视缩放因子。"""
    return CAM_H / max(CAM_H - z, 0.2)


def _jitter_color(rng, rgb, lo=0.78, hi=1.08):
    f = rng.uniform(lo, hi)
    return tuple(int(min(255, max(0, c * f))) for c in rgb)


def render_topdown(cube_pos, cube_yaw, target_xy, arm_points, tip_pos,
                   rng=None, augment=True):
    """渲染一帧俯视图。

    cube_pos: (3,) 方块中心; cube_yaw: 方块绕 z 转角
    target_xy: (2,) 目标区中心
    arm_points: [(x,y,z), ...] 底座->肩->上臂->前臂->腕->夹爪 的关节位置
    tip_pos: (3,) 末端位置
    返回 uint8 (128,128,3)
    """
    rng = rng or np.random.default_rng()
    # --- 桌面背景：随机色调 + 棋盘格 ---
    base = np.array([rng.uniform(195, 228), rng.uniform(198, 228),
                     rng.uniform(200, 232)])
    img = np.tile(base, (IMG, IMG, 1)).astype(np.float32)
    cell = int(0.05 * PX_PER_M)
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    checker = ((xx // cell + yy // cell) % 2).astype(np.float32)
    img *= (1.0 - 0.045 * checker)[..., None]
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil, "RGBA")

    # --- 干扰物（非蓝非绿，避免与方块/目标区混淆色）---
    if augment:
        for _ in range(rng.integers(0, 4)):
            cx, cy = rng.uniform(0, IMG, 2)
            w, h = rng.uniform(6, 22, 2)
            color = [tuple(rng.integers(90, 200, 3)) for _ in range(1)][0]
            # 压掉蓝色/绿色主导，避免假阳性太容易
            color = (int(color[0]), int(min(color[1], color[0] + 30)),
                     int(min(color[2], color[0] + 10)))
            if rng.random() < 0.5:
                d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                            fill=color + (255,))
            else:
                d.ellipse([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                          fill=color + (255,))

    # --- 目标区（绿色圆）---
    tu, tv = world_to_px(*target_xy)
    tr = TARGET_R * PX_PER_M
    d.ellipse([tu - tr, tv - tr, tu + tr, tv + tr],
              fill=_jitter_color(rng, (40, 205, 90)) + (165,),
              outline=(25, 160, 65, 255), width=2)

    def draw_cube():
        s = _scale(cube_pos[2])
        half = CUBE_SIZE / 2 * PX_PER_M * s
        cu, cv = world_to_px(cube_pos[0], cube_pos[1])
        # 阴影（随高度偏移）
        off = cube_pos[2] * PX_PER_M * 0.35
        shadow = [(cu + off + dx, cv + off + dy)
                  for dx, dy in [(-half, -half), (half, -half),
                                 (half, half), (-half, half)]]
        d.polygon(shadow, fill=(60, 60, 65, 70))
        pts = []
        for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            rx = dx * np.cos(cube_yaw) - dy * np.sin(cube_yaw)
            ry = dx * np.sin(cube_yaw) + dy * np.cos(cube_yaw)
            pts.append((cu + rx * half, cv - ry * half))
        d.polygon(pts, fill=_jitter_color(rng, (26, 158, 224)) + (255,),
                  outline=(12, 95, 145, 255), width=1)

    def draw_arm():
        # 底座
        bu, bv = world_to_px(0.0, 0.0)
        br = 0.038 * PX_PER_M
        d.ellipse([bu - br, bv - br, bu + br, bv + br],
                  fill=(55, 58, 66, 255))
        # 连杆（黄色，SO-101 打印件颜色）
        pts = [world_to_px(p[0], p[1]) for p in arm_points]
        arm_color = _jitter_color(rng, (242, 199, 38))
        for (x1, y1), (x2, y2), p in zip(pts, pts[1:], arm_points[1:]):
            w = max(3, int(0.030 * PX_PER_M * _scale(p[2])))
            d.line([x1, y1, x2, y2], fill=arm_color + (255,), width=w)
        for (x, y), p in zip(pts, arm_points):
            r = max(2.5, 0.016 * PX_PER_M * _scale(p[2]))
            d.ellipse([x - r, y - r, x + r, y + r], fill=(45, 45, 50, 255))
        # 夹爪（末端深色小块 + 两指）
        gu, gv = world_to_px(tip_pos[0], tip_pos[1])
        gs = _scale(tip_pos[2])
        r = 0.014 * PX_PER_M * gs
        d.ellipse([gu - r, gv - r, gu + r, gv + r], fill=(35, 35, 40, 255))

    # 遮挡顺序：桌面上的方块在臂下方（会被遮挡），被夹起的在臂上方
    if cube_pos[2] < 0.05:
        draw_cube()
        draw_arm()
    else:
        draw_arm()
        draw_cube()
        # 夹爪压在方块上方一小块
        gu, gv = world_to_px(tip_pos[0], tip_pos[1])
        r = 0.010 * PX_PER_M * _scale(tip_pos[2])
        d.ellipse([gu - r, gv - r, gu + r, gv + r], fill=(35, 35, 40, 220))

    if augment:
        # 随机遮挡条（模拟线缆/手臂外物体挡住相机一角）
        if rng.random() < 0.15:
            x0 = rng.uniform(0, IMG - 18)
            d.rectangle([x0, 0, x0 + rng.uniform(6, 18), IMG],
                        fill=(70, 70, 75, 235))
        if rng.random() < 0.3:
            pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))

    arr = np.asarray(pil).astype(np.float32)
    if augment:
        # 光照梯度 + 暗角 + 噪声
        gx = np.linspace(rng.uniform(0.88, 1.0), rng.uniform(0.95, 1.08), IMG)
        arr *= gx[None, :, None]
        dist = ((xx - IMG / 2) ** 2 + (yy - IMG / 2) ** 2) / (IMG / 2) ** 2
        arr *= (1 - rng.uniform(0, 0.16) * dist)[..., None]
        arr += rng.normal(0, rng.uniform(1.5, 7.0), arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def segment_cube(img):
    """蓝色方块颜色分割，返回 (centroid_xy_world, area_px) 或 (None, area)。"""
    r = img[..., 0].astype(int)
    g = img[..., 1].astype(int)
    b = img[..., 2].astype(int)
    mask = (b > 110) & (b - r > 55) & (b - g > 25)
    area = int(mask.sum())
    if area < 8:
        return None, area
    vs, us = np.nonzero(mask)
    # 用中位数抗干扰物/噪声像素
    u, v = float(np.median(us)), float(np.median(vs))
    # 在中位数邻域内求质心（亚像素）
    sel = (np.abs(us - u) < 14) & (np.abs(vs - v) < 14)
    if sel.any():
        u, v = float(us[sel].mean()), float(vs[sel].mean())
    return np.array(px_to_world(u, v)), area


def segment_target(img):
    """绿色目标区颜色分割，返回 centroid_xy_world 或 None。"""
    r = img[..., 0].astype(int)
    g = img[..., 1].astype(int)
    b = img[..., 2].astype(int)
    mask = (g > 115) & (g - r > 45) & (g - b > 25)
    if mask.sum() < 30:
        return None
    vs, us = np.nonzero(mask)
    return np.array(px_to_world(float(us.mean()), float(vs.mean())))


# 表观面积校准：描边+模糊使分割面积比几何面积大 ~20%，
# 实测 z=0.018 时面积约 108px，由此反推 A0（z=0 处面积）
AREA_A0 = 102.6


def expected_cube_area(z):
    return AREA_A0 * _scale(z) ** 2


def z_from_area(area):
    """由方块表观面积反推高度（透视缩放）。"""
    s = np.sqrt(max(area, 1) / AREA_A0)
    if s <= 1.0:
        return 0.018
    return float(np.clip(CAM_H * (1 - 1 / s), 0.018, 0.30))
