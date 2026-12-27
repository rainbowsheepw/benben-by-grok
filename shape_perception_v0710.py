"""笨笨 v0.7.10 异形物体形状感知（v0.8 残差 RL 的感知前置）。

背景：路线图 v0.8 要求所有带夹取的技能具备异形物体抓取
能力，但当前估计器只输出物体中心位置（颜色分割质心+面积/
包围盒测距），无形状信息，策略无从判断夹取点与颚口开度。
本版先补感知层，不启动 RL、不改现有技能运行时：

- 扫描位：定位到物体后移到 hover 扫描位（tip 目标物体上方
  18cm、pitch 50°、关节限位内 IK），左目（v0.7.8 对称双目
  挂载锁定不变）192px 渲染 mask。home 位距离约 38cm、
  96px 下 70mm 物体仅约 11px，不足以估形状，故用近距扫描。
- 估计器只看 mask + 相机位姿（本体感知）：最大连通域去噪 ->
  射线交桌面上方标定平面反投影 -> PCA 主轴/长宽/长宽比 ->
  距离变换找最大内切圆式抓取候选（避开 L/T 形质心落在
  空缺处的问题）-> 抓取宽度与颚口可行性（垫间隙标定
  q5=0.45 时 39.2mm，见 v0.7.2）。
- 双视角融合：横向偏移 6cm 的第二扫描位再估一次，
  两视角足迹点云并集去重后重估，抗单视角遮挡；
  颚口方向按候选点局部最窄宽度选（不用全局短轴，
  T 形茎部 24mm vs 横梁 72mm）。
- 输出 shape_encoding 向量供后续技能观测扩展：
  [长, 宽, 长宽比, sin2yaw, cos2yaw, 抓取点相对质心偏移x/y,
   抓取宽度, 填充率, 置信度]（长度单位 m）。

⚠️ 诚实边界：mask 来自合成渲染的已知颜色分割（同现有方块
管线），真实物体颜色/纹理分割、真实相机图像仍是 Sim2Real
差距；物体为桌面静置的盒体并集/圆盘族（bar/plate/L/T/
dumbbell/disc/cube），空中异形与可变形物体不在本版范围；
抓取候选尚未接入 grasp_ground 闭环实抓，接入与实抓评估
是下一步。座位 1.4cm、双目挂载均未动。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")

import numpy as np
import mujoco
from scipy import ndimage

import expert_grasp as E
import wrist_camera_v3 as W3
import wrist_stereo_v078 as ST8

RES = 192
F_PX = W3.F_PX * RES / W3.IMG  # 192px 焦距（同双目估计分辨率）
SCAN_HEIGHT = 0.18
SCAN_PITCH = E.HOVER_PITCH
# 颚口可行宽度上限：v0.7.2 垫间隙标定 q5=0.45 -> 39.2mm
JAW_MAX_WIDTH = 0.039

# 估计器标定参数（eval_v0710 校准集扫描后定版，见 metrics）
Z_PLANE = 0.010
EXTENT_PCT = 99.0
EXTENT_SHRINK = 0.006
GW_SHRINK = 0.006  # 轮廓含侧面投影膨胀，抓取宽度校准收缩
STRIP_HALF = 0.009

# 物体族：矩形并集 (cx, cy, sx, sy) 局部坐标 m + 高度 m；
# disc 用半径。尺寸为桌面常见异形量级（长边 5-9cm）。
FAMILIES = {
    "cube": ([(0, 0, 0.036, 0.036)], 0.036, None),
    "bar": ([(0, 0, 0.072, 0.024)], 0.024, None),
    "plate": ([(0, 0, 0.080, 0.052)], 0.010, None),
    "L": ([(-0.024, 0, 0.024, 0.072),
           (0.0, -0.024, 0.072, 0.024)], 0.024, None),
    "T": ([(0, 0.024, 0.072, 0.024),
           (0, -0.012, 0.024, 0.048)], 0.024, None),
    "dumbbell": ([(-0.026, 0, 0.032, 0.032),
                  (0.026, 0, 0.032, 0.032),
                  (0, 0, 0.028, 0.014)], 0.030, None),
    "disc": ([], 0.024, 0.026),
}


def inside_local(pts, family):
    """局部坐标点是否在物体足迹内（真值评估用）。"""
    rects, _, radius = FAMILIES[family]
    m = np.zeros(len(pts), bool)
    for cx, cy, sx, sy in rects:
        m |= (np.abs(pts[:, 0] - cx) <= sx / 2) & \
             (np.abs(pts[:, 1] - cy) <= sy / 2)
    if radius:
        m |= np.linalg.norm(pts, axis=1) <= radius
    return m


def footprint_local(family, scale=1.0, step=0.0015):
    g = np.arange(-0.06, 0.0601, step)
    xx, yy = np.meshgrid(g, g)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    return pts[inside_local(pts / scale, family)]


def _rot(yaw):
    return np.array([[np.cos(yaw), -np.sin(yaw)],
                     [np.sin(yaw), np.cos(yaw)]])


def set_scan_pose(center_xy, lateral=0.0):
    """运动学 IK 到扫描位（关节限位内钳制）。

    lateral: 沿世界 y 的横向偏移（双视角第二位）。
    返回 (tip, cam, Rc)；估计器用实际相机位姿，不假设到位。
    """
    lim = E.MODEL.jnt_range[:6]
    E.DATA.qpos[:6] = [0, -0.8, -0.3, 1.55, 1.57, E.GRIP_OPEN]
    mujoco.mj_forward(E.MODEL, E.DATA)
    goal = np.array([center_xy[0], center_xy[1] + lateral,
                     SCAN_HEIGHT])
    for _ in range(300):
        dq = E.ik_dq(goal, SCAN_PITCH, gain_p=0.35, max_dq=0.03)
        E.DATA.qpos[:5] = np.clip(
            E.DATA.qpos[:5] + dq[:5],
            lim[:5, 0] + 0.01, lim[:5, 1] - 0.01)
        mujoco.mj_forward(E.MODEL, E.DATA)
        if np.linalg.norm(goal - E.tip_pos()) < 0.003:
            break
    (cam, Rc), _ = ST8.stereo_poses()
    return E.tip_pos(), cam, Rc


def render_mask(center_xy, yaw, family, scale, rng,
                noise=True, occlude=False):
    """合成 mask：足迹点云（顶/中/底三层）投影 splat。

    noise: 2% 像素 dropout + 邻域椒盐假阳性；
    occlude: 随机矩形咬口遮挡（邻近杂物/夹爪遮挡代理）。
    须先 set_scan_pose。返回 bool mask (RES, RES)。
    """
    local = footprint_local(family, scale)
    xy = local @ _rot(yaw).T + np.asarray(center_xy)
    height = FAMILIES[family][1] * scale
    pts = np.vstack([
        np.column_stack([xy, np.full(len(xy), z)])
        for z in (height, height * 0.55, 0.002)])
    (cam, Rc), _ = ST8.stereo_poses()
    pc = (pts - cam) @ Rc
    pc = pc[pc[:, 0] > 0.03]
    u = np.round(RES / 2 + F_PX * pc[:, 1] / pc[:, 0]).astype(int)
    v = np.round(RES / 2 + F_PX * pc[:, 2] / pc[:, 0]).astype(int)
    mask = np.zeros((RES, RES), bool)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u + du, v + dv
            inb = (uu >= 0) & (uu < RES) & (vv >= 0) & (vv < RES)
            mask[vv[inb], uu[inb]] = True
    if noise:
        mask &= rng.random(mask.shape) >= 0.02
        # 椒盐假阳性：物体邻域随机亮点（分割噪声代理）
        vs, us = np.nonzero(mask)
        if len(us):
            k = max(4, len(us) // 60)
            su = np.clip(us[rng.integers(0, len(us), k)]
                         + rng.integers(-14, 15, k), 0, RES - 1)
            sv = np.clip(vs[rng.integers(0, len(vs), k)]
                         + rng.integers(-14, 15, k), 0, RES - 1)
            mask[sv, su] = True
    if occlude:
        vs, us = np.nonzero(mask)
        if len(us) > 40:
            # 从一侧咬掉一块：矩形覆盖 bbox 的随机一侧 25-45%
            u0, u1, v0, v1 = us.min(), us.max(), vs.min(), vs.max()
            side = rng.integers(0, 4)
            frac = rng.uniform(0.25, 0.45)
            if side == 0:
                mask[:, :int(u0 + frac * (u1 - u0))] = False
            elif side == 1:
                mask[:, int(u1 - frac * (u1 - u0)):] = False
            elif side == 2:
                mask[:int(v0 + frac * (v1 - v0)), :] = False
            else:
                mask[int(v1 - frac * (v1 - v0)):, :] = False
    return mask


def _largest_component(mask):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _backproject(us, vs, cam, Rc, z_plane):
    dcam = np.column_stack([np.ones(len(us)),
                            (us - RES / 2) / F_PX,
                            (vs - RES / 2) / F_PX])
    d = dcam @ Rc.T
    t = (z_plane - cam[2]) / d[:, 2]
    return (cam + d * t[:, None])[:, :2]


def _clean_mask(mask):
    """最大连通域 + 闭运算 + 填孔（dropout 孔洞会让内切圆
     clearance 塌陷、误判可抓宽度，冒烟实测）。"""
    m = _largest_component(mask)
    m = ndimage.binary_closing(m, structure=np.ones((3, 3)))
    m = ndimage.binary_fill_holes(m)
    return _largest_component(m)


def _local_jaw(pts, grasp):
    """候选点处选颚口方向：局部条带内宽度最小的方向。

    不能用全局短轴：T 形全局短轴方向局部宽度是横梁长
    72mm，而沿茎部夹只有 24mm。条带半宽 9mm（太宽会把 L/T 另一臂算进宽度）。
    返回 (jaw_yaw, grasp_width)。
    """
    rel = pts - grasp
    best = None
    for theta in np.linspace(0, np.pi, 19)[:-1]:
        d = np.array([np.cos(theta), np.sin(theta)])
        p = np.array([-d[1], d[0]])
        local = np.abs(rel @ p) < STRIP_HALF
        if local.sum() < 10:
            continue
        along = rel[local] @ d
        width = float(np.percentile(along, 99)
                      - np.percentile(along, 1))
        extent_p = float(np.percentile(rel[local] @ p, 99)
                         - np.percentile(rel[local] @ p, 1))
        # 指垫方向材料太少（细颈尖端）加惩罚
        score = width + max(0.0, 0.016 - extent_p)
        if best is None or score < best[0]:
            best = (score, float(theta), width)
    return best[1], best[2]


def _summarize_pts(pts, mask_px, edge_touch, extent_pct, shrink,
                   area_m2=None):
    """足迹点云 -> 形状估计（单视角与多视角并集共用）。"""
    cen = pts.mean(0)
    X = pts - cen
    cov = X.T @ X / len(X)
    w, V = np.linalg.eigh(cov)
    major, minor = V[:, 1], V[:, 0]
    proj = X @ np.column_stack([major, minor])
    lo = 100 - extent_pct
    ext = np.percentile(proj, extent_pct, axis=0) \
        - np.percentile(proj, lo, axis=0)
    length = max(float(ext[0]) - shrink, 0.005)
    width = max(float(ext[1]) - shrink, 0.005)
    if width > length:
        length, width = width, length
        major, minor = minor, major
    aspect = float(np.sqrt(w[1] / max(w[0], 1e-12)))
    yaw = float(np.arctan2(major[1], major[0]) % np.pi)

    # 抓取候选：栅格化足迹（1.5mm）距离变换内切圆半径大、
    # 离质心不太远。L 形质心落在空缺处，候选必须在足迹内。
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
    base = np.minimum(clear[gv, gu], JAW_MAX_WIDTH / 2) \
        - 0.12 * np.linalg.norm(gpts - cen, axis=1)
    # 候选不能只看内切圆：L/T 的拐角/交界处内切圆最大，
    # 但局部宽度超颚口（实测 L/T 可行判对仅 50%/60%）。
    # 取空间分散的 top 候选逐个算局部颚口宽度再打分。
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
        jy, gw = _local_jaw(pts, gpts[idx])
        gw = max(gw - GW_SHRINK, 0.003)
        s = base[idx] - 0.5 * max(0.0, gw - JAW_MAX_WIDTH) \
            - 0.3 * max(0.0, 0.010 - gw)
        if best is None or s > best[0]:
            best = (s, gpts[idx], jy, gw)
    _, grasp, jaw_yaw, grasp_width = best

    if area_m2 is None:
        area_m2 = float(grid.sum() * cell ** 2)
    fill = float(np.clip(area_m2 / max(length * width, 1e-6),
                         0, 1))
    conf = float(np.clip(0.35 + 0.35 * min(aspect - 1, 1.5) / 1.5
                         + 0.3 * min(mask_px / 500, 1.0), 0, 1))
    if edge_touch:
        conf *= 0.5
    return {
        "centroid": cen, "yaw": yaw, "jaw_yaw": jaw_yaw,
        "length": length, "width": width, "aspect": aspect,
        "grasp_point": grasp, "grasp_width": grasp_width,
        "grasp_feasible": bool(grasp_width <= JAW_MAX_WIDTH),
        "fill_ratio": fill, "confidence": conf,
        "edge_touch": bool(edge_touch), "mask_px": int(mask_px),
        "_pts": pts, "_extent_pct": extent_pct, "_shrink": shrink,
    }


def estimate_shape(mask, cam, Rc, z_plane=Z_PLANE,
                   extent_pct=EXTENT_PCT, shrink=EXTENT_SHRINK):
    """mask + 相机位姿 -> 形状估计 dict（无真值输入）。

    yaw 为主轴方向（mod pi）；jaw_yaw 为候选点处局部最窄
    颚口方向，夹爪滚转应对齐此方向。
    """
    m = _clean_mask(mask)
    n = int(m.sum())
    if n < 30:
        return None
    vs, us = np.nonzero(m)
    edge_touch = bool(us.min() <= 1 or us.max() >= RES - 2
                      or vs.min() <= 1 or vs.max() >= RES - 2)
    pts = _backproject(us, vs, cam, Rc, z_plane)
    cam_dist = float(np.linalg.norm(
        np.array([pts[:, 0].mean(), pts[:, 1].mean(), z_plane])
        - cam))
    area = n * (cam_dist / F_PX) ** 2
    return _summarize_pts(pts, n, edge_touch, extent_pct, shrink,
                          area_m2=area)


def fuse_estimates(ests):
    """双/多视角融合：足迹点云并集（2mm 去重）后重估。

    遮挡在不同视角删掉不同部位，并集能补回；简单平均或
    挑单视角都会保留遮挡偏差（冒烟实测主轴误差中位约
    10-14°）。
    """
    ests = [e for e in ests if e is not None]
    if not ests:
        return None
    if len(ests) == 1:
        return ests[0]
    pts = np.vstack([e["_pts"] for e in ests])
    keys = np.round(pts / 0.002).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    union = pts[np.sort(idx)]
    fused = _summarize_pts(
        union, sum(e["mask_px"] for e in ests),
        any(e["edge_touch"] for e in ests),
        ests[0]["_extent_pct"], ests[0]["_shrink"])
    fused["confidence"] = float(min(1.0,
                                    fused["confidence"] + 0.1))
    return fused


def shape_encoding(est):
    """技能观测用形状编码向量（10 维，长度 m）。"""
    off = est["grasp_point"] - est["centroid"]
    return np.array([
        est["length"], est["width"], est["aspect"],
        np.sin(2 * est["yaw"]), np.cos(2 * est["yaw"]),
        off[0], off[1], est["grasp_width"],
        est["fill_ratio"], est["confidence"]])
