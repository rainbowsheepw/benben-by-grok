"""笨笨腕部合成相机 v3：右手系无镜像 + 刚性支架光轴（根治 v2 两隐患）。

v2 附带发现（2026-12-25 排查，camera_render_investigation.md）：
1. 左右镜像：基底 Rc=[f,r,d] 行列式 -1（左手系），合成图相对
   真实相机左右镜像，真机部署估计器需翻转输入。
2. 光轴非刚性：倾斜方向取世界下方，search 阶段 f 相对
   gripperframe 为 [0.883,0.246,-0.341]，相当于云台；真机
   支架刚性，search 观测与真机有差异。
用户要求现在根治，不留隐患到真机阶段。

v3 定义（安装位置不变，橙盒/支架 geom 不动）：
- cam = tip + R_gripperframe @ [-0.100,-0.050,0]（同 v2，
  颚口后方 10cm、背侧外 5cm）。
- 光轴刚性：f = R @ [cos28, sin28, 0]，全阶段恒定相对位姿，
  倾角取 v2 抓取阶段等效值 28°。
- 右手系：r = -R[:,2] 投影方向，d = f x r，det=+1，
  与真实相机/MuJoCo 原生渲染一致，渲染无需水平翻转。
  相对 v2 仅 u 轴翻转（镜像消除）+ search 阶段光轴刚性化；
  估计器渲染/射线共用同一基底，世界坐标估计不变（抓取阶段）。
- CUBE_AREA_K_V3 重新标定（python wrist_camera_v3.py）。
⚠️ 仍是合成图像，真机需真实图像重训估计器（Sim2Real 清单）。
"""

import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import numpy as np
import expert_grasp as E
import wrist_camera as W

IMG = W.IMG
FOV_DEG = W.FOV_DEG
F_PX = W.F_PX
CAM_LOCAL_V3 = np.array([-0.100, -0.050, 0.000])
EXTRA_TILT_DEG = 28.0
COLORS = dict(W.COLORS)
COLORS["arm"] = (0.12, 0.12, 0.12)
# 标定拟合值（见 --calibrate 输出，2026-12-25）
CUBE_AREA_K_V3 = 3.33

_ARM_VERT_CACHE = None


def camera_pose_v3():
    """返回相机世界位置与旋转矩阵（列：前向 f、右 r、下 d）。

    刚性支架：cam 偏移与光轴方向在 gripperframe 坐标系中恒定，
    全阶段同一相对位姿（真机支架即如此，无云台）。
    f_local = [cos28, sin28, 0]：相对夹爪前向（+x）向 +y 倾 28°，
    与 v2 抓取阶段等效倾角一致（v2 抓取阶段 f 相对坐标恒为
    [0.883, 0.469, 0]）；v2 在 search 阶段倾斜取世界下方导致
    非刚性，v3 取消。
    右手系：r 取 -R[:,2] 方向投影（v2 取 +R[:,2] 导致 det=-1
    左右镜像），d = f x r，r = d x f，det[f,r,d] = +1，
    与真实相机 / MuJoCo 原生渲染一致，无需翻转。
    """
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tip = E.tip_pos()
    cam = tip + R @ CAM_LOCAL_V3
    tilt = np.radians(EXTRA_TILT_DEG)
    f = R @ np.array([np.cos(tilt), np.sin(tilt), 0.0])
    f = f / np.linalg.norm(f)
    r0 = -R[:, 2]
    d = np.cross(f, r0)
    d = d / np.linalg.norm(d)
    r = np.cross(d, f)
    return cam, np.column_stack([f, r, d])


def _arm_points(rng, n_max=3500):
    """腕部/夹爪/活动颚视觉网格顶点（世界坐标），用于遮挡渲染。"""
    global _ARM_VERT_CACHE
    if _ARM_VERT_CACHE is None:
        m = E.MODEL
        items = []
        for gid in range(m.ngeom):
            body = m.body(m.geom_bodyid[gid]).name
            # 只画镜头前方可能入画的夹爪/活动颚；腕部在镜头后方，
            # 画进来会在近平面误遮挡（真实镜头看不到自己后方）
            if body in ("gripper", "moving_jaw_so101_v1") \
                    and m.geom_group[gid] == 2:
                mid = m.geom_dataid[gid]
                adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                items.append((gid, m.mesh_vert[adr:adr + num].astype(float)))
        _ARM_VERT_CACHE = items
    pts = []
    total = sum(len(v) for _, v in _ARM_VERT_CACHE)
    for gid, v in _ARM_VERT_CACHE:
        k = max(200, int(n_max * len(v) / total))
        idx = rng.choice(len(v), size=min(k, len(v)), replace=False)
        R = E.DATA.geom_xmat[gid].reshape(3, 3)
        pts.append(v[idx] @ R.T + E.DATA.geom_xpos[gid])
    return np.vstack(pts)


def render_v3(target_zone, obstacles, rng=None, noise=True):
    """渲染 v3 腕部相机图像（含夹爪遮挡），uint8 (96,96,3)。"""
    rng = rng or np.random.default_rng()
    cam, Rc = camera_pose_v3()
    groups = []
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.55, 26),
                         np.linspace(-0.35, 0.35, 26))
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    groups.append((floor, "floor"))
    th = rng.uniform(0, 2 * np.pi, 140)
    rr = 0.045 * np.sqrt(rng.uniform(0, 1, 140))
    groups.append((np.column_stack([target_zone[0] + rr * np.cos(th),
                                    target_zone[1] + rr * np.sin(th),
                                    np.full(140, 0.003)]), "target"))
    for o in obstacles:
        c = np.array([o["xy"][0], o["xy"][1], o["h"] / 2])
        if o["type"] == "box":
            pts = W._box_points(c, np.array([o["r"], o["r"] * 0.85,
                                             o["h"] / 2]), rng=rng)
        else:
            pts = W._cyl_points(c, o["r"], o["h"], rng=rng)
        groups.append((pts, "obstacle"))
    cube_c = E.cube_pos()
    cube_R = E.DATA.body("cube").xmat.reshape(3, 3)
    local = W._box_points(np.zeros(3), np.full(3, 0.018),
                          n_per_face=60, rng=rng)
    groups.append((local @ cube_R.T + cube_c, "cube"))
    groups.append((_arm_points(rng), "arm"))

    img = np.tile(np.array([0.55, 0.60, 0.66]), (IMG, IMG, 1))
    depth = np.full((IMG, IMG), 1e9)
    light = rng.uniform(0.85, 1.08) if noise else 1.0
    for pts, name in groups:
        rel = pts - cam
        pc = rel @ Rc
        ok = pc[:, 0] > 0.03
        if not ok.any():
            continue
        pc = pc[ok]
        u = np.round(IMG / 2 + F_PX * pc[:, 1] / pc[:, 0]).astype(int)
        v = np.round(IMG / 2 + F_PX * pc[:, 2] / pc[:, 0]).astype(int)
        inb = (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
        u, v, dep = u[inb], v[inb], pc[inb, 0]
        order = np.argsort(-dep)
        u, v, dep = u[order], v[order], dep[order]
        color = np.array(COLORS[name]) * (light if name != "arm" else 1.0)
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


def estimate_v3(img, cube_area_k=None, plane_fusion=True):
    """从 v3 腕部图像估计方块 xyz、目标区 xy、障碍物列表。"""
    k = CUBE_AREA_K_V3 if cube_area_k is None else cube_area_k
    cam, Rc = camera_pose_v3()
    out = {"cube": None, "target": None, "obstacles": []}
    m = _mask(img, "cube")
    n = int(m.sum())
    if n >= 6:
        vs, us = np.nonzero(m)
        d = _ray(cam, Rc, us.mean(), vs.mean())
        dist = k / np.sqrt(n)
        est = cam + d * dist
        # 桌面平面求交融合：方块在桌面时质心射线交 z=0.018 平面
        # 比视面积测距更准（尤其方块在画面边缘被截断/部分遮挡时）；
        # 两者距离接近才采用，避免搬运中方块离桌时误判
        if plane_fusion and d[2] < -0.05:
            t = (0.018 - cam[2]) / d[2]
            if 0 < t < 1.2 and abs(t - dist) < 0.35 * dist:
                est = cam + d * t
        out["cube"] = est
        out["cube_px"] = n
    m = _mask(img, "target")
    if m.sum() >= 6:
        vs, us = np.nonzero(m)
        d = _ray(cam, Rc, us.mean(), vs.mean())
        if d[2] < -0.05:
            t = (0.003 - cam[2]) / d[2]
            if 0 < t < 1.2:
                out["target"] = (cam + d * t)[:2]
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
        t = (0.05 - cam[2]) / d[2]
        if not (0 < t < 1.2):
            continue
        xy = (cam + d * t)[:2]
        ang = (ys.max() - ys.min()) / F_PX
        h = float(np.clip(2 * t * np.tan(ang / 2), 0.03, 0.22))
        out["obstacles"].append({"xy": xy, "h": h, "r": 0.028,
                                 "type": "box", "px": int(len(xs))})
    out["obstacles"].sort(key=lambda o: -o["px"])
    return out


class VisionTrackerV3:
    """v3 腕部视觉跟踪：估计 + 时序平滑 + 遮挡兜底（接口同 v1）。"""

    def __init__(self, target_zone, obstacles):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.obstacles = obstacles
        self.cube_est = None
        self.target_est = None
        self.obs_est = []
        self.cube_vel = np.zeros(3)
        self.rng = np.random.default_rng(7)
        self.last_img = None
        self.plane_fusion = True  # 空中抓取时关（物体不在桌面）

    def update(self, gripper_closed=False):
        img = render_v3(self.target_zone, self.obstacles, rng=self.rng)
        self.last_img = img
        est = estimate_v3(img, plane_fusion=self.plane_fusion)
        prev = self.cube_est
        if est["cube"] is not None:
            if self.cube_est is None:
                self.cube_est = est["cube"]
            else:
                self.cube_est = 0.55 * est["cube"] + 0.45 * self.cube_est
        elif gripper_closed:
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


def projection_report():
    """当前姿态下 v2/v3 相机位姿/光轴/抓取点投影对照。"""
    import wrist_camera_v2 as W2
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tip = E.tip_pos()
    grasp = tip + R @ E.GRASP_LOCAL
    for name, pose_fn in (("v2", W2.camera_pose_v2),
                          ("v3", camera_pose_v3)):
        cam, Rc = pose_fn()
        f = Rc[:, 0]
        pitch = np.degrees(np.arctan2(-f[2], np.hypot(f[0], f[1])))
        rel = grasp - cam
        pc = Rc.T @ rel
        u = IMG / 2 + F_PX * pc[1] / pc[0]
        v = IMG / 2 + F_PX * pc[2] / pc[0]
        print(f"{name}: det={np.linalg.det(Rc):+.3f} "
              f"f_local={np.round(R.T @ f, 3)} "
              f"optical_pitch={pitch:.1f}deg "
              f"grasp_proj=({u:.0f},{v:.0f}) dist={np.linalg.norm(rel):.3f}m")


if __name__ == "__main__":
    import sys
    import mujoco
    import env_v05 as V
    # 先到观测位，再标定/测定位
    rng = np.random.default_rng(42)
    ks, errs, terrs, seen, obs_seen, obs_tot = [], [], [], 0, 0, 0
    for i in range(60):
        cube_xy, target, obstacles = V.random_layout_v05(rng)
        q_des = V.reset_v05(cube_xy, target, obstacles, rng=rng)
        for step in range(80):
            dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH)
            q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
            E.DATA.ctrl[:6] = q_des
            for _ in range(E.STEPS_PER_CTRL):
                mujoco.mj_step(E.MODEL, E.DATA)
        if i == 0:
            projection_report()
        img = render_v3(target, obstacles, rng=rng)
        est = estimate_v3(img, plane_fusion=self.plane_fusion)
        obs_seen += len(est["obstacles"])
        obs_tot += len(obstacles)
        if est["cube"] is not None:
            seen += 1
            cam, _ = camera_pose_v3()
            true_dist = np.linalg.norm(
                np.array([cube_xy[0], cube_xy[1], 0.018]) - cam)
            ks.append(true_dist * np.sqrt(est["cube_px"]))
            errs.append(np.linalg.norm(est["cube"][:2] - cube_xy))
        if est["target"] is not None:
            terrs.append(np.linalg.norm(est["target"] - target))
    print(f"方块可见 {seen}/60, xy 定位误差均值 {np.mean(errs)*100:.2f}cm "
          f"中位 {np.median(errs)*100:.2f}cm; "
          f"目标区误差均值 {np.mean(terrs)*100:.2f}cm "
          f"(n={len(terrs)}); 障碍检出 {obs_seen}/{obs_tot}")
    if ks:
        print(f"CUBE_AREA_K 拟合: median={np.median(ks):.3f} "
              f"mean={np.mean(ks):.3f} std={np.std(ks):.3f} "
              f"(当前常数 {CUBE_AREA_K_V3})")
    if "--calibrate" in sys.argv and ks:
        print(f"建议 CUBE_AREA_K_V3 = {np.median(ks):.3f}")
