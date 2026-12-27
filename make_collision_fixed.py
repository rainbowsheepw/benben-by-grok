"""生成 so101_collision_fixed.xml：碰撞代理修复版 SO-101 模型。

问题：官方模型碰撞 geom 与视觉 mesh 相同，MuJoCo 对 mesh 碰撞取
凸包，打印件凹槽/夹爪开口被填满 -> 不可见的碰撞体积放大；
底座 4 个视觉部件无碰撞 geom；模型无相机实体。

修复（视觉 geom 原样保留）：
- 每个碰撞 mesh 沿 body 坐标系最长轴切成 1-4 段，每段用该段
  顶点 AABB 的盒体代理（AABB 分解，近似凸分解）。盒体完整覆盖
  该段顶点，但不再跨段填凹口。
- 底座视觉部件同样生成盒体碰撞代理。
- gripper body 内加入腕部相机支架示意 geom（小盒，参与碰撞）
  与 wrist_camera site，位置与 wrist_camera_v2.CAM_LOCAL_V2 对应
  （固定颚外侧上方，见 wrist_camera_v2.py）。

用法：python make_collision_fixed.py
输出：so101_collision_fixed.xml（meshdir 指向官方 assets）
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import re
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "so101-upstream", "Simulation", "SO101",
                   "so101_new_calib.xml")
DST = os.path.join(HERE, "so101_collision_fixed.xml")

# 相机在 gripperframe 坐标系中的位置（与 wrist_camera_v2 一致）
CAM_LOCAL_V2 = np.array([-0.100, -0.050, 0.000])


def geom_verts_body(gid):
    """碰撞/视觉 mesh 顶点在所属 body 坐标系下的坐标。"""
    m, d = E.MODEL, E.DATA
    bid = m.geom_bodyid[gid]
    mid = m.geom_dataid[gid]
    adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    v = m.mesh_vert[adr:adr + num].astype(float)
    R = d.geom_xmat[gid].reshape(3, 3)
    w = v @ R.T + d.geom_xpos[gid]
    Rb = d.xmat[bid].reshape(3, 3)
    return (w - d.xpos[bid]) @ Rb


# 代理盒收缩系数：AABB 切片仍比真实曲面饱满，夹爪处过盈会把
# 方块挤飞（实测 max_cube_z 达 0.47m），故按部位收缩
SHRINK = {"gripper": 0.82, "moving_jaw_so101_v1": 0.78, "wrist": 0.92,
          "lower_arm": 0.95, "upper_arm": 0.95, "shoulder": 0.95,
          "base": 0.97}


def slice_boxes(verts, max_seg_len=0.035, shrink=1.0):
    """沿最长轴切片，返回 [(center, half_extents)]，覆盖全部顶点。"""
    lo, hi = verts.min(0), verts.max(0)
    ext = hi - lo
    axis = int(np.argmax(ext))
    n = int(np.clip(np.ceil(ext[axis] / max_seg_len), 1, 4))
    edges = np.linspace(lo[axis], hi[axis], n + 1)
    boxes = []
    for i in range(n):
        sel = (verts[:, axis] >= edges[i]) & \
              (verts[:, axis] <= edges[i + 1] if i == n - 1
               else verts[:, axis] < edges[i + 1])
        if sel.sum() < 3:
            continue
        slo, shi = verts[sel].min(0), verts[sel].max(0)
        # 切片方向用整段范围，避免段间缝隙
        slo[axis], shi[axis] = edges[i], edges[i + 1]
        center = (slo + shi) / 2
        half = np.maximum((shi - slo) / 2 * shrink, 0.003)
        boxes.append((center, half))
    return boxes


def box_xml(name, center, half, rgba="0.2 0.2 0.2 0.25"):
    return (f'<geom name="{name}" type="box" group="3" '
            f'pos="{center[0]:.5f} {center[1]:.5f} {center[2]:.5f}" '
            f'size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}" '
            f'rgba="{rgba}"/>')


def main():
    # 任意位姿下计算 body 坐标系顶点（与位姿无关）
    rng = np.random.default_rng(0)
    c, t, o = V.random_layout_v05(rng)
    V.reset_v05(c, t, o, rng=np.random.default_rng(1))
    m = E.MODEL

    # body 名 -> 代理盒 XML 列表（按官方 XML 中 body 出现顺序插入）
    proxies = {}
    stats = []
    for gid in range(m.ngeom):
        bid = m.geom_bodyid[gid]
        body = m.body(bid).name
        if body in ("world", "cube"):
            continue
        is_collision = m.geom_group[gid] == 3
        is_base_visual = body == "base" and m.geom_group[gid] == 2
        if not (is_collision or is_base_visual):
            continue
        verts = geom_verts_body(gid)
        boxes = slice_boxes(verts, shrink=SHRINK.get(body, 1.0))
        mesh_name = m.mesh(m.geom_dataid[gid]).name
        vol_proxy = sum(8 * np.prod(h) for _, h in boxes)
        vol_aabb = float(np.prod(verts.max(0) - verts.min(0)))
        stats.append((body, mesh_name, len(boxes), vol_proxy, vol_aabb))
        for j, (center, half) in enumerate(boxes):
            # 颚指段不用盒体（盒角会卡住/挤飞方块，策略搬运跌至
            # 6-10%），改用下方胶囊体；只保留颚基座段盒体
            if mesh_name == "wrist_roll_follower_so101_v1" \
                    and center[2] < -0.04:
                continue
            if mesh_name == "moving_jaw_so101_v1" and center[1] < -0.03:
                continue
            proxies.setdefault(body, []).append(
                box_xml(f"col_{body}_{mesh_name}_{j}", center, half))

    # 颚指胶囊体：固定颚指沿 gripper body z 向，活动颚指沿其 body
    # y 向；半径 9mm，内侧面与原网格内侧面大致对齐
    proxies.setdefault("gripper", []).append(
        '<geom name="col_fixed_jaw_finger" type="capsule" group="3" '
        'fromto="-0.015 0 -0.100 -0.015 0 -0.045" size="0.009" '
        'rgba="0.2 0.2 0.2 0.25"/>')
    proxies.setdefault("moving_jaw_so101_v1", []).append(
        '<geom name="col_moving_jaw_finger" type="capsule" group="3" '
        'fromto="0 -0.078 0.019 0 -0.010 0.019" size="0.009" '
        'rgba="0.2 0.2 0.2 0.25"/>')

    # 相机支架：gripperframe -> gripper body 坐标
    site = E.DATA.site("gripperframe")
    gripper_bid = m.body("gripper").id
    Rb = E.DATA.xmat[gripper_bid].reshape(3, 3)
    Rs = site.xmat.reshape(3, 3)
    cam_world = site.xpos + Rs @ CAM_LOCAL_V2
    cam_body = (cam_world - E.DATA.xpos[gripper_bid]) @ Rb
    # 支架臂：从固定颚背面（gripperframe y=-0.028 面）伸到相机
    bracket_local = np.array([-0.100, -0.039, 0.000])
    bracket_world = site.xpos + Rs @ bracket_local
    bracket_body = (bracket_world - E.DATA.xpos[gripper_bid]) @ Rb
    proxies.setdefault("gripper", []).append(
        f'<geom name="wrist_camera_head" type="box" group="3" '
        f'pos="{cam_body[0]:.5f} {cam_body[1]:.5f} {cam_body[2]:.5f}" '
        f'size="0.014 0.014 0.010" rgba="0.05 0.05 0.05 1"/>')
    proxies["gripper"].append(
        f'<geom name="wrist_camera_bracket" type="box" group="2" '
        f'contype="0" conaffinity="0" '
        f'pos="{bracket_body[0]:.5f} {bracket_body[1]:.5f} '
        f'{bracket_body[2]:.5f}" size="0.010 0.006 0.008" '
        f'rgba="0.15 0.15 0.15 1"/>')
    proxies["gripper"].append(
        f'<site name="wrist_camera" group="3" '
        f'pos="{cam_body[0]:.5f} {cam_body[1]:.5f} {cam_body[2]:.5f}" '
        f'size="0.006" rgba="1 0 0 1"/>')

    with open(SRC) as f:
        xml = f.read()
    xml = xml.replace('meshdir="assets"',
                      'meshdir="../so101-upstream/Simulation/SO101/assets"')
    xml = xml.replace('model="so101_new_calib"',
                      'model="so101_collision_fixed"')
    # 删除全部官方碰撞 mesh geom（class="collision"）
    xml, n_removed = re.subn(
        r'\s*<geom type="mesh" class="collision"[^/]*/>', '', xml)
    print(f"removed {n_removed} official collision mesh geoms")

    # 在每个 body 的视觉 geom 后插入代理盒：定位 body 起始标签，
    # 插入到该 body 第一个子 body 或 </body> 之前太复杂；
    # 改为插入到 body 标签后（inertial 之前亦可，MuJoCo 不介意顺序，
    # 但 inertial 必须在 body 内任意位置均可）。
    for body, items in proxies.items():
        pat = re.compile(r'(<body name="' + re.escape(body) + r'"[^>]*>)')
        block = "\n        <!-- 碰撞代理（AABB 分解，见 make_collision_fixed.py） -->\n        " \
            + "\n        ".join(items)
        xml, cnt = pat.subn(r'\1' + block.replace('\\', '\\\\'), xml, count=1)
        assert cnt == 1, body
        print(body, len(items), "proxy geoms")

    # 相邻连杆的打印件本就嵌套装配，AABB 代理会互相重叠自碰撞
    # 锁死关节；排除相邻 body 自碰撞（与障碍/方块/桌面碰撞不受影响）
    excludes = "".join(
        f'    <exclude body1="{a}" body2="{b}"/>\n'
        for a, b in [("base", "shoulder"), ("shoulder", "upper_arm"),
                     ("upper_arm", "lower_arm"), ("lower_arm", "wrist"),
                     ("wrist", "gripper"),
                     ("gripper", "moving_jaw_so101_v1")])
    xml = xml.replace("</mujoco>",
                      "  <contact>\n" + excludes + "  </contact>\n</mujoco>")

    header = ("<!-- 由 make_collision_fixed.py 生成：视觉网格与官方一致，"
              "碰撞改为 AABB 分解盒代理 + 底座碰撞 + 腕部相机支架。 -->\n")
    xml = xml.replace("<mujoco", header + "<mujoco", 1)
    with open(DST, "w") as f:
        f.write(xml)
    print("written", DST)
    print(f"{'body':22s} {'mesh':34s} {'boxes':>5s} {'proxy_vol':>10s} {'aabb_vol':>10s}")
    for body, mesh, nb, vp, va in stats:
        print(f"{body:22s} {mesh:34s} {nb:5d} {vp:10.2e} {va:10.2e}")
    print("camera body-local pos", np.round(cam_body, 4))


if __name__ == "__main__":
    main()
