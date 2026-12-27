"""生成 v0.7.3 场景：深横纹橡胶垫（用户 2026-12-26 补充要求）。

设计（真机可复刻：3D 打印/硅胶翻模横纹垫粘贴颚面）：
- 垫总厚 2.2mm（同 v0.7.2 光滑垫，颚口几何不变，1.6mm PCB
  接触 q5=-0.120 不变）：底垫 1.2mm + 横纹凸条 1.0mm。
- 深横纹：凸条沿颚面 y 向（gf y，颚宽方向）成条，沿 gf x
  （滑脱/抽出方向）等距排列 4 条，条宽 2.2mm、间距 4.4mm、
  沟深 1.0mm。横纹方向垂直于主要滑脱方向（物体沿 gf x 被
  抽出/蠕变），凸条形成机械咬合防滑脱；gf y 向滑移靠橡胶
  高摩擦。
- 等效摩擦：橡胶-PLA/FR4/木实测静摩擦约 0.8-1.5，深横纹
  咬合等效可达 1.5-2.2。名义 mu=1.7（skills_v073 运行时
  设定），域随机化 mu 1.2-2.2（磨损/材质/温度差异）。
  对比：v0.7.2 光滑垫 mu=1.2；无垫原颚面 mu=4.0 为仿真
  补偿（非物理），v0.7.3 起以横纹垫等效摩擦为物理依据。
- 凸条内表面与 v0.7.2 垫内表面共面（固定侧 z=+0.8mm、
  活动侧 q5=-0.12 时 z=+2.4mm），夹板几何标定不变。

生成：so101_collision_v073.xml + scene_v073.xml。
旧文件不删。
"""
import os
import re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# gf 坐标系垫几何（与 v0.7.2 一致）
PAD_X, PAD_Y = -0.009, 0.0          # 垫中心 gf
PAD_HALF_X, PAD_HALF_Y = 0.009, 0.011
BASE_HALF_Z = 0.0006                # 底垫半厚 0.6mm（总 1.2）
RIDGE_HALF_Z = 0.0005               # 凸条半高 0.5mm（总 1.0）
RIDGE_HALF_X = 0.0011               # 条宽 2.2mm
RIDGE_XS = [-0.0066, -0.0022, 0.0022, 0.0066]  # 相对垫中心
FIXED_FACE_Z = 0.0008
MOVING_FACE_Z = 0.0024              # q5=-0.12 时


def gf_to_body(pos_gf, body):
    """gf 坐标 -> body 局部坐标（借 v0.7.2 标定变换反推）。

    v0.7.2: pad_fixed gf [-0.009,0,-0.0003] -> gripper 局部
    [-0.008200,-0.000218,-0.089127], quat [s,0,s,0]。
    pad_moving gf [-0.009,0,0.0035] (q5=-0.12) -> moving_jaw
    局部 [-0.016555,-0.068200,0.019018]。
    变换为刚体：用两组已知对应点 + 轴向关系求解。
    """
    # gripperframe 在 gripper body 中: pos [-0.0079,-0.000218,-0.098127]
    # quat [0.7071,0,0.7071,0] => R_gf->gripper: gf x->gripper -z?
    # 由 v0.7.2 标定脚本同法：直接用 mujoco FK 数值求逆变换。
    raise NotImplementedError


def main():
    import mujoco
    os.environ["BENBEN_SCENE"] = "scene_v072.xml"
    import expert_grasp as E

    m, d = E.MODEL, E.DATA
    # 在 q5=-0.12、标准抓取姿态下求 gf->body 刚体变换
    q = np.array([0.0, -0.6, 0.9, -0.5, -1.5708, -0.12])
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    R_gf = d.site("gripperframe").xmat.reshape(3, 3)
    tip = E.tip_pos()

    def to_local(pos_gf, body_name):
        world = tip + R_gf @ np.asarray(pos_gf, float)
        b = m.body(body_name).id
        R_b = d.xmat[b].reshape(3, 3)
        return R_b.T @ (world - d.xpos[b]), R_b.T @ R_gf

    def quat_of(R):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        return quat

    geoms = {"gripper": [], "moving_jaw_so101_v1": []}
    # 固定侧：底垫中心 z = face - ridge_h - base_half
    for side, body, face_z, tag in (
            ("fixed", "gripper", FIXED_FACE_Z, "pad_fixed"),
            ("moving", "moving_jaw_so101_v1", MOVING_FACE_Z,
             "pad_moving")):
        sgn = -1.0 if side == "fixed" else +1.0
        # 底垫：内表面在 face_z - sgn*ridge_total 处向外延伸
        base_cz = face_z + sgn * (0.0010 + BASE_HALF_Z)
        pos, R = to_local([PAD_X, PAD_Y, base_cz], body)
        geoms[body].append(
            f'<geom name="{tag}_base" type="box" '
            f'size="{PAD_HALF_X} {PAD_HALF_Y} {BASE_HALF_Z}" '
            f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
            f'quat="{quat_of(R)[0]:.6f} {quat_of(R)[1]:.6f} '
            f'{quat_of(R)[2]:.6f} {quat_of(R)[3]:.6f}" '
            f'group="2" contype="1" conaffinity="1" condim="4" '
            f'friction="1.7 0.05 0.001" solref="0.01 1" '
            f'solimp="0.9 0.95 0.001" rgba="0.12 0.12 0.14 1"/>')
        for i, dx in enumerate(RIDGE_XS):
            ridge_cz = face_z + sgn * RIDGE_HALF_Z
            pos, R = to_local([PAD_X + dx, PAD_Y, ridge_cz], body)
            geoms[body].append(
                f'<geom name="{tag}_ridge{i}" type="box" '
                f'size="{RIDGE_HALF_X} {PAD_HALF_Y} {RIDGE_HALF_Z}" '
                f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
                f'quat="{quat_of(R)[0]:.6f} {quat_of(R)[1]:.6f} '
                f'{quat_of(R)[2]:.6f} {quat_of(R)[3]:.6f}" '
                f'group="2" contype="1" conaffinity="1" condim="4" '
                f'friction="1.7 0.05 0.001" solref="0.01 1" '
                f'solimp="0.9 0.95 0.001" rgba="0.16 0.16 0.18 1"/>')

    with open(os.path.join(HERE, "so101_collision_v072.xml")) as f:
        xml = f.read()
    # 删除旧光滑垫 geom 行
    xml = re.sub(r'\s*<geom name="pad_(fixed|moving)_jaw"[^/]*/>',
                 "", xml)
    # 插入新垫：固定侧插到 gripper body 内 pad 注释处，
    # 活动侧插到 moving_jaw body 内。锚点用 wrist_camera_head
    # 与 moving jaw 碰撞胶囊名。
    fixed_xml = "\n            ".join(geoms["gripper"])
    moving_xml = "\n            ".join(geoms["moving_jaw_so101_v1"])
    # 固定侧锚点：wrist_camera_head geom 之前
    xml = xml.replace('<geom name="wrist_camera_head"',
                      fixed_xml + '\n            <geom '
                      'name="wrist_camera_head"', 1)
    # 活动侧锚点：moving_jaw 碰撞胶囊之后找其 body 结束前，
    # 用活动颚手指胶囊行定位
    mrow = re.search(r'(<geom name="[^"]*moving[^"]*"[^/]*/>)', xml)
    assert mrow, "moving jaw geom anchor not found"
    xml = xml[:mrow.end()] + "\n            " + moving_xml \
        + xml[mrow.end():]
    xml = xml.replace("v0.7.2", "v0.7.3")
    with open(os.path.join(HERE, "so101_collision_v073.xml"),
              "w") as f:
        f.write(xml)

    with open(os.path.join(HERE, "scene_v072.xml")) as f:
        scene = f.read()
    scene = scene.replace("so101_collision_v072.xml",
                          "so101_collision_v073.xml")
    scene = scene.replace("v0.7.2", "v0.7.3")
    with open(os.path.join(HERE, "scene_v073.xml"), "w") as f:
        f.write(scene)
    print("scene_v073.xml generated; pad geoms:",
          len(geoms["gripper"]) + len(geoms["moving_jaw_so101_v1"]))


if __name__ == "__main__":
    main()
