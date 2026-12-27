"""笨笨 v0.7.2 场景生成：颚指橡胶垫（夹薄板厚度面）。

背景（用户质问 hold 夹电路板为什么不能设计夹板厚度）：
v0.7 hold 评估把 100x70x8mm 板平放、厚度竖直，而夹爪沿水平
切向闭合，等于夹 70-100mm 板宽，必然滑脱。真实场景应夹板
的两面（厚度方向，标准 PCB 1.6mm）/板边。

颚口几何实测（gripperframe，x=前向，z=颚口张开方向）：
- 视觉网格：固定颚内侧面 z≈-2..0mm（指尖 0），活动颚指尖
  q5=-0.175（全闭合）时内侧 z=1.9mm，视觉最小间隙 1.9mm；
  q5=0 时指尖间隙 15.8mm，q5=0.85 时 >75mm（楔形颚）。
- 碰撞胶囊代理（半径 9mm）：固定颚内侧 z=+1.9mm（比视觉
  凸出 2-4mm），活动颚指尖全闭合内侧 z=5.9mm，代理最小
  间隙 4.0mm —— 1.6mm PCB 在代理里根本夹不住，代理比真机钝。

v0.7.2 硬件设计修正（真实可打印/可贴）：
1. 固定颚指胶囊后移 2mm，内侧 z=-0.1mm，与视觉网格对齐。
2. 两颚指尖内侧各贴一块橡胶垫 18(x) x 22(y) x 2.2(z)mm：
   固定垫内侧面 gf z=+0.8mm；活动垫在 q5=-0.12 时内侧面
   gf z=+2.4mm 且与固定垫平行 —— 间隙恰 1.6mm（标准 PCB）。
   垫面覆盖指尖 18mm 板边插入深度，夹持面积 18x22mm，
   抗焊接扰动力矩；垫摩擦 1.2（橡胶-FR4 量级，非方块的 4.0
   仿真补偿），solimp 偏软模拟橡胶压缩。
3. 可夹厚度：q5 行程内间隙约 0.8mm(q5=-0.133) 到
   3.2mm(q5=-0.093) 常用 PCB 厚均可，理论上限受张开间隙
   与板边插入深度限制（>10mm 厚板应改夹板宽/方块模式）。

生成 so101_collision_v072.xml + scene_v072.xml；旧场景不改。
方块模式与 v0.7.1 完全同协议（垫对 36mm 方块只减少约
3.5mm 有效间隙，q5 持物角约 +0.05rad，组合链回归验证）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import numpy as np
import mujoco
import expert_grasp as E

HERE = os.path.dirname(os.path.abspath(__file__))
Q5_CLAMP = -0.12          # 1.6mm PCB 夹紧时活动颚角
PAD_HALF = np.array([0.009, 0.011, 0.0011])   # 18x22x2.2mm
PAD_CENTER_GF = {         # gripperframe 坐标（米）
    "gripper": np.array([-0.009, 0.0, -0.0003]),        # 内侧 z=+0.8mm
    "moving_jaw_so101_v1": np.array([-0.009, 0.0, 0.0035]),  # 内侧 z=+2.4mm
}


def pad_local(body_name):
    """把期望的 gripperframe 垫位姿换算到 body 局部坐标。"""
    R_gf = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tip = E.tip_pos()
    center_w = tip + R_gf @ PAD_CENTER_GF[body_name]
    bid = E.MODEL.body(body_name).id
    R_b = E.DATA.xmat[bid].reshape(3, 3)
    center_l = R_b.T @ (center_w - E.DATA.xpos[bid])
    R_l = R_b.T @ R_gf
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_l.ravel())
    return center_l, quat


def main():
    # 到抓取姿态、q5=夹紧角，量相对变换（只依赖 q5）
    E.reset_episode(np.array([0.28, 0.08]))
    q_des = E.DATA.qpos[:6].copy()
    for _ in range(150):
        dq = E.ik_dq(E.grasp_tip(np.array([0.28, 0.08, 0.018])),
                     E.GRASP_PITCH, gain_p=0.5, max_dq=0.05)
        dq[5] = np.clip(Q5_CLAMP - E.DATA.qpos[5], -0.08, 0.08)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        E.DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(E.MODEL, E.DATA)
    E.DATA.qpos[5] = Q5_CLAMP
    mujoco.mj_forward(E.MODEL, E.DATA)

    pads = {}
    for body, name in [("gripper", "pad_fixed_jaw"),
                       ("moving_jaw_so101_v1", "pad_moving_jaw")]:
        c, quat = pad_local(body)
        pads[name] = (
            f'        <geom name="{name}" type="box" group="2" '
            f'pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" '
            f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}" '
            f'size="{PAD_HALF[0]} {PAD_HALF[1]} {PAD_HALF[2]}" '
            f'rgba="0.12 0.12 0.14 1" friction="1.2 0.05 0.001" '
            f'condim="4" solref="0.01 1" solimp="0.9 0.95 0.001"/>\n')
        print(name, "local pos", np.round(c * 1000, 2), "mm quat",
              np.round(quat, 4))

    with open(os.path.join(HERE, "so101_collision_fixed.xml")) as f:
        xml = f.read()
    # 1) 固定颚指胶囊后移 2mm 与视觉内侧面对齐
    old = 'fromto="-0.015 0 -0.100 -0.015 0 -0.045"'
    assert old in xml
    xml = xml.replace(old, 'fromto="-0.017 0 -0.100 -0.017 0 -0.045"')
    # 2) 插入橡胶垫
    for anchor, name in [("col_fixed_jaw_finger", "pad_fixed_jaw"),
                         ("col_moving_jaw_finger", "pad_moving_jaw")]:
        lines = xml.splitlines(keepends=True)
        for i, ln in enumerate(lines):
            if f'name="{anchor}"' in ln:
                lines.insert(i + 1, pads[name])
                break
        else:
            raise RuntimeError(anchor)
        xml = "".join(lines)
    header = ("<!-- v0.7.2: 颚指橡胶垫（夹 PCB 厚度面）+ 固定颚胶囊"
              "与视觉对齐，见 make_scene_v072.py。 -->\n")
    xml = xml.replace("<mujoco", header + "<mujoco", 1)
    with open(os.path.join(HERE, "so101_collision_v072.xml"), "w") as f:
        f.write(xml)

    with open(os.path.join(HERE, "scene_v05_fixed.xml")) as f:
        scene = f.read()
    scene = scene.replace("benben_v05_fixed_scene", "benben_v072_scene")
    scene = scene.replace("so101_collision_fixed.xml",
                          "so101_collision_v072.xml")
    with open(os.path.join(HERE, "scene_v072.xml"), "w") as f:
        f.write(scene)
    print("written so101_collision_v072.xml scene_v072.xml")


if __name__ == "__main__":
    main()
