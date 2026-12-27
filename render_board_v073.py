"""v0.7.2/0.7.3 夹板静态图：真实渲染验证夹厚度面而非板宽。

左：外景特写（横纹垫夹住 100x70x1.6mm PCB 两面/板边，
板身露出供焊接）；右：腕部相机 v3/v4 原生视角。
运行：MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a \
  python render_board_v073.py
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

import expert_grasp as E
import skills_v07 as SK
import skills_v072 as SK2
import skills_v073 as SK3
from wrist_camera_v3 import camera_pose_v3

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"):
    if os.path.exists(cand):
        FONT = cand
        break


def font(size):
    return ImageFont.truetype(FONT, size)


def render_external(renderer, lookat, dist=0.42, az=35, el=-22):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    renderer.update_scene(E.DATA, camera=cam)
    return renderer.render()


def render_wrist(renderer):
    campos, Rc = camera_pose_v3()
    f, up = Rc[:, 0], -Rc[:, 2]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = campos + f * 0.2
    cam.distance = 0.2
    E.MODEL.vis.global_.fovy = 78
    ext = E.MODEL.stat.extent
    E.MODEL.vis.map.znear = 0.008 / ext
    E.MODEL.vis.map.zfar = 3.0 / ext
    renderer.update_scene(E.DATA, camera=cam)
    E.MODEL.vis.map.znear = 0.01
    E.MODEL.vis.map.zfar = 50.0
    for i in (0, 1):  # 双相机覆盖防自拍杆
        sc = renderer.scene.camera[i]
        sc.pos[:] = campos
        sc.forward[:] = f
        sc.up[:] = up
    return renderer.render()


def main():
    models = SK.load_skill_models("skill_models_v0.7.1.pkl")
    rng = np.random.default_rng(12000)
    spec = SK2.sample_board_spec(rng, size_mm=(100, 70, 1.6))
    # 确定性递板位姿便于看清夹持
    spec["pos_jitter_m"] = 0.0
    spec["normal_jitter_m"] = 0.0
    spec["ang_jitter_deg"] = 0.0
    spec["sway_amp_m"] = 0.0
    cb = SK3.CerebellumV073(models, np.array([0.30, 0.10]), [],
                            rng=np.random.default_rng(1))
    cb.reset(spec["center"][:2], rng=np.random.default_rng(1))
    pres = SK2.BoardPresenter(spec, rng=np.random.default_rng(13000))
    r = cb.grasp_board_air(spec, presenter=pres)
    print("grasp_board", r["status"], "slip_mm",
          round(r.get("board_slip_m", 0) * 1000, 1),
          "q5", round(float(E.DATA.qpos[5]), 3), flush=True)
    # hold 拖到焊接角度锁定
    q_drag = E.DATA.qpos[:6].copy()
    q_drag += np.array([0.35, -0.10, 0.15, -0.20, 0.45, 0.0])
    rh = cb.hold(drag_to_q=q_drag, hold_steps=120)
    print("hold", rh["status"], "slip_mm",
          round(rh.get("board_slip_m", 0) * 1000, 2), flush=True)
    mujoco.mj_forward(E.MODEL, E.DATA)
    board = E.cube_pos()
    q5 = float(E.DATA.qpos[5])

    rend_ext = mujoco.Renderer(E.MODEL, height=480, width=640)
    ext_img = render_external(rend_ext, board, dist=0.30, az=30,
                              el=-20)
    ext2_img = render_external(rend_ext, board, dist=0.24, az=-55,
                               el=-12)
    rend_wr = mujoco.Renderer(E.MODEL, height=480, width=480)
    wrist_img = render_wrist(rend_wr)

    canvas = Image.new("RGB", (1440, 860), (24, 28, 34))
    dr = ImageDraw.Draw(canvas)
    dr.text((28, 18), "笨笨 hold 夹板 · 深横纹橡胶垫夹 PCB 两面"
            "（厚度方向）", font=font(30), fill=(245, 247, 250))
    canvas.paste(Image.fromarray(ext_img).resize((880, 660)),
                 (20, 70))
    wi = Image.fromarray(wrist_img)
    wi = wi.crop((0, 90, wi.width, wi.height - 90))
    canvas.paste(wi.resize((500, 375)), (920, 70))
    ei = Image.fromarray(ext2_img)
    ei = ei.crop((0, 70, ei.width, ei.height - 40))
    canvas.paste(ei.resize((500, 375)), (920, 455))
    dr = ImageDraw.Draw(canvas)
    dr.text((36, 86), "外景：板边插入垫间 15mm，板身露出焊接",
            font=font(21), fill=(255, 255, 255), stroke_width=3,
            stroke_fill=(0, 0, 0))
    dr.text((936, 86), "腕部相机视角（板边居中）", font=font(21),
            fill=(255, 255, 255), stroke_width=3,
            stroke_fill=(0, 0, 0))
    dr.rounded_rectangle([20, 782, 900, 846], 12, fill=(34, 40, 48))
    dr.text((40, 794),
            f"PCB 100x70x1.6mm · 垫间隙 {SK2.pad_gap_mm(q5):.2f}mm"
            f" · q5={q5:.3f} · 横纹沟深1.0mm mu=1.7\n"
            f"夹持滑脱 {r.get('board_slip_m', 0)*1000:.1f}mm · "
            f"hold 滑脱 {rh.get('board_slip_m', 0)*1000:.2f}mm",
            font=font(20), fill=(170, 220, 190), spacing=6)
    out = os.path.join(HERE, "board_clamp_v073.png")
    canvas.save(out)
    print("saved", out, flush=True)
    cb.close()


if __name__ == "__main__":
    main()
