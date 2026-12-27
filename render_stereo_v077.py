"""双目静态图证据：悬停/闭合夹爪/搬运三阶段左右目真实渲染拼图
+ 分割量化（大臂/底座入画像素、方块像素占比随接近变化）。

运行：MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a \
  python render_stereo_v077.py
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v076 as SK6
import wrist_stereo_v077 as ST
import wrist_camera_v3 as W3
W3.CAM_LOCAL_V3 = ST.CAM_LOCAL_L.copy()
import layout_simple as L

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
BASELINE = 0.06
BODY_NAMES = ["base", "shoulder", "upper_arm", "lower_arm",
              "wrist", "gripper", "moving_jaw_so101_v1", "cube"]


def font(size):
    return ImageFont.truetype(FONT, size)


def render_eye(renderer, cam_pos, Rc, segmentation=False):
    f, up = Rc[:, 0], -Rc[:, 2]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = cam_pos + f * 0.2
    cam.distance = 0.2
    E.MODEL.vis.global_.fovy = 78
    ext = E.MODEL.stat.extent
    E.MODEL.vis.map.znear = 0.008 / ext
    E.MODEL.vis.map.zfar = 3.0 / ext
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[[0, 2]] = 1
    # 隐藏自身相机头/支架占位 geom（真机镜头齐平支架不入画）
    for nm in ("wrist_camera_head", "wrist_camera_bracket"):
        E.MODEL.geom_rgba[E.MODEL.geom(nm).id][3] = 0.0
    renderer.update_scene(E.DATA, camera=cam, scene_option=opt)
    E.MODEL.vis.map.znear = 0.01
    E.MODEL.vis.map.zfar = 50.0
    for i in (0, 1):
        sc = renderer.scene.camera[i]
        sc.pos[:] = cam_pos
        sc.forward[:] = f
        sc.up[:] = up
    if segmentation:
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        return seg
    return renderer.render()


def seg_stats(seg):
    """seg: (h,w,2) geomid/type。统计各 body 入画像素。"""
    gid = seg[:, :, 0]
    out = {}
    for name in BODY_NAMES:
        bid = E.MODEL.body(name).id
        gids = [g for g in range(E.MODEL.ngeom)
                if E.MODEL.geom_bodyid[g] == bid
                and E.MODEL.geom_group[g] in (0, 2)]
        out[name] = int(np.isin(gid, gids).sum()) if gids else 0
    out["camera_bracket"] = int(
        (gid == E.MODEL.geom("wrist_camera_bracket").id).sum())
    out["total_px"] = int(gid.size)
    return out


def main():
    models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
    # 找一集成功 grasp_air，记录三阶段 qpos
    frames = {}
    for ep in range(12):
        rng = np.random.default_rng(8000)
        specs = []
        for i in range(ep + 1):
            cube_xy, tgt, obs = L.simple_layout(rng)
            ac = G.sample_air_cube(rng)
            specs.append((tgt, obs, ac))
        tgt, obs, ac = specs[-1]
        rec = []

        def record(step, stage, dq, cb, vision, o):
            rec.append((stage, E.DATA.qpos.copy()))

        cb = SK6.CerebellumV076(models, tgt, obs, record=record,
                                rng=np.random.default_rng(8000 + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(8000 + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            if r["status"] != "success":
                continue
            # 搬运一帧：carry_air_air 到另一空中位
            dest = ac["pos"] + np.array([-0.05, 0.08, 0.03])
            cb.carry_air_air(dest, 50.0)
        finally:
            cb.close()
        stages = [s for s, _ in rec]
        def pick(stage, frac):
            idx = [i for i, s in enumerate(stages) if s == stage]
            if not idx:
                return None
            return rec[idx[int(frac * (len(idx) - 1))]][1]
        frames = {"悬停对准": pick("advance", 0.15),
                  "闭合夹爪": pick("close", 0.85),
                  "搬运": pick("carry", 0.6)}
        if all(v is not None for v in frames.values()):
            print("episode", ep, "ok", flush=True)
            break
    renderer = mujoco.Renderer(E.MODEL, height=480, width=480)
    tiles, stats = [], {}
    for label, qpos in frames.items():
        E.DATA.qpos[:] = qpos
        mujoco.mj_forward(E.MODEL, E.DATA)
        (cam_l, Rc), (cam_r, _) = ST.stereo_poses(BASELINE)
        row = []
        stats[label] = {}
        for eye, cam in (("左目", cam_l), ("右目", cam_r)):
            img = render_eye(renderer, cam, Rc)
            seg = render_eye(renderer, cam, Rc, segmentation=True)
            stats[label][eye] = seg_stats(seg)
            im = Image.fromarray(img)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 480, 34], fill=(0, 0, 0))
            d.text((10, 6), f"{label} · {eye}（基线6cm）",
                   font=font(20), fill=(255, 255, 255))
            row.append(im)
        tiles.append(row)
        print(label, json.dumps(stats[label]), flush=True)
    sheet = Image.new("RGB", (960, 1440))
    for i, row in enumerate(tiles):
        sheet.paste(row[0], (0, i * 480))
        sheet.paste(row[1], (480, i * 480))
    out_png = os.path.join(HERE, "stereo_check_v077.png")
    sheet.save(out_png)
    json.dump(stats, open(os.path.join(
        HERE, "stereo_check_v077.json"), "w"),
        ensure_ascii=False, indent=2)
    print("saved", out_png, flush=True)


if __name__ == "__main__":
    main()
