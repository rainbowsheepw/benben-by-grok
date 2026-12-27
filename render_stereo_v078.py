"""v0.7.8 双目静态图证据 + 原生渲染验收（用户返工要求）。

三阶段（悬停对准/闭合夹爪/搬运）左右目真实渲染拼图，
并对多集采样帧用原生分割渲染统计硬指标（新挂载 vs 旧
不对称 6cm 同帧对照）：
- 共同完整入画率：方块在左右目同时完整入画（seg mask
  bbox 距边>=8px@480、不被夹爪遮挡：可见像素/隐藏夹爪
  后无遮挡像素 >=0.8）
- 夹爪本体像素占比（gripper+moving_jaw）/眼/阶段
- 大臂/底座/肩/前臂/腕入画像素（须 0）
运行：MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a \
  python render_stereo_v078.py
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
import skills_v078 as SK8
import wrist_stereo_v078 as ST
from scan_air_v076 import make_specs, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
BODY_NAMES = ["base", "shoulder", "upper_arm", "lower_arm",
              "wrist", "gripper", "moving_jaw_so101_v1", "cube"]
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")


def font(size):
    return ImageFont.truetype(FONT, size)


def render_eye(renderer, cam_pos, Rc, segmentation=False,
               hide_gripper=False):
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
    hidden = []
    for nm in ("wrist_camera_head", "wrist_camera_bracket"):
        gid = E.MODEL.geom(nm).id
        hidden.append((gid, E.MODEL.geom_rgba[gid][3]))
        E.MODEL.geom_rgba[gid][3] = 0.0
    if hide_gripper:
        for body in ("gripper", "moving_jaw_so101_v1"):
            bid = E.MODEL.body(body).id
            for g in range(E.MODEL.ngeom):
                if E.MODEL.geom_bodyid[g] == bid:
                    hidden.append((g, E.MODEL.geom_rgba[g][3]))
                    E.MODEL.geom_rgba[g][3] = 0.0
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
        out = seg
    else:
        out = renderer.render()
    for gid, a in hidden:
        E.MODEL.geom_rgba[gid][3] = a
    return out


def seg_stats(seg):
    gid = seg[:, :, 0]
    out = {}
    for name in BODY_NAMES:
        bid = E.MODEL.body(name).id
        gids = [g for g in range(E.MODEL.ngeom)
                if E.MODEL.geom_bodyid[g] == bid
                and E.MODEL.geom_group[g] in (0, 2)]
        out[name] = int(np.isin(gid, gids).sum()) if gids else 0
    out["total_px"] = int(gid.size)
    # 方块 bbox 距边
    cube_gids = [g for g in range(E.MODEL.ngeom)
                 if E.MODEL.geom_bodyid[g] == E.MODEL.body("cube").id
                 and E.MODEL.geom_group[g] in (0, 2)]
    m = np.isin(gid, cube_gids)
    if m.sum() >= 20:
        vs, us = np.nonzero(m)
        h, w = gid.shape
        out["cube_margin_px"] = int(min(
            us.min(), w - 1 - us.max(), vs.min(), h - 1 - vs.max()))
    else:
        out["cube_margin_px"] = -1
    return out


def old_poses():
    """旧挂载：左目中心线 z=0、右目单边外挪 6cm，倾 28°。"""
    Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    tilt = np.radians(28.0)
    f = Rg @ np.array([np.cos(tilt), np.sin(tilt), 0.0])
    f /= np.linalg.norm(f)
    d = np.cross(f, -Rg[:, 2]); d /= np.linalg.norm(d)
    r = np.cross(d, f)
    Rc = np.column_stack([f, r, d])
    cam_l = E.tip_pos() + Rg @ np.array([-0.10, -0.05, 0.0])
    return (cam_l, Rc), (cam_l + r * 0.06, Rc)


def collect(n_ep=16):
    specs = make_specs(n_ep, dr=False)
    frames = []          # (stage_label, qpos)
    sheet_frames = None
    for ep, (tgt, obs, ac, _) in enumerate(specs):
        rec = []

        def record(step, stage, dq, cb, vision, o):
            rec.append((stage, E.DATA.qpos.copy()))

        cb = SK8.CerebellumV078(models, tgt, obs, record=record,
                                rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            if r.get("holding"):
                dest = ac["pos"] + np.array([-0.05, 0.08, 0.03])
                cb.carry_air_air(dest, 50.0)
        finally:
            cb.close()
        stages = [s for s, _ in rec]

        def pick(stage, frac):
            idx = [i for i, s in enumerate(stages) if s == stage]
            return rec[idx[int(frac * (len(idx) - 1))]][1] \
                if idx else None
        cand = {"悬停对准": pick("advance", 0.3),
                "闭合夹爪": pick("close", 0.85),
                "搬运": pick("carry", 0.6)}
        for label, q in cand.items():
            if q is not None:
                frames.append((label, q))
        if sheet_frames is None and r["status"] == "success" \
                and all(v is not None for v in cand.values()):
            sheet_frames = cand
        print("collect", ep, r["status"], flush=True)
    return frames, sheet_frames


def acceptance(renderer, frames, pose_fn):
    per = {}
    for label, qpos in frames:
        E.DATA.qpos[:] = qpos
        mujoco.mj_forward(E.MODEL, E.DATA)
        (cam_l, Rc), (cam_r, _) = pose_fn()
        eyes = []
        for cam in (cam_l, cam_r):
            seg = render_eye(renderer, cam, Rc, segmentation=True)
            st = seg_stats(seg)
            seg_u = render_eye(renderer, cam, Rc,
                               segmentation=True, hide_gripper=True)
            st_u = seg_stats(seg_u)
            vis = st["cube"] / max(st_u["cube"], 1)
            complete = bool(st["cube"] >= 20
                            and st["cube_margin_px"] >= 8
                            and vis >= 0.8)
            eyes.append({
                "complete": complete, "vis": float(vis),
                "cube_px": st["cube"],
                "cube_margin_px": st["cube_margin_px"],
                "gripper_ratio": (st["gripper"]
                                  + st["moving_jaw_so101_v1"])
                / st["total_px"],
                "arm_px": sum(st[b] for b in (
                    "base", "shoulder", "upper_arm",
                    "lower_arm", "wrist"))})
        per.setdefault(label, []).append({
            "common_complete": bool(eyes[0]["complete"]
                                    and eyes[1]["complete"]),
            "left": eyes[0], "right": eyes[1]})
    out = {}
    for label, rows in per.items():
        out[label] = {
            "n": len(rows),
            "common_complete_rate": float(np.mean(
                [r["common_complete"] for r in rows])),
            "left_complete_rate": float(np.mean(
                [r["left"]["complete"] for r in rows])),
            "right_complete_rate": float(np.mean(
                [r["right"]["complete"] for r in rows])),
            "gripper_ratio_left": float(np.mean(
                [r["left"]["gripper_ratio"] for r in rows])),
            "gripper_ratio_right": float(np.mean(
                [r["right"]["gripper_ratio"] for r in rows])),
            "vis_left": float(np.mean(
                [r["left"]["vis"] for r in rows])),
            "vis_right": float(np.mean(
                [r["right"]["vis"] for r in rows])),
            "cube_px_left": float(np.mean(
                [r["left"]["cube_px"] for r in rows])),
            "cube_px_right": float(np.mean(
                [r["right"]["cube_px"] for r in rows])),
            "arm_px_max": int(max(
                max(r["left"]["arm_px"], r["right"]["arm_px"])
                for r in rows))}
    return out


def main():
    frames, sheet_frames = collect(16)
    renderer = mujoco.Renderer(E.MODEL, height=480, width=480)
    acc_new = acceptance(renderer, frames, ST.stereo_poses)
    print("acceptance_new", json.dumps(acc_new, ensure_ascii=False),
          flush=True)
    acc_old = acceptance(renderer, frames, old_poses)
    print("acceptance_old", json.dumps(acc_old, ensure_ascii=False),
          flush=True)
    # 拼图：新挂载三阶段左右目
    tiles, stats = [], {}
    b_cm = ST.BASELINE_M * 100
    for label, qpos in sheet_frames.items():
        E.DATA.qpos[:] = qpos
        mujoco.mj_forward(E.MODEL, E.DATA)
        (cam_l, Rc), (cam_r, _) = ST.stereo_poses()
        row = []
        stats[label] = {}
        for eye, cam in (("左目", cam_l), ("右目", cam_r)):
            img = render_eye(renderer, cam, Rc)
            seg = render_eye(renderer, cam, Rc, segmentation=True)
            stats[label][eye] = seg_stats(seg)
            im = Image.fromarray(img)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 480, 34], fill=(0, 0, 0))
            d.text((10, 6),
                   f"{label} · {eye}（对称基线{b_cm:g}cm）",
                   font=font(20), fill=(255, 255, 255))
            row.append(im)
        tiles.append(row)
        print(label, json.dumps(stats[label]), flush=True)
    sheet = Image.new("RGB", (960, 1440))
    for i, row in enumerate(tiles):
        sheet.paste(row[0], (0, i * 480))
        sheet.paste(row[1], (480, i * 480))
    out_png = os.path.join(HERE, "stereo_check_v078.png")
    sheet.save(out_png)
    json.dump({"acceptance_new": acc_new,
               "acceptance_old": acc_old,
               "sheet_stats": stats,
               "mount": {"center_local_cm":
                         (ST.CENTER_LOCAL * 100).tolist(),
                         "tilt_deg": ST.TILT_DEG,
                         "baseline_cm": b_cm}},
              open(os.path.join(HERE, "stereo_check_v078.json"),
                   "w"), ensure_ascii=False, indent=2)
    print("saved", out_png, flush=True)


if __name__ == "__main__":
    main()
