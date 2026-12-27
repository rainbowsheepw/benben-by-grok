"""笨笨 v0.7 演示视频（小脑技能化：一个模型一个技能 + 腕部相机 v3）

用户 2026-12-25 确认 camera_check_v3 静态图后重渲。
- 左：SO-101 完整真实渲染，橙色高亮腕部相机头/支架。
- 右：腕部相机 v3 原生 eye-in-hand 视角（右手系 det=+1，
  无镜像、无水平翻转；双相机覆盖 scene.camera[0]/[1]，
  防自拍杆视角，见 camera_render_investigation.md）。
- 2 集如实呈现（layouts999 前 2 个简单可解布局），末帧标注结果。
- 内置自检：采样帧分割量化（大臂/底座入画帧数、方块像素占比
  随阶段）、腕部画面逐帧差（闪烁/翻转检测）、up 向量逐帧转角。
  结果写入 eval_video_v07_check.json，抽帧拼图
  benben_v0.7_demo_frames.png。
运行：MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a \
  python eval_video_v061.py
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v06_video.xml"
import json
import pickle
import time
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import expert_grasp as E
import env_v05 as V
import train_v05 as T
import eval_video_v06_v2 as EV
import skills_v07 as SK
from wrist_camera_v3 import VisionTrackerV3, camera_pose_v3

SKILL_CN = {"search_observe": "search_observe 搜索观测",
            "grasp_ground": "grasp_ground 地面抓取",
            "grasp_air": "grasp_air 空中抓取",
            "carry_avoid": "carry_avoid 避障搬运",
            "place_ground": "place_ground 地面放置",
            "place_air": "place_air 空中递交",
            "retry": "retry 重试", "home": "home 归位",
            "self_check": "self_check 自检", "hold": "hold 示教保持"}

T.VisionTracker = VisionTrackerV3
HERE = os.path.dirname(os.path.abspath(__file__))
W, H, WRIST = EV.W, EV.H, EV.WRIST
BODY_NAMES = ["base", "shoulder", "upper_arm", "lower_arm", "wrist",
              "gripper", "moving_jaw_so101_v1", "cube"]


def font(size):
    return ImageFont.truetype(EV.FONT, size)


def rollout():
    """3 集：组合链 / 空中交接（grasp_air->place_air）/
    自检+示教保持+归位表演。"""
    import grasp_v07 as G
    models = SK.load_skill_models()
    d = np.load(os.path.join(HERE, "eval_layouts_v06_simple.npz"),
                allow_pickle=True)
    episodes = []

    def make_record(frames):
        def record(step, stage_name, dq, cb, vision, o):
            if step % 2 == 0:
                frames.append({"qpos": E.DATA.qpos.copy(),
                               "stage": stage_name,
                               "skill": cb.current_skill})
        return record

    # 集1：地面组合链
    c, t, obs = d["layouts999"][0]
    obstacles = [{"xy": np.asarray(xy), "h": h, "r": r, "type": ty}
                 for xy, h, r, ty in obs]
    frames = []
    r = SK.run_episode(models, np.asarray(c), np.asarray(t), obstacles,
                       rng=np.random.default_rng(5000),
                       record=make_record(frames))
    print(f"集1 组合链: 抓取={r['lifted']} 搬运={r['placed']} "
          f"误差={r['place_err']*100:.1f}cm 帧={len(frames)} "
          f"{[(x['skill'], x['status']) for x in r['skill_calls']]}",
          flush=True)
    episodes.append({"frames": frames, "target": np.asarray(t),
                     "obstacles": obstacles, "result": r,
                     "title": "组合链 search->grasp_ground->carry->place->home",
                     "result_text": f"抓取{'成功' if r['lifted'] else '失败'}"
                     f" · 搬运{'成功' if r['placed'] else '未达标'}"
                     f" · 误差 {r['place_err']*100:.1f}cm"})

    # 集2：空中交接 grasp_air -> place_air（递给别人）
    rng = np.random.default_rng(777)
    ac = G.sample_air_cube(rng)
    end1 = {"pos": np.array([0.26, -0.05, 0.20]), "pitch_deg": 55.0}
    pose2 = {"pos": np.array([0.28, 0.10, 0.19]), "pitch_deg": 45.0}
    frames = []
    cb = SK.Cerebellum(models, np.array([0.30, 0.10]), [],
                       record=make_record(frames),
                       rng=np.random.default_rng(777))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(777))
        cb.search_observe()
        g = cb.grasp_air(end_pose=end1, air_cube=ac)
        p = cb.place_air(pose2) if g["status"] == "success" else None
        cb.home()
    finally:
        cb.close()
    print(f"集2 交接: grasp_air={g['status']} place_air="
          f"{p['status'] if p else 'skip'} 帧={len(frames)}", flush=True)
    episodes.append({"frames": frames, "target": np.array([0.30, 0.10]),
                     "obstacles": [],
                     "result": {"lifted": g["status"] == "success",
                                "placed": bool(p and p["status"] == "success"),
                                "place_err": g["end_err_est_m"],
                                "collision_steps": cb.collision_steps},
                     "title": "空中交接 grasp_air -> place_air",
                     "result_text": f"空中抓取 {g['status']} · "
                     f"空中递交 {p['status'] if p else '未执行'}"})

    # 集3：self_check 表演 + hold 示教 + home
    frames = []
    cb = SK.Cerebellum(models, np.array([0.30, 0.10]), [],
                       record=make_record(frames),
                       rng=np.random.default_rng(888))
    try:
        cb.reset(np.array([0.28, 0.08]), rng=np.random.default_rng(888))
        sc = cb.self_check()
        hd = cb.hold(drag_to_q=np.array([0.6, -0.4, 0.9, 0.8, 2.0, 0.85]),
                     stiffness=0.6, hold_steps=70)
        hm = cb.home()
    finally:
        cb.close()
    print(f"集3 自检: {sc['status']} fails={sc['fails']} hold={hd['status']} "
          f"home={hm['status']} 帧={len(frames)}", flush=True)
    episodes.append({"frames": frames, "target": np.array([0.30, 0.10]),
                     "obstacles": [],
                     "result": {"lifted": False,
                                "placed": sc["status"] == "success",
                                "place_err": 0.0,
                                "collision_steps": cb.collision_steps},
                     "title": "self_check 自检 + hold 示教 + home 归位",
                     "result_text": f"自检 {sc['status']} · 示教保持 "
                     f"{hd['status']} · 归位 {hm['status']}"})
    return episodes


class RendererV3(EV.Renderer):
    def render_wrist(self, qpos, segmentation=False):
        self.d.qpos[:] = qpos
        mujoco.mj_forward(self.m, self.d)
        campos, Rc = camera_pose_v3()
        f, up = Rc[:, 0], -Rc[:, 2]
        self.m.vis.global_.fovy = 78
        ext = self.m.stat.extent
        self.m.vis.map.znear = 0.008 / ext
        self.m.vis.map.zfar = 3.0 / ext
        self.wrist.update_scene(self.d, camera=self.cam,
                                scene_option=self.opt_wrist)
        self.m.vis.map.znear = 0.01
        self.m.vis.map.zfar = 50.0
        for i in (0, 1):  # 双相机覆盖，防自拍杆视角
            sc = self.wrist.scene.camera[i]
            sc.pos[:] = campos
            sc.forward[:] = f
            sc.up[:] = up
        if segmentation:
            self.wrist.enable_segmentation_rendering()
            seg = self.wrist.render()
            self.wrist.disable_segmentation_rendering()
            return seg, campos, Rc
        return self.wrist.render(), campos, Rc  # v3 无镜像，不翻转

    def render_frame(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_forward(self.m, self.d)
        self.m.vis.global_.fovy = 42
        self.left.update_scene(self.d, camera=self.cam,
                               scene_option=self.opt)
        left = EV.bg_gradient(self.left.render())
        wrist, campos, Rc = self.render_wrist(qpos)
        return left, wrist, Rc


def metrics_text():
    try:
        with open(os.path.join(HERE, "metrics_v0.7.json")) as f:
            m = json.load(f)
        b = m[m["best"]]
        s, d = b["standard_simple_seed999"], b["dr_perturbed_simple_seed999"]
        return (f"抓取 {s['lift_rate']:.0%} · 搬运 {s['place_rate']:.0%} · "
                f"接触 {s['collision_rate']:.0%}\n"
                f"域随机化档 {d['lift_rate']:.0%} / {d['place_rate']:.0%} / "
                f"{d['collision_rate']:.0%}")
    except Exception:
        return "指标见 metrics_v0.7.json"


EP_TITLE = ["", "", ""]


def compose(left, wrist, ep, stage, result_text=None, skill=None):
    canvas = Image.new("RGB", (W, H), (24, 28, 34))
    dr = ImageDraw.Draw(canvas)
    dr.text((28, 18), "笨笨 v0.7 小脑技能化 · 腕部相机 v3（橙色=腕部相机）",
            font=font(30), fill=(245, 247, 250))
    dr.text((W - 28, 26), f"演示 {ep + 1} / 3 · {EP_TITLE[ep]}", font=font(22),
            fill=(170, 180, 195), anchor="ra")
    canvas.paste(Image.fromarray(left), (20, 76))
    canvas.paste(Image.fromarray(wrist), (W - 20 - WRIST, 76))
    dr = ImageDraw.Draw(canvas)
    dr.rounded_rectangle([36, 92, 36 + 430, 92 + 44], 10, fill=(0, 0, 0))
    dr.text((52, 100),
            f"技能：{SKILL_CN.get(skill, skill)} · {EV.STAGE_CN.get(stage, stage)}",
            font=font(24), fill=(255, 230, 150))
    dr.text((W - 20 - WRIST + 16, 92), "腕部相机 v3（原生视角·无镜像）",
            font=font(22), fill=(255, 255, 255),
            stroke_width=3, stroke_fill=(0, 0, 0))
    x0, y0 = W - 20 - WRIST, 76 + WRIST + 16
    dr.rounded_rectangle([x0, y0, W - 20, H - 20], 14, fill=(34, 40, 48))
    dr.text((x0 + 20, y0 + 14), "v0.7 技能链评估（50 个简单可解布局）",
            font=font(22), fill=(245, 247, 250))
    dr.text((x0 + 20, y0 + 56), metrics_text(),
            font=font(21), fill=(170, 180, 195), spacing=8)
    if result_text:
        dr.rounded_rectangle([W // 2 - 330, H - 92, W // 2 + 330, H - 34],
                             12, fill=(0, 0, 0))
        dr.text((W // 2, H - 80), result_text, font=font(26),
                fill=(255, 230, 150), anchor="ma")
    return np.asarray(canvas)


def main():
    t0 = time.time()
    episodes = rollout()
    rend = RendererV3()
    m = E.MODEL
    body_ids = {name: m.body(name).id for name in BODY_NAMES}

    out = os.path.join(HERE, "benben_v0.7_demo.mp4")
    writer = imageio.get_writer(out, fps=20, macro_block_size=16,
                                codec="libx264", quality=8)
    n_imgs = 0
    last_img = None
    # 自检统计
    seg_counts = {name: 0 for name in BODY_NAMES}
    seg_total = 0
    cube_frac_by_stage = {}
    wrist_diffs = []       # 腕部画面逐帧平均绝对差（同集内）
    up_turns_deg = []      # up 向量逐帧转角
    contact_picks = []     # (ep, stage, composed_img) 抽帧拼图

    for ep, e in enumerate(episodes):
        V.set_obstacles(e["obstacles"])
        gid = m.geom("target_zone").id
        m.geom_pos[gid] = [e["target"][0], e["target"][1], 0.002]
        r = e["result"]
        result_text = e.get("result_text", "")
        EP_TITLE[ep] = e.get("title", "")
        prev_wrist = None
        prev_up = None
        pick_stages = {"hover": None, "close": None, "carry": None}
        stage_idx = {}
        for i, fr in enumerate(e["frames"]):
            stage_idx.setdefault(fr["stage"], []).append(i)
        for st in pick_stages:
            idx = stage_idx.get(st, [])
            if idx:
                pick_stages[st] = idx[len(idx) // 2]

        for i, fr in enumerate(e["frames"]):
            left, wrist, Rc = rend.render_frame(fr["qpos"])
            up = -Rc[:, 2]
            if prev_wrist is not None:
                wrist_diffs.append(
                    float(np.mean(np.abs(wrist.astype(float)
                                         - prev_wrist.astype(float)))))
                cosang = float(np.clip(np.dot(up, prev_up), -1, 1))
                up_turns_deg.append(float(np.degrees(np.arccos(cosang))))
            prev_wrist, prev_up = wrist, up

            # 采样分割自检（每 4 帧）
            if i % 4 == 0:
                seg, _, _ = rend.render_wrist(fr["qpos"],
                                              segmentation=True)
                geom_id = seg[:, :, 0]
                obj = np.where(geom_id >= 0,
                               m.geom_bodyid[np.clip(geom_id, 0,
                                                     m.ngeom - 1)], -1)
                seg_total += 1
                for name, bid in body_ids.items():
                    frac = float(np.mean(obj == bid))
                    if frac > 0:
                        seg_counts[name] += 1
                    if name == "cube":
                        cube_frac_by_stage.setdefault(
                            fr["stage"], []).append(frac)

            last = i == len(e["frames"]) - 1
            img = compose(left, wrist, ep, fr["stage"],
                          result_text if last else None,
                          skill=fr.get("skill"))
            writer.append_data(img)
            n_imgs += 1
            last_img = img
            for st, pi in pick_stages.items():
                if pi == i:
                    contact_picks.append((ep, st, img))
            if i % 100 == 0:
                print(f"ep{ep} frame {i}/{len(e['frames'])} "
                      f"{time.time()-t0:.1f}s", flush=True)
        # 末帧停留 1.5s（30 帧 @20fps）展示结果
        for _ in range(30):
            writer.append_data(last_img)
            n_imgs += 1

    writer.close()
    print(f"输出 {out} ({n_imgs} 帧, {time.time()-t0:.1f}s)",
          flush=True)

    # 抽帧拼图（两集 hover/close/carry 共 6 张，缩至 720 宽）
    if contact_picks:
        thumb_w, thumb_h = 720, 405
        cols, rows = 2, (len(contact_picks) + 1) // 2
        sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 34)),
                          (24, 28, 34))
        dr = ImageDraw.Draw(sheet)
        for k, (ep, st, img) in enumerate(contact_picks):
            x, y = (k % cols) * thumb_w, (k // cols) * (thumb_h + 34)
            sheet.paste(Image.fromarray(img).resize((thumb_w, thumb_h)),
                        (x, y + 34))
            dr.text((x + 12, y + 6),
                    f"演示{ep + 1} · {EV.STAGE_CN.get(st, st)}",
                    font=font(20), fill=(245, 247, 250))
        sheet_path = os.path.join(HERE, "benben_v0.7_demo_frames.png")
        sheet.save(sheet_path)
        print(f"抽帧拼图 {sheet_path}", flush=True)

    check = {
        "video": "benben_v0.7_demo.mp4",
        "policy": "skill_models_v0.7.pkl (4 skill MLPs + retry scheduler)",
        "camera": "wrist_camera_v3 (right-handed, no mirror, rigid)",
        "fps": 20,
        "total_video_frames": n_imgs,
        "episodes": [
            {"lifted": bool(e["result"]["lifted"]),
             "placed": bool(e["result"]["placed"]),
             "place_err_cm": float(e["result"]["place_err"] * 100),
             "collision_steps": int(e["result"]["collision_steps"]),
             "recorded_frames": len(e["frames"])}
            for e in episodes],
        "segmentation_sampled_frames": seg_total,
        "body_in_wrist_view_frames": seg_counts,
        "cube_pixel_frac_by_stage_pct": {
            st: float(np.mean(v) * 100)
            for st, v in cube_frac_by_stage.items()},
        "wrist_frame_diff": {
            "mean": float(np.mean(wrist_diffs)),
            "median": float(np.median(wrist_diffs)),
            "max": float(np.max(wrist_diffs)),
            "n": len(wrist_diffs)},
        "up_vector_turn_deg": {
            "mean": float(np.mean(up_turns_deg)),
            "max": float(np.max(up_turns_deg)),
            "frames_over_20deg": int(np.sum(np.array(up_turns_deg) > 20))},
    }
    check_path = os.path.join(HERE, "eval_video_v07_check.json")
    with open(check_path, "w") as f:
        json.dump(check, f, ensure_ascii=False, indent=2)
    print(json.dumps(check, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
