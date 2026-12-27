"""相机 v3 静态核对图 + 逐帧分割量化（不重渲完整视频，等用户确认）。

左：全景（橙色相机头/支架高亮）；右：腕部相机 v3 原生渲染
（右手系 det=+1，无水平翻转，与训练合成图同向）。
量化：2 集 rollout 逐帧分割，大臂/底座/前臂/腕部入画帧数、
方块像素占比随阶段变化。
运行：MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a \
  python camera_check_v3.py [policy_pkl]
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v06_video.xml"
import pickle
import sys
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
import expert_grasp as E
import env_v05 as V
import train_v05 as T
import eval_video_v06_v2 as EV
from wrist_camera_v3 import VisionTrackerV3, camera_pose_v3

T.VisionTracker = VisionTrackerV3
HERE = os.path.dirname(os.path.abspath(__file__))
FONT = EV.FONT
BODY_NAMES = ["base", "shoulder", "upper_arm", "lower_arm", "wrist",
              "gripper", "moving_jaw_so101_v1", "cube"]


def font(size):
    return ImageFont.truetype(FONT, size)


def rollout(policy_file):
    with open(policy_file, "rb") as f:
        b = pickle.load(f)
    policy, sx, sy = b["policy"], b["scaler_x"], b["scaler_y"]
    d = np.load(os.path.join(HERE, "eval_layouts_v06_simple.npz"),
                allow_pickle=True)
    episodes = []
    for ep in range(2):
        c, t, obs = d["layouts999"][ep]
        obstacles = [{"xy": np.asarray(xy), "h": h, "r": r, "type": ty}
                     for xy, h, r, ty in obs]
        frames = []

        def record(step, stage, dq, tracker, vision, o):
            if step % 2 == 0:
                frames.append({"qpos": E.DATA.qpos.copy(),
                               "stage": V.ExpertV05.STAGES[stage]})

        r = T.run_policy(policy, sx, sy, np.asarray(c), np.asarray(t),
                         obstacles, rng=np.random.default_rng(5000 + ep),
                         record=record)
        print(f"ep{ep}: lifted={r['lifted']} placed={r['placed']} "
              f"place_err={r['place_err']*100:.1f}cm frames={len(frames)}",
              flush=True)
        episodes.append({"frames": frames, "target": np.asarray(t),
                         "obstacles": obstacles, "result": r})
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
        for i in (0, 1):  # 双相机覆盖，防自拍杆视角（见排查报告）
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


def main():
    policy_file = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(HERE, "bc_policy_v0.6.pkl")
    episodes = rollout(policy_file)
    rend = RendererV3()
    m = E.MODEL
    body_ids = {name: m.body(name).id for name in BODY_NAMES}

    # 逐帧分割量化
    counts = {name: 0 for name in BODY_NAMES}
    cube_frac_by_stage = {}
    total = 0
    for e in episodes:
        V.set_obstacles(e["obstacles"])
        gid = m.geom("target_zone").id
        m.geom_pos[gid] = [e["target"][0], e["target"][1], 0.002]
        for fr in e["frames"]:
            seg, _, _ = rend.render_wrist(fr["qpos"], segmentation=True)
            # seg[:,:,0]=geom id, seg[:,:,1]=object type(5=geom)
            geom_id = seg[:, :, 0]
            obj = np.where(geom_id >= 0,
                           m.geom_bodyid[np.clip(geom_id, 0, m.ngeom - 1)],
                           -1)
            total += 1
            for name, bid in body_ids.items():
                frac = float(np.mean(obj == bid))
                if frac > 0:
                    counts[name] += 1
                if name == "cube":
                    cube_frac_by_stage.setdefault(fr["stage"], []).append(frac)
    print(f"分割量化 {total} 帧: " +
          ", ".join(f"{k} {v}/{total}" for k, v in counts.items()),
          flush=True)
    for st in ("search", "hover", "descend", "close", "carry", "place"):
        if st in cube_frac_by_stage:
            print(f"方块像素占比 {st}: "
                  f"{np.mean(cube_frac_by_stage[st])*100:.2f}%", flush=True)

    # 3 张静态图（ep0 悬停/闭合/搬运）
    e = episodes[0]
    V.set_obstacles(e["obstacles"])
    gid = m.geom("target_zone").id
    m.geom_pos[gid] = [e["target"][0], e["target"][1], 0.002]
    picks = {}
    for want in ("hover", "close", "carry"):
        idx = [i for i, fr in enumerate(e["frames"]) if fr["stage"] == want]
        picks[want] = idx[len(idx) // 2] if idx else len(e["frames"]) // 2
    for want, i in picks.items():
        fr = e["frames"][i]
        # 左全景
        rend.d.qpos[:] = fr["qpos"]
        mujoco.mj_forward(m, rend.d)
        m.vis.global_.fovy = 42
        rend.left.update_scene(rend.d, camera=rend.cam,
                               scene_option=rend.opt)
        left = EV.bg_gradient(rend.left.render())
        wrist, campos, Rc = rend.render_wrist(fr["qpos"])
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        grasp = E.tip_pos() + R @ E.GRASP_LOCAL
        pc = Rc.T @ (grasp - campos)
        f_px = 250 / np.tan(np.radians(39))
        u = 250 + f_px * pc[1] / pc[0]
        v = 250 + f_px * pc[2] / pc[0]
        head = E.DATA.geom_xpos[m.geom("wrist_camera_head").id]
        canvas = Image.new("RGB", (1440, 810), (24, 28, 34))
        dr = ImageDraw.Draw(canvas)
        dr.text((28, 18), f"笨笨相机 v3 核对 · {EV.STAGE_CN.get(want, want)}"
                "（橙色=腕部相机）", font=font(30), fill=(245, 247, 250))
        canvas.paste(Image.fromarray(left), (20, 76))
        canvas.paste(Image.fromarray(wrist), (1440 - 20 - 500, 76))
        dr = ImageDraw.Draw(canvas)
        dr.text((1440 - 20 - 500 + 16, 92),
                "腕部相机 v3（右手系·无镜像·刚性支架）",
                font=font(22), fill=(255, 255, 255),
                stroke_width=3, stroke_fill=(0, 0, 0))
        x0, y0 = 1440 - 20 - 500, 76 + 500 + 16
        dr.rounded_rectangle([x0, y0, 1420, 790], 14, fill=(34, 40, 48))
        dr.text((x0 + 20, y0 + 14),
                f"det={np.linalg.det(Rc):+.3f}  f_local="
                f"{np.round(R.T @ Rc[:, 0], 3)}\n"
                f"相机-橙盒 {np.linalg.norm(campos - head)*1000:.3f}mm  "
                f"抓取点投影 ({u:.0f},{v:.0f})/500\n"
                f"campos={np.round(campos, 3)}",
                font=font(20), fill=(170, 180, 195), spacing=8)
        out = os.path.join(HERE, f"camera_check_v3_{want}.png")
        canvas.save(out)
        print(f"saved {out} frame={i} stage={fr['stage']} "
              f"grasp_proj=({u:.0f},{v:.0f})", flush=True)


if __name__ == "__main__":
    main()
