"""笨笨 v0.6 演示视频 v2（相机画面修复版）

修复（2026-12-25 用户反馈又闪又位置不对）：
- 根因：旧版腕部渲染用世界 Z 做地平线校正 up；光轴俯角中位 84°
  接近垂直，up 投影模长中位 0.10、最小 0.000，逐帧翻转最大
  179°，画面瞬间旋转 180°。改用训练相机基底 up=-Rc[:,2]，
  与 wrist_camera_v2 合成渲染方向完全一致，刚性稳定不翻转。
- 相机头 geom 原为 group3，左视图不渲染（用户看不到相机装哪）；
  渲染时改 group1 橙色高亮，腕部视图隐藏头/支架防近平面遮挡。
  镜头数学点与 head geom 中心重合（实测 0.0mm），支架对齐无误。
- 桌面棋格改深度判定（旧版按像素饱和度/亮度掩膜，阈值边缘逐帧
  跳变闪烁）；腕部画面去掉 bg_gradient 阈值替换。
- 播放全部记录帧（旧版隔帧，8 倍速跳帧感）。

原 v0.5 演示视频 v2 说明：：MuJoCo 真实渲染（Xvfb + Mesa 软件 GL）。

左侧：SO-101 完整网格外观（白色打印件 + 黑色舵机）+ 障碍/方块/目标区。
右侧：腕部相机近似真实视角（同一 MuJoCo 场景、eye-in-hand 位姿渲染；
      标注为合成近似，非真实相机照片）。
运行方式：MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a python eval_video_v05_v2.py
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v06_video.xml"  # 视频专用棋格纹理场景
import math
import pickle
import time
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import expert_grasp as E
import env_v05 as V
import train_v05 as T
from wrist_camera_v2 import VisionTrackerV2, camera_pose_v2 as camera_pose
T.VisionTracker = VisionTrackerV2
run_policy = T.run_policy

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1440, 810
LEFT_W, LEFT_H = 880, 700
WRIST = 500
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
STAGE_CN = {"search": "搜索观测", "hover": "悬停对准", "descend": "下探",
            "close": "闭合夹爪", "lift": "抬起", "carry": "避障搬运",
            "place": "放置", "open": "松开夹爪", "retreat": "撤回"}


def font(size):
    return ImageFont.truetype(FONT, size)


def rollout():
    with open(os.path.join(HERE, "bc_policy_v0.6.pkl"), "rb") as f:
        b = pickle.load(f)
    policy, sx, sy = b["policy"], b["scaler_x"], b["scaler_y"]
    d = np.load(os.path.join(HERE, "eval_layouts_v06_simple.npz"),
                allow_pickle=True)
    layouts = []
    for c, t, obs in d["layouts999"][:2]:
        layouts.append((np.asarray(c), np.asarray(t),
                        [{"xy": np.asarray(xy), "h": h, "r": r, "type": ty}
                         for xy, h, r, ty in obs]))
    episodes = []
    for ep in range(2):
        cube_xy, target, obstacles = layouts[ep]
        frames = []

        def record(step, stage, dq, tracker, vision, o):
            if step % 4 == 0:
                frames.append({"qpos": E.DATA.qpos.copy(),
                               "stage": V.ExpertV05.STAGES[stage]})

        r = run_policy(policy, sx, sy, cube_xy, target, obstacles,
                       rng=np.random.default_rng(5000 + ep), record=record)
        print(f"演示集 {ep}: 抓取={r['lifted']} 搬运={r['placed']} "
              f"放置误差={r['place_err']*100:.1f}cm 接触步={r['collision_steps']} "
              f"帧数={len(frames)}", flush=True)
        episodes.append({"frames": frames, "target": target,
                         "obstacles": obstacles, "result": r})
    return episodes


def setup_model():
    m = E.MODEL
    m.vis.global_.offwidth = 1920
    m.vis.global_.offheight = 1440
    # 黄色打印件 -> 白色打印件（真机配色），黑色舵机保持
    for i in range(m.nmat):
        if np.allclose(m.mat_rgba[i][:3], [1, 0.82, 0.12], atol=0.05):
            m.mat_rgba[i][:3] = [0.94, 0.93, 0.90]
    # 桌面为棋格纹理材质，不再压暗（会给纹理染色）
    m.vis.headlight.diffuse[:] = [0.35, 0.35, 0.35]
    m.vis.headlight.ambient[:] = [0.22, 0.22, 0.22]
    m.light_diffuse[0][:] = [0.55, 0.55, 0.55]
    m.light_specular[0][:] = [0.15, 0.15, 0.15]
    m.vis.quality.shadowsize = 2048
    m.vis.quality.offsamples = 4  # 抗锯齿，减轻棋格/边缘闪烁
    # 相机头/支架渲染高亮（仅渲染分组/颜色，不改物理/碰撞）：
    # head 原 group3 与碰撞代理同组，左视图被关掉看不见
    for name, rgba in (("wrist_camera_head", [1, 0.35, 0, 1]),
                       ("wrist_camera_bracket", [1, 0.6, 0, 1])):
        gid = m.geom(name).id
        m.geom_group[gid] = 1
        m.geom_rgba[gid] = rgba
        m.geom_matid[gid] = -1
    m.vis.map.shadowclip = 0.3
    return m


def bg_gradient(img):
    """把纯白背景替换成柔和渐变（桌面已压暗，不会被误替换）。"""
    h, w = img.shape[:2]
    top = np.array([196, 214, 230], float)
    bot = np.array([232, 238, 244], float)
    grad = (top[None, None, :] * (1 - np.linspace(0, 1, h)[:, None, None])
            + bot[None, None, :] * np.linspace(0, 1, h)[:, None, None])
    grad = np.repeat(grad, w, axis=1)
    mask = (img > 248).all(axis=2)
    out = img.astype(float)
    out[mask] = grad[mask]
    return out.astype(np.uint8)


def floor_grid(img, campos, f, r, up, fovy, depth=None):
    """给桌面叠加 5cm 棋格/网格纹理（按像素射线与 z=0 平面求交，
    只作用于低饱和灰色桌面像素，含阴影区；远处淡出防摩尔纹）。"""
    h, w = img.shape[:2]
    tan = math.tan(math.radians(fovy / 2))
    xs = (2 * (np.arange(w) + 0.5) / w - 1) * tan * (w / h)
    ys = (1 - 2 * (np.arange(h) + 0.5) / h) * tan
    # dir = f + r*x + up*y
    dz = f[2] + r[2] * xs[None, :] + up[2] * ys[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, -campos[2] / np.where(dz < -1e-6, dz, -1), -1)
    dx = f[0] + r[0] * xs[None, :] + up[0] * ys[:, None]
    dy = f[1] + r[1] * xs[None, :] + up[1] * ys[:, None]
    px = campos[0] + t * dx
    py = campos[1] + t * dy
    cell = 0.05
    parity = (np.floor(px / cell) + np.floor(py / cell)) % 2
    fx = np.abs(px / cell - np.round(px / cell))
    fy = np.abs(py / cell - np.round(py / cell))
    line = (np.minimum(fx, fy) < 0.045)
    fade = np.clip(1.6 - t, 0, 1)          # 远处淡出
    shade = 1.0 - fade * (0.10 * parity + 0.16 * line)
    im = img.astype(float)
    sat = im.max(axis=2) - im.min(axis=2)
    mean = im.mean(axis=2)
    if depth is not None:
        # 深度判定桌面像素：射线交点距离与渲染深度一致才叠棋格，
        # 不再按颜色阈值（阈值边缘逐帧跳变是闪烁来源之一）
        # MuJoCo 深度为沿光轴的平面深度，与射线参数 t 直接可比
        mask = (t > 0) & (t < 1.6) & (np.abs(depth - t) < 0.01)
    else:
        mask = (t > 0) & (t < 1.6) & (sat < 28) & (mean > 55) & (mean < 190)
    im[mask] *= shade[mask][:, None]
    return np.clip(im, 0, 255).astype(np.uint8)


class Renderer:
    def __init__(self):
        self.m = setup_model()
        self.d = E.DATA
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[[0, 1, 2]] = 1  # 场景+相机高亮+视觉网格
        self.opt_wrist = mujoco.MjvOption()
        self.opt_wrist.geomgroup[:] = 0
        self.opt_wrist.geomgroup[[0, 2]] = 1  # 腕部视图隐藏相机头/支架
        self.left = mujoco.Renderer(self.m, LEFT_H, LEFT_W)
        self.wrist = mujoco.Renderer(self.m, WRIST, WRIST)
        for r in (self.left, self.wrist):
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.20, 0.0, 0.09]
        self.cam.distance = 0.80
        self.cam.azimuth = 135
        self.cam.elevation = -27

    def render_frame(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_forward(self.m, self.d)
        self.m.vis.global_.fovy = 42
        self.left.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        left = bg_gradient(self.left.render())
        az, el = math.radians(self.cam.azimuth), math.radians(self.cam.elevation)
        lf = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                       math.sin(el)])
        lr = np.array([math.sin(az), -math.cos(az), 0.0])
        lup = np.cross(lr, lf)
        lpos = self.cam.lookat - lf * self.cam.distance
        # 腕部相机：eye-in-hand 位姿注入场景相机（画面地平线校正，
        # 接近真实腕部相机观感：夹爪在画面下方）
        campos, Rc = camera_pose()
        f = Rc[:, 0]
        # 与训练相机基底完全一致：右=Rc[:,1]，下=Rc[:,2]。
        # 禁止世界 Z 地平线校正：光轴近垂直时 up 投影趋零并逐帧
        # 翻转 180°（旧版闪烁/位置跳变的根因）。
        up = -Rc[:, 2]
        rvec = Rc[:, 1]
        self.m.vis.global_.fovy = 78
        # 近远面经 vis.map 设置（frustum = znear/zfar * extent）：
        # 手动改 scene frustum 会使深度图换算失配，棋格掩膜错位
        ext = self.m.stat.extent
        self.m.vis.map.znear = 0.008 / ext
        self.m.vis.map.zfar = 3.0 / ext
        self.wrist.update_scene(self.d, camera=self.cam, scene_option=self.opt_wrist)
        self.m.vis.map.znear = 0.01
        self.m.vis.map.zfar = 50.0
        # 必须同时覆盖 scene.camera[0] 和 [1]：MuJoCo 单目渲染取
        # 左右眼相机（camera[0]/[1]）的平均位姿。旧版只覆盖 [0]，
        # [1] 仍是第三人称自由相机，平均后腕部画面变成飘在机械臂
        # 外侧后方的「自拍杆」视角，能拍到整条机械臂（2026-12-25
        # 用户抓包，量化见 camera_render_investigation.md）。
        for i in (0, 1):
            sc = self.wrist.scene.camera[i]
            sc.pos[:] = campos
            sc.forward[:] = f
            sc.up[:] = up
        wrist = self.wrist.render()  # 棋格为场景真实纹理，无像素叠加
        # 训练相机基底 Rc=[f,r,d] 为左手系（det=-1），合成渲染
        # 相对真实相机左右镜像；MuJoCo 渲染的右向为 -r。水平翻转
        # 后与训练合成图像方向一致（抓取点投影 305,262）。
        wrist = wrist[:, ::-1].copy()
        return left, wrist


def compose(left, wrist, ep, stage, result_text=None):
    canvas = Image.new("RGB", (W, H), (24, 28, 34))
    dr = ImageDraw.Draw(canvas)
    dr.text((28, 18), "笨笨 v0.6 · 相机画面修复版（橙色=腕部相机）", font=font(30),
            fill=(245, 247, 250))
    dr.text((W - 28, 26), f"演示 {ep + 1} / 2", font=font(22),
            fill=(170, 180, 195), anchor="ra")
    canvas.paste(Image.fromarray(left), (20, 76))
    canvas.paste(Image.fromarray(wrist), (W - 20 - WRIST, 76))
    dr = ImageDraw.Draw(canvas)
    dr.rounded_rectangle([36, 92, 36 + 210, 92 + 44], 10, fill=(0, 0, 0))
    dr.text((52, 100), f"阶段：{STAGE_CN.get(stage, stage)}", font=font(24),
            fill=(255, 255, 255))
    dr.text((W - 20 - WRIST + 16, 92), "腕部相机（与训练一致视角）",
            font=font(22), fill=(255, 255, 255),
            stroke_width=3, stroke_fill=(0, 0, 0))
    # 右下信息卡
    x0, y0 = W - 20 - WRIST, 76 + WRIST + 16
    dr.rounded_rectangle([x0, y0, W - 20, H - 20], 14, fill=(34, 40, 48))
    dr.text((x0 + 20, y0 + 14), "v0.6 评估（50 个简单可解布局）", font=font(22),
            fill=(245, 247, 250))
    dr.text((x0 + 20, y0 + 56),
            "抓取 92% · 搬运 54% · 接触 0%\n搜索到位误差 2.5cm",
            font=font(21), fill=(170, 180, 195), spacing=8)
    if result_text:
        dr.rounded_rectangle([W // 2 - 330, H - 92, W // 2 + 330, H - 34], 12,
                             fill=(0, 0, 0))
        dr.text((W // 2, H - 80), result_text, font=font(26),
                fill=(255, 230, 150), anchor="ma")
    return np.asarray(canvas)


def main():
    cache = "/tmp/benben_v06_rollout.pkl"
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            episodes = pickle.load(f)
        print("载入缓存 rollout", flush=True)
    else:
        episodes = rollout()
        with open(cache, "wb") as f:
            pickle.dump(episodes, f)
    rend = Renderer()
    preview_only = os.environ.get("PREVIEW") == "1"
    imgs = []
    t0 = time.time()
    playlist = []  # (ep, frame_idx, result_text)
    for ep, e in enumerate(episodes):
        r = e["result"]
        result_text = (f"结果：抓取{'成功' if r['lifted'] else '失败'} · "
                       f"搬运{'成功' if r['placed'] else '未达标'} · "
                       f"放置误差 {r['place_err']*100:.1f}cm · "
                       f"接触步 {r['collision_steps']}")
        for i in range(len(e["frames"])):
            playlist.append((ep, i, result_text if i == len(e["frames"]) - 1 else None))
        playlist.extend([(ep, len(e["frames"]) - 1, result_text)] * 30)
    if preview_only:
        playlist = playlist[::max(1, len(playlist) // 10)]
    else:
        pass  # 全部记录帧播放（每 4 控制步一帧，20fps，4 倍速）
    chunk = os.environ.get("CHUNK")
    if chunk:
        ci, cn = (int(x) for x in chunk.split("/"))
        per = (len(playlist) + cn - 1) // cn
        playlist = playlist[ci * per:(ci + 1) * per]
        print(f"chunk {ci}/{cn}: {len(playlist)} 帧", flush=True)
    cur_ep = None
    for k, (ep, i, result_text) in enumerate(playlist):
        e = episodes[ep]
        if ep != cur_ep:
            cur_ep = ep
            V.set_obstacles(e["obstacles"])
            gid = E.MODEL.geom("target_zone").id
            E.MODEL.geom_pos[gid] = [e["target"][0], e["target"][1], 0.002]
        left, wrist = rend.render_frame(e["frames"][i]["qpos"])
        img = compose(left, wrist, ep, e["frames"][i]["stage"], result_text)
        if preview_only:
            if k % max(1, len(playlist) // 10) == 0:
                Image.fromarray(img).save(f"/tmp/preview_{k}.png")
        else:
            imgs.append(img)
        if k % 50 == 0:
            print(f"frame {k}/{len(playlist)} {time.time()-t0:.1f}s", flush=True)
    if preview_only:
        print("预览帧已存 /tmp/preview_ep*.png")
        return
    out = (f"/tmp/benben_v2_chunk{chunk.split(chr(47))[0]}.mp4" if chunk
           else os.path.join(HERE, "benben_v0.6_demo_v2.mp4"))
    imageio.mimsave(out, imgs, fps=20, macro_block_size=16,
                    codec="libx264", quality=8)
    print(f"输出 {out} ({len(imgs)} 帧, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
