"""笨笨腕部相机安装示意图：左=完整 SO-101（橙色高亮相机头+光轴箭头），
右=对应腕部相机画面（训练一致基底）。运行：
MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a ../.venv/bin/python camera_diagram.py
"""
import os, pickle, math
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from eval_video_v06_v2 import Renderer, font  # 先设 BENBEN_SCENE
import expert_grasp as E, env_v05 as V
from wrist_camera_v2 import camera_pose_v2

eps = pickle.load(open("/tmp/benben_v06_rollout.pkl", "rb"))
e = eps[0]
V.set_obstacles(e["obstacles"])
gid = E.MODEL.geom("target_zone").id
E.MODEL.geom_pos[gid] = [e["target"][0], e["target"][1], 0.002]
stages = [f["stage"] for f in e["frames"]]
picks = []
for want, cn in [("search", "观测位"), ("descend", "下探抓取位"), ("carry", "搬运位")]:
    idx = [i for i, s in enumerate(stages) if s == want]
    picks.append((cn, idx[len(idx) // 2]))

rend = Renderer()
ROW_H, TITLE_H, FOOT_H = 545, 96, 150
canvas = Image.new("RGB", (1440, TITLE_H + ROW_H * len(picks) + FOOT_H), (24, 28, 34))
dr = ImageDraw.Draw(canvas)
dr.text((28, 20), "笨笨腕部相机装在哪？（橙色 = 相机头）", font=font(34), fill=(245, 247, 250))
dr.text((28, 62), "固定颚背侧支架上：颚口后方 10cm、背侧外 5cm，镜头对准抓取点；左图箭头 = 光轴方向",
        font=font(21), fill=(170, 180, 195))

for row, (cn, i) in enumerate(picks):
    qpos = e["frames"][i]["qpos"]
    E.DATA.qpos[:] = qpos; mujoco.mj_forward(E.MODEL, E.DATA)
    tip = E.tip_pos(); campos, Rc = camera_pose_v2(); f = Rc[:, 0]
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    grasp = tip + R @ E.GRASP_LOCAL
    # 左图相机对准夹爪区域
    rend.cam.lookat[:] = (tip + campos) / 2
    rend.cam.distance = 0.52; rend.cam.azimuth = 135; rend.cam.elevation = -27
    left, wrist = rend.render_frame(qpos)
    L = Image.fromarray(left).resize((660, 525))
    Wd = Image.fromarray(wrist).resize((525, 525))
    y0 = TITLE_H + row * ROW_H
    canvas.paste(L, (20, y0)); canvas.paste(Wd, (700, y0))
    dr = ImageDraw.Draw(canvas)
    # 光轴箭头投影（左图 880x700 -> 660x525，缩放 0.75）
    az, el = math.radians(135), math.radians(-27)
    lf = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    lr = np.array([math.sin(az), -math.cos(az), 0.0]); lup = np.cross(lr, lf)
    lpos = rend.cam.lookat - lf * rend.cam.distance
    def proj(P):
        rel = P - lpos; z = rel @ lf
        u = 440 + (rel @ lr) / (z * math.tan(math.radians(21)) * 880 / 700) * 440
        v = 350 - (rel @ lup) / (z * math.tan(math.radians(21))) * 350
        return (20 + u * 0.75, y0 + v * 0.75)
    p0, p1 = proj(campos), proj(campos + f * 0.16)
    dr.line([p0, p1], fill=(255, 90, 0), width=6)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    for da in (2.6, -2.6):
        dr.line([p1, (p1[0] + 26 * math.cos(ang + da), p1[1] + 26 * math.sin(ang + da))],
                fill=(255, 90, 0), width=6)
    dr.ellipse([p0[0] - 10, p0[1] - 10, p0[0] + 10, p0[1] + 10], outline=(255, 90, 0), width=4)
    dr.rounded_rectangle([36, y0 + 14, 36 + 250, y0 + 58], 10, fill=(0, 0, 0))
    dr.text((52, y0 + 22), f"{cn} · 外部视角", font=font(23), fill=(255, 255, 255))
    dr.rounded_rectangle([716, y0 + 14, 716 + 250, y0 + 58], 10, fill=(0, 0, 0))
    dr.text((732, y0 + 22), f"{cn} · 腕部相机", font=font(23), fill=(255, 255, 255))
    # 腕部图：中心十字 + 抓取点圈
    pc = Rc.T @ (grasp - campos)
    F = 250 / math.tan(math.radians(39))
    gu, gv = 700 + (250 + F * pc[1] / pc[0]) * 1.05, y0 + (250 + F * pc[2] / pc[0]) * 1.05
    cx, cy = 700 + 262, y0 + 262
    dr.line([(cx - 22, cy), (cx + 22, cy)], fill=(255, 255, 255), width=3)
    dr.line([(cx, cy - 22), (cx, cy + 22)], fill=(255, 255, 255), width=3)
    if 700 < gu < 1225 and y0 < gv < y0 + 525:
        dr.ellipse([gu - 26, gv - 26, gu + 26, gv + 26], outline=(255, 230, 80), width=4)
        dr.text((gu + 32, gv - 14), "抓取点", font=font(21), fill=(255, 230, 80),
                stroke_width=3, stroke_fill=(0, 0, 0))
    print(cn, "frame", i, "cam", np.round(campos, 3), "grasp_px500",
          round(250 + F * pc[1] / pc[0]), round(250 + F * pc[2] / pc[0]))

fy = TITLE_H + ROW_H * len(picks) + 16
dr.text((28, fy), "说明：夹爪从画面左侧入画是传感器滚转方向，与训练合成图像一致（策略/估计器就按这个方向训练）；",
        font=font(21), fill=(170, 180, 195))
dr.text((28, fy + 36), "抓取点保持在画面中心附近。旧视频闪烁是渲染时地平线校正在光轴近垂直时逐帧翻转 180°，已修复。",
        font=font(21), fill=(170, 180, 195))
dr.text((28, fy + 72), "镜头数学点与橙色相机头中心重合（实测偏差 0.0mm），支架连接固定颚背侧。",
        font=font(21), fill=(170, 180, 195))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_mount_diagram.png")
canvas.save(out)
print("输出", out, canvas.size)
