"""home 观察位系统搜索：关节网格 -> 腕部相机桌面覆盖率。

指标：工作区网格点（x0.10-0.48,y-0.32..0.32,z=0）落入相机
FOV(78°)比例 + 典型布局方块/目标/障碍可见率（投影判定）。
约束：tip z>=0.20、关节限位内留边、姿态自然（距零位惩罚小权重）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import itertools
import json
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V
import wrist_camera_v3 as W3
import layout_simple as L

gx, gy = np.meshgrid(np.arange(0.10, 0.481, 0.02),
                     np.arange(-0.32, 0.321, 0.02))
GRID = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
# 核心工作区（布局实际分布）
gx2, gy2 = np.meshgrid(np.arange(0.14, 0.421, 0.02),
                       np.arange(-0.24, 0.241, 0.02))
CORE = np.column_stack([gx2.ravel(), gy2.ravel(), np.zeros(gx2.size)])
rng = np.random.default_rng(999)
LAYOUTS = [L.simple_layout(rng) for _ in range(50)]
TAN = np.tan(np.radians(78 / 2))


def visible_frac(cam, Rc, pts):
    rel = pts - cam
    pc = rel @ Rc
    ok = (pc[:, 0] > 0.05) & (np.abs(pc[:, 1]) < TAN * pc[:, 0]) \
        & (np.abs(pc[:, 2]) < TAN * pc[:, 0])
    return float(ok.mean())


def score_q(q):
    E.DATA.qpos[:6] = q
    E.DATA.qpos[6:9] = [0.3, 0, 0.018]
    mujoco.mj_forward(E.MODEL, E.DATA)
    cam, Rc = W3.camera_pose_v3()
    tip = E.tip_pos()
    cov = visible_frac(cam, Rc, GRID)
    core = visible_frac(cam, Rc, CORE)
    cv = tv = ov = on = 0
    for c, t, obs in LAYOUTS:
        cv += visible_frac(cam, Rc, np.array([[c[0], c[1], 0.018]])) > 0
        tv += visible_frac(cam, Rc, np.array([[t[0], t[1], 0.0]])) > 0
        for o in obs:
            ov += visible_frac(
                cam, Rc, np.array([[o["xy"][0], o["xy"][1], o["h"]]])) > 0
            on += 1
    return dict(q=[float(v) for v in q], tip=[float(v) for v in tip],
                cam=[float(v) for v in cam],
                f=[float(v) for v in Rc[:, 0]],
                coverage=cov, core_coverage=core,
                cube_visible=cv / len(LAYOUTS),
                target_visible=tv / len(LAYOUTS),
                obstacle_visible=ov / max(on, 1),
                dist_search_goal=float(np.linalg.norm(tip - V.SEARCH_GOAL)))


def main():
    base = score_q(E.HOME.copy())
    print("HOME zero:", json.dumps(base, ensure_ascii=False))
    # search 观测位（IK 到 SEARCH_GOAL 的实际关节角，诊断实测）
    sq = np.array([-0.005, -0.077, -1.229, 1.658, 1.62, 0.85])
    print("SEARCH pose:", json.dumps(score_q(sq), ensure_ascii=False))
    best = []
    for q1, q2, q3, q4 in itertools.product(
            np.arange(-1.2, 0.41, 0.2), np.arange(-1.4, 1.41, 0.2),
            np.arange(-0.6, 1.61, 0.2), np.arange(-0.4, 2.81, 0.4)):
        q = np.array([0.0, q1, q2, q3, q4, E.GRIP_OPEN])
        if np.any(q < E.Q_MIN + 0.03) or np.any(q > E.Q_MAX - 0.03):
            continue
        s = score_q(q)
        tip = np.array(s["tip"])
        if tip[2] < 0.20 or not (0.05 < tip[0] < 0.45) \
                or abs(tip[1]) > 0.15:
            continue
        # 综合分：核心覆盖为主，方块/目标可见，距观测位近加分
        s["score"] = (0.45 * s["core_coverage"] + 0.2 * s["coverage"]
                      + 0.15 * s["cube_visible"]
                      + 0.1 * s["target_visible"]
                      + 0.1 * s["obstacle_visible"]
                      - 0.15 * s["dist_search_goal"])
        best.append(s)
    best.sort(key=lambda s: -s["score"])
    for s in best[:15]:
        print("cand score=%.3f cov=%.3f core=%.3f cube=%.2f tgt=%.2f "
              "obs=%.2f tip=%s q=%s dsearch=%.3f" %
              (s["score"], s["coverage"], s["core_coverage"],
               s["cube_visible"], s["target_visible"],
               s["obstacle_visible"],
               np.round(s["tip"], 3), np.round(s["q"], 2),
               s["dist_search_goal"]))
    with open("home_search_v074.json", "w") as f:
        json.dump({"home_zero": base, "search_pose": score_q(sq),
                   "top": best[:15]}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
