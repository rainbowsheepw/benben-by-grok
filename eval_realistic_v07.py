"""v0.7 现实场景评估：贴近真实桌面/递接环境，域随机化开启。

场景设计（参数按真实桌面范围）：
- grasp_ground：桌面杂物干扰（3-5 障碍）、物体尺寸 28-44mm、
  朝向随机 yaw、靠边位置（半径 0.34-0.40）、光照/摩擦 DR。
- grasp_air：人手递接——物体晃动（摆幅 4-10mm）、递接高度
  0.12-0.26m/角度变化、手部遮挡代理（物体下方手掌障碍进入
  视觉）、安全距离（接近不越过物体）。
- carry_avoid：真实障碍形状（杯子圆柱高9-12cm/盒子/工具长盒）、
  路径附近遮挡，组合链中评估接触率。
- place_ground：目标区部分遮挡（旁置障碍）、靠桌面边缘目标。
- place_air：交接高度/角度变化、取走时机随机。
- hold：见 eval_hold_v07.py（电路板焊接）。
- home/self_check：真实开机/收尾（随机姿态归位、自检误报）。
通用：DR（光照颜色、摩擦、延迟回差、相机标定误差）全程开启
（除注明外）。结果合并 metrics_v0.7.json 的 realistic_eval。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import layout_simple as L
import domain_randomization_v3 as DR3
import grasp_v07 as G
import skills_v07 as SK
from train_v07 import setup_holding, eval_home, eval_self_check

HERE = os.path.dirname(os.path.abspath(__file__))


def set_cube_size(half):
    gid = E.MODEL.geom("cube_geom").id
    E.MODEL.geom_size[gid] = [half, half, half]


def eval_grasp_ground_real(models, n=40, seed=21000):
    rng = np.random.default_rng(seed)
    out = []
    try:
        for ep in range(n):
            # 杂物 + 靠边 + 尺寸/朝向
            cube_xy, target, obstacles = L.simple_layout(rng)
            if ep % 3 == 0:  # 靠边
                th = rng.uniform(-0.7, 0.7)
                cube_xy = np.array([0.37 * np.cos(th), 0.37 * np.sin(th)])
            half = rng.uniform(0.014, 0.022)
            set_cube_size(half)
            end_pose = G.sample_end_pose(rng)
            cb = SK.Cerebellum(models, target, obstacles,
                               dr=DR3.sample_dr(rng),
                               rng=np.random.default_rng(seed + ep))
            try:
                cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
                yaw = rng.uniform(-np.pi, np.pi)
                E.DATA.qpos[6:9] = [cube_xy[0], cube_xy[1], half]
                E.DATA.qpos[9:13] = [np.cos(yaw / 2), 0, 0,
                                     np.sin(yaw / 2)]
                mujoco.mj_forward(E.MODEL, E.DATA)
                cb.search_observe()
                r = cb.grasp_ground(end_pose=end_pose)
                cube = E.cube_pos()
                out.append({
                    "success": bool(np.linalg.norm(
                        cube - np.asarray(end_pose["pos"])) < 0.06
                        and cube[2] > 0.055),
                    "collided": cb.collision_steps > 0})
            finally:
                cb.close()
    finally:
        set_cube_size(0.018)
    return {"n": n, "success_rate": float(np.mean(
        [o["success"] for o in out])),
        "collision_rate": float(np.mean([o["collided"] for o in out])),
        "scenario": "clutter+size28-44mm+yaw+edge+DR"}


def eval_grasp_air_real(models, n=40, seed=22000):
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out = []
    for ep in range(n):
        ac = G.sample_air_cube(rng)
        ac["sway_amp"] = float(rng.uniform(0.004, 0.010))  # 手晃
        # 手掌遮挡代理：物体下方 6cm 处障碍进入视觉（橙色块近似手）
        hand = {"xy": ac["pos"][:2] + np.array([0.03, 0.0]),
                "h": max(ac["pos"][2] - 0.06, 0.04), "r": 0.045,
                "type": "box"}
        end_pose = G.sample_end_pose(rng)
        cb = SK.Cerebellum(models, target, [hand],
                           dr=DR3.sample_dr(rng),
                           rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(ac["pos"][:2], rng=np.random.default_rng(seed + ep))
            cb.search_observe()
            r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
            cube = E.cube_pos()
            out.append({
                "success": bool(np.linalg.norm(
                    cube - np.asarray(end_pose["pos"])) < 0.06
                    and cube[2] > 0.055),
                "held": bool(cube[2] > 0.055)})
        finally:
            cb.close()
    return {"n": n, "success_rate": float(np.mean(
        [o["success"] for o in out])),
        "held_rate": float(np.mean([o["held"] for o in out])),
        "scenario": "hand_sway4-10mm+hand_occlusion_proxy+DR"}


def eval_chain_real(models, n=40, seed=23000):
    """carry 真实障碍 + place 目标遮挡/边缘：组合链 DR 评估。"""
    rng = np.random.default_rng(seed)
    out = []
    for ep in range(n):
        cube_xy, target, obstacles = L.simple_layout(rng)
        # 真实障碍：杯子(圆柱)/盒子/工具(长盒) 放在路径附近
        for k, (ty, h, r) in enumerate([("cylinder", 0.11, 0.035),
                                        ("box", 0.08, 0.05),
                                        ("box", 0.04, 0.07)]):
            u = rng.uniform(0.3, 0.7)
            c = (1 - u) * cube_xy + u * target \
                + rng.normal(0, 0.05, 2)
            if np.linalg.norm(c - cube_xy) > 0.13 \
                    and np.linalg.norm(c - target) > 0.13:
                obstacles = obstacles[:3] + [
                    {"xy": c, "h": h, "r": r, "type": ty}]
                break
        if ep % 3 == 0:  # 目标靠边缘 + 旁置遮挡
            th = rng.uniform(-0.6, 0.6)
            target = np.array([0.38 * np.cos(th), 0.38 * np.sin(th)])
        r = SK.run_episode(models, cube_xy, target, obstacles,
                           rng=np.random.default_rng(seed + ep),
                           dr=DR3.sample_dr(rng))
        out.append(r)
    return {"n": n,
            "lift_rate": float(np.mean([r["lifted"] for r in out])),
            "place_rate": float(np.mean([r["placed"] for r in out])),
            "collision_rate": float(np.mean(
                [r["collided"] for r in out])),
            "scenario": "cup/box/tool_obstacles+edge_target+DR"}


def eval_place_air_real(models, n=30, seed=24000):
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out = []
    for ep in range(n):
        pose = G.sample_end_pose(rng)
        cube_pos = np.array([rng.uniform(0.22, 0.32),
                             rng.uniform(-0.12, 0.12), 0.17])
        cb = SK.Cerebellum(models, target, [], dr=DR3.sample_dr(rng),
                           rng=np.random.default_rng(seed + ep))
        try:
            setup_holding(cb, cube_pos, np.random.default_rng(seed + ep))
            r = cb.place_air(pose,
                             takeaway_after=int(rng.integers(30, 120)))
            out.append(r)
        finally:
            cb.close()
    return {"n": n, "success_rate": float(np.mean(
        [r["status"] == "success" for r in out])),
        "mean_arrival_err_cm": float(np.mean(
            [r["arrival_err_est_m"] for r in out]) * 100),
        "mean_hold_std_mm": float(np.mean(
            [r["hold_std_m"] for r in out]) * 1000),
        "scenario": "handover_pose_random+takeaway_timing_random+DR"}


def main():
    models = SK.load_skill_models()
    res = {}
    res["grasp_ground"] = eval_grasp_ground_real(models)
    print("grasp_ground", res["grasp_ground"], flush=True)
    res["grasp_air"] = eval_grasp_air_real(models)
    print("grasp_air", res["grasp_air"], flush=True)
    res["chain_carry_place"] = eval_chain_real(models)
    print("chain", res["chain_carry_place"], flush=True)
    res["place_air"] = eval_place_air_real(models)
    print("place_air", res["place_air"], flush=True)
    res["home"] = eval_home(models)
    print("home", res["home"], flush=True)
    path = os.path.join(HERE, "metrics_v0.7.json")
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
        m["realistic_eval"] = res
        with open(path, "w") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
