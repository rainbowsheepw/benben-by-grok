"""v0.7.3 同协议评估：组合链 seed999/50 标准+DR、各技能、
现实场景、hold 夹板。对比 v0.7.1（标准 94/64/8、DR 76/38/4）。
用法: eval_v073.py [model_path] [tag]
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import sys
import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v072 as SK2
import skills_v073 as SK3
import layout_simple as L
from train_v073 import set_cube_half

HERE = os.path.dirname(os.path.abspath(__file__))


def chain(models, layouts, dr=False):
    rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = SK3.run_episode_v073(
            models, c, t, o,
            rng=np.random.default_rng((6000 if dr else 5000) + i),
            dr=SK3.sample_dr_v073(rng) if dr else None,
            finish_home=True)
        res.append(r)
        print("chain", "dr" if dr else "std", i, r["lifted"],
              r["placed"], r["collided"], flush=True)
    stats = {}
    for skill in SK.MODEL_SKILLS + ["retry", "home"]:
        calls = [x for r in res for x in r["skill_calls"]
                 if x["skill"] == skill]
        if calls:
            stats[skill] = {
                "calls": len(calls),
                "success_rate": float(np.mean(
                    [x["status"] == "success" for x in calls]))}
    return {"n": len(res),
            "lift_rate": float(np.mean([r["lifted"] for r in res])),
            "place_rate": float(np.mean([r["placed"] for r in res])),
            "collision_rate": float(np.mean(
                [r["collided"] for r in res])),
            "mean_place_err_cm": float(np.mean(
                [r["place_err"] for r in res]) * 100),
            "skill_stats": stats}


def eval_grasp(models, mode, n=50, seed=7000):
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out = []
    for ep in range(n):
        end_pose = G.sample_end_pose(rng)
        if mode == "ground":
            cube_xy, tgt, obstacles = L.simple_layout(rng)
            ac = None
        else:
            ac = G.sample_air_cube(rng)
            cube_xy, tgt, obstacles = ac["pos"][:2], target, []
        cb = SK3.CerebellumV073(models, tgt, obstacles,
                                rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            if mode == "ground":
                cb.search_observe()
                r = cb.grasp_ground(end_pose=end_pose)
            else:
                r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
            cube = E.cube_pos()
            out.append({
                "success": bool(np.linalg.norm(
                    cube - end_pose["pos"]) < 0.06
                    and cube[2] > 0.055),
                "held": bool(cube[2] > 0.055),
                "end_err_cm": float(np.linalg.norm(
                    cube - end_pose["pos"]) * 100),
                "collided": cb.collision_steps > 0})
        finally:
            cb.close()
    return {"n": n,
            "success_rate": float(np.mean(
                [o["success"] for o in out])),
            "held_rate": float(np.mean([o["held"] for o in out])),
            "mean_end_err_cm": float(np.mean(
                [o["end_err_cm"] for o in out])),
            "collision_rate": float(np.mean(
                [o["collided"] for o in out]))}


def eval_realistic(models, n=40, seed=21000):
    """现实场景 grasp_ground：杂物+尺寸28-44+yaw+靠边+DR。"""
    rng = np.random.default_rng(seed)
    out = []
    for ep in range(n):
        cube_xy, target, obstacles = L.simple_layout(rng)
        if ep % 3 == 0:
            th = rng.uniform(-0.7, 0.7)
            cube_xy = np.array([0.37 * np.cos(th),
                                0.37 * np.sin(th)])
        half = float(rng.uniform(0.014, 0.022))
        end_pose = G.sample_end_pose(rng)
        cb = SK3.CerebellumV073(
            models, target, obstacles, dr=SK3.sample_dr_v073(rng),
            rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            set_cube_half(half)
            yaw = rng.uniform(-np.pi, np.pi)
            E.DATA.qpos[6:9] = [cube_xy[0], cube_xy[1], half]
            E.DATA.qpos[9:13] = [np.cos(yaw / 2), 0, 0,
                                 np.sin(yaw / 2)]
            mujoco.mj_forward(E.MODEL, E.DATA)
            cb.search_observe()
            cb.grasp_ground(end_pose=end_pose)
            cube = E.cube_pos()
            out.append({
                "success": bool(np.linalg.norm(
                    cube - end_pose["pos"]) < 0.06
                    and cube[2] > 0.055),
                "held": bool(cube[2] > 0.055),
                "collided": cb.collision_steps > 0})
        finally:
            cb.close()
            set_cube_half(0.018)
    return {"n": n, "scenario": "clutter+size28-44mm+yaw+edge+DR",
            "success_rate": float(np.mean(
                [o["success"] for o in out])),
            "held_rate": float(np.mean([o["held"] for o in out])),
            "collision_rate": float(np.mean(
                [o["collided"] for o in out]))}


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 \
        else "skill_models_v0.7.3.pkl"
    tag = sys.argv[2] if len(sys.argv) > 2 else "v073"
    models = SK.load_skill_models(model_path)
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    out = {"model": model_path}
    out["chain_standard"] = chain(models, layouts, dr=False)
    print("chain_standard", json.dumps(out["chain_standard"]),
          flush=True)
    out["chain_dr"] = chain(models, layouts, dr=True)
    print("chain_dr", json.dumps(out["chain_dr"]), flush=True)
    out["grasp_ground"] = eval_grasp(models, "ground")
    print("grasp_ground", out["grasp_ground"], flush=True)
    out["grasp_air"] = eval_grasp(models, "air")
    print("grasp_air", out["grasp_air"], flush=True)
    out["realistic_grasp_ground"] = eval_realistic(models)
    print("realistic", out["realistic_grasp_ground"], flush=True)
    with open(os.path.join(HERE, f"metrics_{tag}.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
