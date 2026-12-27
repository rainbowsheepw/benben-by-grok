"""v0.7.4 同协议评估：组合链 seed999/50 标准+DR、单技能随机
结束位姿各 50。对比 v0.7.3（96/64/2、DR 96/50/2；
grasp_ground 34%/13.6cm、grasp_air 50%/18.9cm）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3
import skills_v074 as SK4
import layout_simple as L

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")


def chain(layouts, dr=False):
    rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = SK4.run_episode_v074(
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


def eval_grasp(mode, n=50, seed=7000):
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
        cb = SK4.CerebellumV074(models, tgt, obstacles,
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
                "pitch_err_deg": float(abs(
                    G.pitch_of_gripper() - end_pose["pitch_deg"])),
                "collided": cb.collision_steps > 0})
            print(mode, ep, out[-1]["success"], out[-1]["held"],
                  round(out[-1]["end_err_cm"], 1), flush=True)
        finally:
            cb.close()
    held = [o for o in out if o["held"]]
    return {"n": n,
            "success_rate": float(np.mean(
                [o["success"] for o in out])),
            "held_rate": float(np.mean([o["held"] for o in out])),
            "mean_end_err_cm": float(np.mean(
                [o["end_err_cm"] for o in out])),
            "held_mean_end_err_cm": float(np.mean(
                [o["end_err_cm"] for o in held])) if held else None,
            "mean_pitch_err_deg": float(np.mean(
                [o["pitch_err_deg"] for o in out])),
            "collision_rate": float(np.mean(
                [o["collided"] for o in out]))}


def main():
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    out = {"runtime": "v074 servo (scene_v073 pads + vision v4, "
                      "models v0.7.3_selected)"}
    out["chain_standard"] = chain(layouts, dr=False)
    print("chain_standard", json.dumps(out["chain_standard"]),
          flush=True)
    out["chain_dr"] = chain(layouts, dr=True)
    print("chain_dr", json.dumps(out["chain_dr"]), flush=True)
    out["grasp_ground_random_end"] = eval_grasp("ground")
    print("grasp_ground", out["grasp_ground_random_end"], flush=True)
    out["grasp_air_random_end"] = eval_grasp("air")
    print("grasp_air", out["grasp_air_random_end"], flush=True)
    if os.path.exists(os.path.join(HERE, "home_eval_v074.json")):
        with open(os.path.join(HERE, "home_eval_v074.json")) as f:
            out["home"] = json.load(f)
    with open(os.path.join(HERE, "metrics_v0.7.4.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
