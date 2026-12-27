"""v0.7.5 评估：四种搬运各随机终点位姿 50 集（标准+DR）+
组合链回归 seed999/50（对比 v0.7.4 98/90/0、DR 96/80/2）。

搬运评估口径：先 grasp_ground/grasp_air 到搬运就绪位，再调用
对应 carry 技能。成功=终点位置误差<6cm 且 pitch 误差<=15°
且（空中终点仍持物/地面终点已落桌）。同时报端到端成功率与
持物条件下搬运成功率（抓取失败不算搬运的账，但如实呈现）。
滑脱率/接触率只统计搬运阶段。增量写 metrics_v0.7.5.json。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3
import skills_v075 as SK5
import layout_simple as L

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
OUT = os.path.join(HERE, "metrics_v0.7.5.json")


def save(out):
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def chain(layouts, dr=False):
    rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = SK5.run_episode_v075(
            models, c, t, o,
            rng=np.random.default_rng((6000 if dr else 5000) + i),
            dr=SK3.sample_dr_v073(rng) if dr else None,
            finish_home=True)
        res.append(r)
        print("chain", "dr" if dr else "std", i, r["lifted"],
              r["placed"], r["collided"], flush=True)
    stats = {}
    for skill in SK.MODEL_SKILLS + SK5.CARRY_SKILLS + ["retry", "home"]:
        calls = [x for r in res for x in r["skill_calls"]
                 if x["skill"] == skill]
        if calls:
            stats[skill] = {
                "calls": len(calls),
                "success_rate": float(np.mean(
                    [x["status"] == "success" for x in calls]))}
    grasp_calls = [x for r in res for x in r["skill_calls"]
                   if x["skill"] in ("grasp_ground", "retry")
                   and "pitch_deg" in x]
    return {"n": len(res),
            "lift_rate": float(np.mean([r["lifted"] for r in res])),
            "place_rate": float(np.mean([r["placed"] for r in res])),
            "collision_rate": float(np.mean(
                [r["collided"] for r in res])),
            "mean_place_err_cm": float(np.mean(
                [r["place_err"] for r in res]) * 100),
            "grasp_pitch_err_deg": float(np.mean(
                [abs(x["pitch_deg"] - 68.0)
                 for x in grasp_calls])) if grasp_calls else None,
            "skill_stats": stats}


def sample_dest(rng, end_kind, obstacles, start_xy):
    for _ in range(100):
        if end_kind == "ground":
            r = rng.uniform(0.18, 0.36)
            th = rng.uniform(-1.0, 1.0)
            dest = np.array([r * np.cos(th), r * np.sin(th), 0.018])
            dp = float(rng.uniform(25, 80))
        else:
            ep = G.sample_end_pose(rng)
            dest, dp = np.asarray(ep["pos"], float), ep["pitch_deg"]
        if np.linalg.norm(dest[:2] - start_xy) < 0.08:
            continue
        if any(np.linalg.norm(dest[:2] - o["xy"]) < 0.12
               for o in obstacles):
            continue
        return dest, dp
    return dest, dp


def eval_carry(kind, n=50, dr=False, seed=8000):
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    out = []
    for ep in range(n):
        cube_xy, tgt, obstacles = L.simple_layout(rng)
        cb = SK5.CerebellumV075(
            models, tgt, obstacles,
            dr=SK3.sample_dr_v073(dr_rng) if dr else None,
            rng=np.random.default_rng(seed + ep))
        try:
            if kind.startswith("carry_ground"):
                cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
                cb.search_observe()
                cb.grasp_ground(
                    end_pose=G.carry_ready_end_pose(cb._cube()[:2]))
                start_xy = cube_xy
            else:
                ac = G.sample_air_cube(rng)
                cb.reset(ac["pos"][:2],
                         rng=np.random.default_rng(seed + ep))
                cb.grasp_air(
                    end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                    air_cube=ac)
                start_xy = ac["pos"][:2]
            holding0 = bool(cb._holding()
                            and E.cube_pos()[2] > 0.05)
            end_kind = "ground" if kind.endswith("_ground") else "air"
            dest, dp = sample_dest(rng, end_kind, obstacles, start_xy)
            res = getattr(cb, kind)(dest, dp)
            cube = E.cube_pos()
            if end_kind == "ground":
                err = float(np.linalg.norm(cube[:2] - dest[:2]) * 100)
                placed = bool(cube[2] < 0.05)
                pos_ok = err < 6 and placed
            else:
                err = float(np.linalg.norm(cube - dest) * 100)
                pos_ok = err < 6 and bool(cb._holding())
            pitch_err = float(res["pitch_err_deg"])
            out.append({
                "holding0": holding0,
                "success": bool(pos_ok and pitch_err <= 15),
                "pos_ok": bool(pos_ok),
                "err_cm": err,
                "pitch_err_deg": pitch_err,
                "slipped": bool(res.get("slipped")),
                "collided": bool(res.get("collision_steps", 0) > 0),
                "steps": int(res["steps"])})
            print(kind, "dr" if dr else "std", ep,
                  "hold0", holding0, out[-1]["success"],
                  round(err, 1), round(pitch_err, 1), flush=True)
        finally:
            cb.close()
    held = [o for o in out if o["holding0"]]
    return {
        "n": n,
        "grasp_held_rate": float(np.mean(
            [o["holding0"] for o in out])),
        "success_rate_e2e": float(np.mean(
            [o["success"] for o in out])),
        "carry_success_given_holding": float(np.mean(
            [o["success"] for o in held])) if held else None,
        "pos_ok_given_holding": float(np.mean(
            [o["pos_ok"] for o in held])) if held else None,
        "mean_err_cm_given_holding": float(np.mean(
            [o["err_cm"] for o in held])) if held else None,
        "mean_pitch_err_deg_given_holding": float(np.mean(
            [o["pitch_err_deg"] for o in held])) if held else None,
        "slip_rate_given_holding": float(np.mean(
            [o["slipped"] for o in held])) if held else None,
        "collision_rate_given_holding": float(np.mean(
            [o["collided"] for o in held])) if held else None,
        "mean_steps_given_holding": float(np.mean(
            [o["steps"] for o in held])) if held else None}


def main():
    out = {"runtime": "v075 four-carry (scene_v073 pads + vision v4, "
                      "models v0.7.3_selected, pitch-balanced IK)"}
    if os.path.exists(OUT):
        with open(OUT) as f:
            out = json.load(f)
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    if "chain_standard" not in out:
        out["chain_standard"] = chain(layouts, dr=False)
        save(out)
        print("chain_standard", json.dumps(out["chain_standard"]),
              flush=True)
    if "chain_dr" not in out:
        out["chain_dr"] = chain(layouts, dr=True)
        save(out)
        print("chain_dr", json.dumps(out["chain_dr"]), flush=True)
    for kind in SK5.CARRY_SKILLS:
        for dr in (False, True):
            key = kind + ("_dr" if dr else "_standard")
            if key in out:
                continue
            out[key] = eval_carry(kind, dr=dr)
            save(out)
            print(key, json.dumps(out[key]), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
