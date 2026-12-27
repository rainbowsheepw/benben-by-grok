"""v0.7.8 最终评估：grasp_air 50 集标准+DR、组合链回归。

用法: python eval_v078.py <grasp_std|grasp_dr|chain_std|chain_dr>
协议同 eval_v076_v077（seed8000 规格 / seed999 布局）。
结果写 eval_parts/v078_<part>.json
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import sys
import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3
import skills_v078 as SK8
import layout_simple as L
from scan_air_v076 import make_specs, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")


def eval_grasp(dr):
    specs = make_specs(50, dr=dr)
    rows = []
    for ep, (tgt, obs, ac, drspec) in enumerate(specs):
        cb = SK8.CerebellumV078(models, tgt, obs, dr=drspec,
                                rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            rows.append({
                "success": r["status"] == "success",
                "holding": bool(r.get("holding")),
                "hand_contact": bool(r.get("hand_contact")),
                "seat_depth_cm": r.get("seat_depth_cm"),
                "err_cm": r["end_err_est_m"] * 100,
                "stereo_ok": cb.vision.stereo_ok,
                "stereo_fail": cb.vision.stereo_fail,
                "gate": dict(cb.vision.gate_counts)})
            print("grasp", dr, ep, rows[-1]["holding"], flush=True)
        finally:
            cb.close()
    held = [r for r in rows if r["holding"]]
    gate_tot = {}
    for r in rows:
        for k, v in r["gate"].items():
            gate_tot[k] = gate_tot.get(k, 0) + v
    return {"n": 50,
            "success_rate": float(np.mean(
                [r["success"] for r in rows])),
            "held_rate": float(np.mean(
                [r["holding"] for r in rows])),
            "hand_contact_rate": float(np.mean(
                [r["hand_contact"] for r in rows])),
            "seat_depth_cm_held": float(np.mean(
                [r["seat_depth_cm"] for r in held])) if held else None,
            "err_cm_held": float(np.mean(
                [r["err_cm"] for r in held])) if held else None,
            "stereo_ok_mean": float(np.mean(
                [r["stereo_ok"] for r in rows])),
            "stereo_fail_mean": float(np.mean(
                [r["stereo_fail"] for r in rows])),
            "gate_totals": gate_tot}


def eval_chain(dr):
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    dr_rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        cb = SK8.CerebellumV078(
            models, t, o,
            dr=SK3.sample_dr_v073(dr_rng) if dr else None,
            rng=np.random.default_rng((6000 if dr else 5000) + i))
        try:
            cb.reset(c, rng=np.random.default_rng(
                (6000 if dr else 5000) + i))
            cb.search_observe()
            end_pose = G.carry_ready_end_pose(cb._cube()[:2])
            placed = False
            first = True
            while True:
                if first:
                    g = cb.grasp_ground(end_pose=end_pose)
                    first = False
                else:
                    g = cb.retry(reason="regrasp", mode="ground",
                                 end_pose=end_pose)
                grasp_ok = g["status"] == "success" or (
                    g.get("holding")
                    and (g.get("cube_z_est") or 0) > 0.08)
                if not grasp_ok:
                    if cb.attempts >= 3:
                        break
                    continue
                cc = cb.carry_ground_ground(
                    np.array([t[0], t[1], 0.018]), 68.0)
                if cc["status"] == "success":
                    placed = True
                    break
                if cb.attempts >= 3:
                    break
            cb.home()
            final = E.cube_pos()
            perr = float(np.linalg.norm(final[:2] - np.asarray(t)))
            res.append({"lifted": bool(cb.lifted),
                        "placed": bool(perr < 0.06
                                       and final[2] < 0.05),
                        "collided": bool(cb.collision_steps > 0),
                        "place_err_cm": perr * 100})
            print("chain", dr, i, res[-1], flush=True)
        finally:
            cb.close()
    return {"n": 50,
            "lift_rate": float(np.mean([r["lifted"] for r in res])),
            "place_rate": float(np.mean([r["placed"] for r in res])),
            "collision_rate": float(np.mean(
                [r["collided"] for r in res])),
            "mean_place_err_cm": float(np.mean(
                [r["place_err_cm"] for r in res]))}


def main():
    part = sys.argv[1]
    os.makedirs(os.path.join(HERE, "eval_parts"), exist_ok=True)
    dr = part.endswith("_dr")
    out = eval_grasp(dr) if part.startswith("grasp") \
        else eval_chain(dr)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts", f"v078_{part}.json"), "w"),
        ensure_ascii=False, indent=2)
    print(part, json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
