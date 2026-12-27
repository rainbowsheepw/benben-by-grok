"""v0.7.6/v0.7.7 最终评估（配对种子 seed8000 规格）。

用法: python eval_v076_v077.py <part>
part: grasp_mono_std/grasp_mono_dr/grasp_stereo_std/grasp_stereo_dr
      carry_<mono|stereo>_<air_ground|air_air>_<std|dr>
      chain_<mono|stereo>_<std|dr>
结果写 eval_parts/<part>.json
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
import skills_v076 as SK6
import skills_v077 as SK7
import layout_simple as L
from scan_air_v076 import make_specs, SEED
from eval_v075 import sample_dest

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
CLS = {"mono": SK6.CerebellumV076, "stereo": SK7.CerebellumV077}
# v0.7.6 最优参数（扫描结论）同步到 mono 类
SK6.CerebellumV076.AIR_SEAT_Z = 0.005


def eval_grasp(kind, dr):
    specs = make_specs(50, dr=dr)
    rows = []
    for ep, (tgt, obs, ac, drspec) in enumerate(specs):
        cb = CLS[kind](models, tgt, obs, dr=drspec,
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
                "stereo_ok": getattr(cb.vision, "stereo_ok", None),
                "stereo_fail": getattr(cb.vision, "stereo_fail",
                                       None)})
            print(kind, dr, ep, rows[-1]["success"], flush=True)
        finally:
            cb.close()
    held = [r for r in rows if r["holding"]]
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
                [r["stereo_ok"] for r in rows
                 if r["stereo_ok"] is not None])) if kind == "stereo"
            else None,
            "stereo_fail_mean": float(np.mean(
                [r["stereo_fail"] for r in rows
                 if r["stereo_fail"] is not None]))
            if kind == "stereo" else None}


def eval_carry(kind, carry, dr):
    specs = make_specs(50, dr=dr)
    dest_rng = np.random.default_rng(9100)
    rows = []
    for ep, (tgt, obs, ac, drspec) in enumerate(specs):
        cb = CLS[kind](models, tgt, obs, dr=drspec,
                       rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            holding0 = bool(cb._holding()
                            and E.cube_pos()[2] > 0.05)
            end_kind = "ground" if carry.endswith("ground") else "air"
            dest, dp = sample_dest(dest_rng, end_kind, obs,
                                   ac["pos"][:2])
            res = getattr(cb, "carry_" + carry)(dest, dp)
            cube = E.cube_pos()
            if end_kind == "ground":
                err = float(np.linalg.norm(cube[:2] - dest[:2])
                            * 100)
                pos_ok = err < 6 and cube[2] < 0.05
            else:
                err = float(np.linalg.norm(cube - dest) * 100)
                pos_ok = err < 6 and bool(cb._holding())
            rows.append({
                "holding0": holding0,
                "success": bool(pos_ok
                                and res["pitch_err_deg"] <= 15),
                "err_cm": err,
                "pitch_err_deg": float(res["pitch_err_deg"]),
                "slipped": bool(res.get("slipped")),
                "collided": bool(res.get("collision_steps", 0) > 0)})
            print(kind, carry, dr, ep, holding0,
                  rows[-1]["success"], flush=True)
        finally:
            cb.close()
    held = [r for r in rows if r["holding0"]]
    return {"n": 50,
            "grasp_held_rate": float(np.mean(
                [r["holding0"] for r in rows])),
            "success_rate_e2e": float(np.mean(
                [r["success"] for r in rows])),
            "carry_success_given_holding": float(np.mean(
                [r["success"] for r in held])) if held else None,
            "slip_rate_given_holding": float(np.mean(
                [r["slipped"] for r in held])) if held else None,
            "mean_err_cm_given_holding": float(np.mean(
                [r["err_cm"] for r in held])) if held else None,
            "collision_rate_given_holding": float(np.mean(
                [r["collided"] for r in held])) if held else None}


def eval_chain(kind, dr):
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    dr_rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        cb = CLS[kind](
            models, t, o,
            dr=SK3.sample_dr_v073(dr_rng) if dr else None,
            rng=np.random.default_rng((6000 if dr else 5000) + i))
        try:
            # 复用 v076 调度但用本类实例：手动串联同 run_episode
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
            print("chain", kind, dr, i, res[-1], flush=True)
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
    out_path = os.path.join(HERE, "eval_parts", part + ".json")
    if os.path.exists(out_path):
        print("exists", part)
        return
    toks = part.split("_")
    dr = toks[-1] == "dr"
    if toks[0] == "grasp":
        out = eval_grasp(toks[1], dr)
    elif toks[0] == "carry":
        out = eval_carry(toks[1], "_".join(toks[2:-1]), dr)
    elif toks[0] == "chain":
        out = eval_chain(toks[1], dr)
    json.dump(out, open(out_path, "w"), ensure_ascii=False,
              indent=2)
    print(part, json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
