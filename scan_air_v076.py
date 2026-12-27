"""v0.7.6 座位深度 x 接近轨迹扫描（配对种子，同集对比变体）。

用法: python scan_air_v076.py <stage>
stage1: depth 0.5/1.0/1.4/2.0/2.5/3.0cm, n=30 标准
stage2: seat_z 0/0.5/1.0/1.8cm x 最优depth, n=30
stage3: pitch偏移 -8/0/+8, advance速度/容差, n=30
stage4: 坐实动作 none/push/retract/both, n=50 标准+DR
结果增量写 scan_air_v076.json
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
import layout_simple as L

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
OUT = os.path.join(HERE, os.environ.get("SCAN_OUT", "scan_air_v076.json"))
SEED = 8000


def make_specs(n, dr=False):
    rng = np.random.default_rng(SEED)
    dr_rng = np.random.default_rng(SEED + 999)
    specs = []
    for ep in range(n):
        cube_xy, tgt, obstacles = L.simple_layout(rng)
        ac = G.sample_air_cube(rng)
        specs.append((tgt, obstacles, ac,
                      SK3.sample_dr_v073(dr_rng) if dr else None))
    return specs


def run_variant(name, overrides, specs, dr=False):
    cls = type("V", (SK6.CerebellumV076,), overrides)
    rows = []
    for ep, (tgt, obstacles, ac, drspec) in enumerate(specs):
        cb = cls(models, tgt, obstacles, dr=drspec,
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
                "hand_min_cm": r.get("hand_min_dist_cm"),
                "pen_mm": r.get("max_penetration_mm"),
                "seat_depth_cm": r.get("seat_depth_cm"),
                "seat_before_cm": r.get("seat_depth_before_cm"),
                "err_cm": r["end_err_est_m"] * 100})
        finally:
            cb.close()
    held = [r for r in rows if r["holding"]]
    agg = {
        "n": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "held_rate": float(np.mean([r["holding"] for r in rows])),
        "hand_contact_rate": float(np.mean(
            [r["hand_contact"] for r in rows])),
        "hand_min_cm_mean": float(np.mean(
            [r["hand_min_cm"] for r in rows])),
        "pen_mm_mean": float(np.mean([r["pen_mm"] for r in rows])),
        "pen_mm_max": float(np.max([r["pen_mm"] for r in rows])),
        "seat_depth_cm_held": float(np.mean(
            [r["seat_depth_cm"] for r in held])) if held else None,
        "seat_before_cm_held": float(np.mean(
            [r["seat_before_cm"] for r in held])) if held else None,
        "err_cm_held": float(np.mean(
            [r["err_cm"] for r in held])) if held else None}
    print(name, json.dumps(agg), flush=True)
    return agg


def main():
    stage = sys.argv[1]
    out = {}
    if os.path.exists(OUT):
        out = json.load(open(OUT))
    if stage == "stage1":
        specs = make_specs(30)
        for d in (0.005, 0.010, 0.014, 0.020, 0.025, 0.030):
            key = f"depth_{d*100:.1f}cm"
            if key not in out:
                out[key] = run_variant(key, {"AIR_SEAT_DEPTH": d},
                                       specs)
                json.dump(out, open(OUT, "w"),
                          ensure_ascii=False, indent=2)
    elif stage == "stage2":
        depth = float(sys.argv[2])
        specs = make_specs(30)
        for z in (0.0, 0.005, 0.010, 0.018):
            key = f"depth{depth*100:.1f}_seatz_{z*100:.1f}cm"
            if key not in out:
                out[key] = run_variant(
                    key, {"AIR_SEAT_DEPTH": depth, "AIR_SEAT_Z": z},
                    specs)
                json.dump(out, open(OUT, "w"),
                          ensure_ascii=False, indent=2)
    elif stage == "stage3":
        depth = float(sys.argv[2]); z = float(sys.argv[3])
        specs = make_specs(30)
        variants = {
            "pitch_-8": {"AIR_PITCH_OFF_DEG": -8.0},
            "pitch_+8": {"AIR_PITCH_OFF_DEG": 8.0},
            "adv_slow_tol6": {"AIR_ADV_MAXDQ": 0.020,
                              "AIR_ADV_TOL": 0.006},
            "adv_fast_tol14": {"AIR_ADV_MAXDQ": 0.040,
                               "AIR_ADV_TOL": 0.014},
            "adv_slow_tol9": {"AIR_ADV_MAXDQ": 0.020},
            "adv_tol6": {"AIR_ADV_TOL": 0.006},
        }
        for name, ov in variants.items():
            key = f"depth{depth*100:.1f}_z{z*100:.1f}_{name}"
            if key not in out:
                ov = dict(ov, AIR_SEAT_DEPTH=depth, AIR_SEAT_Z=z)
                out[key] = run_variant(key, ov, specs)
                json.dump(out, open(OUT, "w"),
                          ensure_ascii=False, indent=2)
    elif stage == "stage4":
        depth = float(sys.argv[2]); z = float(sys.argv[3])
        extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
        for dr in (False, True):
            specs = make_specs(50, dr=dr)
            for act in os.environ.get("ACTS", "none,push,retract,both").split(","):
                key = (f"seat_action_{act}_"
                       f"{'dr' if dr else 'std'}")
                if key not in out:
                    ov = dict(extra, AIR_SEAT_DEPTH=depth,
                              AIR_SEAT_Z=z, AIR_SEAT_ACTION=act)
                    out[key] = run_variant(key, ov, specs, dr=dr)
                    json.dump(out, open(OUT, "w"),
                              ensure_ascii=False, indent=2)
    print("DONE", stage, flush=True)


if __name__ == "__main__":
    main()
