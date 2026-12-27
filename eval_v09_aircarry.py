"""Evaluation for v0.9 air-origin carry (carry_air_ground / carry_air_air).

Protocol identical to eval_v075.py carry evaluation:
  benchmark: seed=8000, n=50; layout rng seed 8000, dr rng seed 8999,
             episode rng seed 8000+ep; air cube sampled from the layout rng.
  held-out:  seed=18000, n=30, same structure.
Reports hold rate, end-to-end success, carry success given holding,
slip, collision, position error and pitch error.
max_workers <= 2.
"""
import argparse
import json
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time
from multiprocessing import Pool

import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v073 as SK3
import layout_simple as L
import closed_loop_v09_aircarry as AC

HERE = os.path.dirname(os.path.abspath(__file__))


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
        if any(np.linalg.norm(dest[:2] - o["xy"]) < 0.12 for o in obstacles):
            continue
        return dest, dp
    return dest, dp


def load_carry_policy(path):
    if not path or not os.path.exists(path):
        return None
    from train_v09_aircarry import ActorCriticResidual
    d = np.load(path, allow_pickle=True)
    p = ActorCriticResidual(AC.CARRY_OBS_DIM, AC.CARRY_BOUNDS)
    p.load_prefixed(d, "carry_")
    return p


def run_episode(arg):
    kind, ep, dr, seed, policy_path, air_policy, recovery, scale = arg
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    for _ in range(ep):
        L.simple_layout(rng)
        SK3.sample_dr_v073(dr_rng) if dr else None
        G.sample_air_cube(rng)
        cube_xy, tgt, obstacles = None, None, None
    # replay sequentially to keep the rng stream identical to eval_v075
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    for i in range(ep + 1):
        cube_xy, tgt, obstacles = L.simple_layout(rng)
        drs = SK3.sample_dr_v073(dr_rng) if dr else None
        ac = G.sample_air_cube(rng)
        end_kind = "ground" if kind.endswith("_ground") else "air"
        dest, dp = sample_dest(rng, end_kind, obstacles, ac["pos"][:2])
    cb = AC.CerebellumV09AirCarry(None, tgt, obstacles, dr=drs,
                                  rng=np.random.default_rng(seed + ep))
    cb.use_ground_recovery = bool(recovery)
    cb.carry_residual_scale = float(scale)
    if air_policy:
        cb.load_air_policy()
    cb.carry_policy = load_carry_policy(policy_path)
    cb.carry_deterministic = True
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(seed + ep))
        info = cb.pickup_air(ac)
        holding0 = bool(cb._holding() and E.cube_pos()[2] > 0.05)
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
        return {
            "ep": ep,
            "holding0": holding0,
            "recovered": bool(info.get("recovered")),
            "success": bool(pos_ok and pitch_err <= 15),
            "pos_ok": bool(pos_ok),
            "err_cm": err,
            "pitch_err_deg": pitch_err,
            "slipped": bool(res.get("slipped")),
            "collided": bool(res.get("collision_steps", 0) > 0),
            "reason": res.get("reason"),
            "steps": int(res["steps"]),
        }
    finally:
        cb.close()


def summarize(rows, n):
    held = [o for o in rows if o["holding0"]]
    m = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else None
    return {
        "n": n,
        "n_holding": len(held),
        "grasp_held_rate": m(rows, "holding0"),
        "recovery_rate": m(rows, "recovered"),
        "success_rate_e2e": m(rows, "success"),
        "carry_success_given_holding": m(held, "success"),
        "pos_ok_given_holding": m(held, "pos_ok"),
        "mean_err_cm_given_holding": m(held, "err_cm"),
        "mean_pitch_err_deg_given_holding": m(held, "pitch_err_deg"),
        "slip_rate_given_holding": m(held, "slipped"),
        "collision_rate_given_holding": m(held, "collided"),
        "collision_rate_all": m(rows, "collided"),
        "mean_steps_given_holding": m(held, "steps"),
    }


def eval_split(kind, n, dr, seed, policy_path, air_policy=False, recovery=True,
               scale=1.0, workers=2):
    args = [(kind, ep, dr, seed, policy_path, air_policy, recovery, scale) for ep in range(n)]
    t0 = time.time()
    with Pool(min(workers, 2)) as pool:
        rows = pool.map(run_episode, args)
    s = summarize(rows, n)
    s["wall_s"] = round(time.time() - t0, 1)
    return s, rows


SPLITS = [
    ("standard", 50, False, 8000),
    ("dr", 50, True, 8000),
    ("heldout_standard", 30, False, 18000),
    ("heldout_dr", 30, True, 18000),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--air-policy", action="store_true")
    ap.add_argument("--no-recovery", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--heldout-n", type=int, default=30)
    ap.add_argument("--kinds", default="carry_air_ground,carry_air_air")
    ap.add_argument("--splits", default="standard,dr,heldout_standard,heldout_dr")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", action="store_true")
    args = ap.parse_args()
    out = {"policy": args.policy, "air_policy": args.air_policy,
           "recovery": not args.no_recovery, "results": {}}
    for kind in args.kinds.split(","):
        for name, n, dr, seed in SPLITS:
            if name not in args.splits.split(","):
                continue
            nn = args.n if n == 50 else args.heldout_n
            s, rows = eval_split(kind, nn, dr, seed, args.policy, args.air_policy,
                                 not args.no_recovery, args.scale)
            key = f"{kind}_{name}"
            out["results"][key] = s
            if args.rows:
                out["results"][key]["rows"] = rows
            f = lambda v: "n/a" if v is None else f"{v*100:.1f}%"
            print(f"[{key}] n={nn} hold={f(s['grasp_held_rate'])} e2e={f(s['success_rate_e2e'])} "
                  f"cgh={f(s['carry_success_given_holding'])} slip={f(s['slip_rate_given_holding'])} "
                  f"col={f(s['collision_rate_given_holding'])} err={s['mean_err_cm_given_holding']:.2f}cm "
                  f"pitch={s['mean_pitch_err_deg_given_holding']:.2f}deg ({s['wall_s']}s)", flush=True)
            if args.rows:
                for r in rows:
                    if r["holding0"] and not r["success"]:
                        print("   fail", r, flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print("saved", args.out)


if __name__ == "__main__":
    main()
