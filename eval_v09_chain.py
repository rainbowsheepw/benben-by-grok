"""Evaluation harness for Benben v0.9 Chain (closed-loop + optional RL policy).

Exact v0.8 protocol:
  - std: layout seed=999 (n=50), episode rng seed=5000+ep, dr=None
  - dr:  layout seed=999 (n=50), dr_rng seed=6000, episode rng seed=6000+ep
Plus held-out generalization seeds:
  - heldout_std: layout seed=2027 (n=30), episode rng seed=15000+ep, dr=None
  - heldout_dr:  layout seed=2027 (n=30), dr_rng seed=16000, episode rng seed=16000+ep
Uses max_workers=2 to share CPU cleanly with parallel workers.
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
import closed_loop_v09_chain as CL9

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_policies(policy_path):
    if not policy_path or not os.path.exists(policy_path):
        return None, None
    from train_v09_chain import ActorCriticResidual
    d = np.load(policy_path, allow_pickle=True)
    gp = ActorCriticResidual(CL9.CHAIN_GRASP_OBS_DIM, CL9.CHAIN_GRASP_BOUNDS)
    pp = ActorCriticResidual(CL9.CHAIN_PLACE_OBS_DIM, CL9.CHAIN_PLACE_BOUNDS)
    gp.load_prefixed(d, "grasp_")
    pp.load_prefixed(d, "place_")
    return gp, pp


def run_single_chain_ep(arg):
    ep, layout, dr, ep_seed, policy_path = arg
    c, t, o = layout
    gp, pp = _load_policies(policy_path)
    cb = CL9.CerebellumV09Chain(
        models=None, target=t, obstacles=o, dr=dr,
        rng=np.random.default_rng(ep_seed))
    cb.chain_grasp_policy = gp
    cb.chain_place_policy = pp
    cb.residual_deterministic = True
    try:
        cb.reset(c, rng=np.random.default_rng(ep_seed))
        cb.search_observe()
        end_pose = G.carry_ready_end_pose(cb._cube()[:2])
        placed = False
        first = True
        fail_reasons = []
        while True:
            if first:
                g = cb.grasp_ground(end_pose=end_pose)
                first = False
            else:
                g = cb.retry(reason="regrasp", mode="ground",
                             end_pose=end_pose)
            grasp_ok = g["status"] == "success" or (
                g.get("holding") and (g.get("cube_z_est") or 0) > 0.08
            )
            if not grasp_ok:
                fail_reasons.append(f"grasp:{g.get('reason')}")
                if cb.attempts >= 3:
                    break
                continue
            cc = cb.carry_ground_ground(
                np.array([t[0], t[1], 0.018]), 68.0)
            if cc["status"] == "success":
                placed = True
                break
            fail_reasons.append(f"carry:{cc.get('reason')}")
            if cb.attempts >= 3:
                break
        cb.home()
        final = E.cube_pos()
        perr = float(np.linalg.norm(final[:2] - np.asarray(t)))
        return {
            "ep": ep,
            "lifted": bool(cb.lifted),
            "placed": bool(perr < 0.06 and final[2] < 0.05),
            "scheduler_placed": bool(placed),
            "collided": bool(cb.collision_steps > 0),
            "collision_steps": int(cb.collision_steps),
            "attempts": int(cb.attempts),
            "place_err_cm": float(perr * 100.0),
            "final_z_cm": float(final[2] * 100.0),
            "steps": int(cb.step_count),
            "fail_reasons": fail_reasons,
        }
    finally:
        cb.close()


def eval_split(layout_seed, n, dr_mode, dr_seed, ep_seed_base, policy_path, workers=2):
    rng = np.random.default_rng(layout_seed)
    layouts = [L.simple_layout(rng) for _ in range(n)]
    dr_rng = np.random.default_rng(dr_seed)
    drspecs = [SK3.sample_dr_v073(dr_rng) if dr_mode else None for _ in range(n)]
    args = [(ep, layouts[ep], drspecs[ep], ep_seed_base + ep, policy_path)
            for ep in range(n)]
    t0 = time.time()
    with Pool(min(workers, 2)) as pool:
        rows = pool.map(run_single_chain_ep, args)
    dt = time.time() - t0
    placed_errs = [r["place_err_cm"] for r in rows if r["placed"]]
    summary = {
        "n": n,
        "lift_rate": float(np.mean([r["lifted"] for r in rows])),
        "place_rate": float(np.mean([r["placed"] for r in rows])),
        "collision_rate": float(np.mean([r["collided"] for r in rows])),
        "mean_collision_steps": float(np.mean([r["collision_steps"] for r in rows])),
        "mean_place_err_cm": float(np.mean([r["place_err_cm"] for r in rows])),
        "median_place_err_cm": float(np.median([r["place_err_cm"] for r in rows])),
        "placed_only_mean_err_cm": float(np.mean(placed_errs)) if placed_errs else None,
        "mean_attempts": float(np.mean([r["attempts"] for r in rows])),
        "wall_s": round(dt, 1),
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=str, default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--heldout-n", type=int, default=30)
    ap.add_argument("--skip-heldout", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--verbose-fails", action="store_true")
    args = ap.parse_args()

    out = {"policy": args.policy, "splits": {}}
    splits = [
        ("std", 999, args.n, False, 6000, 5000),
        ("dr", 999, args.n, True, 6000, 6000),
    ]
    if not args.skip_heldout:
        splits += [
            ("heldout_std", 2027, args.heldout_n, False, 16000, 15000),
            ("heldout_dr", 2027, args.heldout_n, True, 16000, 16000),
        ]

    for name, lseed, n, drm, dseed, eseed in splits:
        summary, rows = eval_split(lseed, n, drm, dseed, eseed, args.policy, workers=2)
        out["splits"][name] = summary
        print(f"[{name}] n={n} lift={summary['lift_rate']*100:.1f}% "
              f"place={summary['place_rate']*100:.1f}% "
              f"col={summary['collision_rate']*100:.1f}% "
              f"err={summary['mean_place_err_cm']:.2f}cm "
              f"(med={summary['median_place_err_cm']:.2f}cm) "
              f"att={summary['mean_attempts']:.2f} ({summary['wall_s']}s)", flush=True)
        if args.verbose_fails:
            for r in rows:
                if not r["placed"] or r["collided"] or r["place_err_cm"] > 4.0:
                    print(f"  fail/high ep={r['ep']:2d} lifted={r['lifted']} placed={r['placed']} "
                          f"col={r['collision_steps']} err={r['place_err_cm']:.2f}cm "
                          f"z={r['final_z_cm']:.2f}cm att={r['attempts']} reasons={r['fail_reasons']}", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("Saved:", args.out, flush=True)


if __name__ == "__main__":
    main()
