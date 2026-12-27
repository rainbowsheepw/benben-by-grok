"""Evaluation for v0.9 airplace: carry_ground_air, place_air, search_observe."""
import argparse
import json
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import expert_grasp as E
import grasp_v07 as G
import skills_v073 as SK3
import layout_simple as L
import closed_loop_v09_airplace as AP

MAX_WORKERS = 2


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


def load_policy(path):
    if not path or not os.path.exists(path):
        return None
    from train_v09_airplace import ResidualPPO
    p = ResidualPPO()
    p.load(path)
    return p


def carry_ep(arg):
    ep, seed, dr, policy_path, retry = arg
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    for _ in range(ep):
        L.simple_layout(rng)
        if dr:
            SK3.sample_dr_v073(dr_rng)
    # reproduce the rng stream exactly as eval_v075 (sequential consumption)
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    layout = None
    drv = None
    for i in range(ep + 1):
        layout = L.simple_layout(rng)
        drv = SK3.sample_dr_v073(dr_rng) if dr else None
        cube_xy, tgt, obstacles = layout
        if i < ep:
            # consume the same random draws eval_v075 consumes per episode
            _consume(rng, cube_xy, obstacles)
    cb = AP.CerebellumV09AirPlace(None, tgt, obstacles, dr=drv,
                                  rng=np.random.default_rng(seed + ep))
    pol = load_policy(policy_path)
    cb.airplace_policy = pol
    cb.residual_deterministic = True
    try:
        cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
        cb.search_observe()
        cb.grasp_ground(end_pose=G.carry_ready_end_pose(cb._cube()[:2]))
        if retry and not (cb._holding() and E.cube_pos()[2] > 0.05):
            cb.retry(reason="regrasp", mode="ground")
        holding0 = bool(cb._holding() and E.cube_pos()[2] > 0.05)
        dest, dp = sample_dest(rng, "air", obstacles, cube_xy)
        res = cb.carry_ground_air(dest, dp, use_rl=pol is not None)
        cube = E.cube_pos()
        err = float(np.linalg.norm(cube - dest) * 100)
        pos_ok = err < 6 and bool(cb._holding())
        pitch_err = float(res["pitch_err_deg"])
        return {"ep": ep, "holding0": holding0,
                "success": bool(pos_ok and pitch_err <= 15),
                "pos_ok": bool(pos_ok), "err_cm": err,
                "pitch_err_deg": pitch_err,
                "slipped": bool(res.get("slipped")) and holding0,
                "collided": bool(res.get("collision_steps", 0) > 0),
                "steps": int(res["steps"]), "reason": res.get("reason")}
    finally:
        cb.close()


def _consume(rng, cube_xy, obstacles):
    # eval_v075 draws the destination AFTER grasp; the grasp itself consumes
    # no rng from the layout rng. Destination sampling depends on obstacles and
    # start xy only, so consume it here to keep the stream aligned.
    sample_dest(rng, "air", obstacles, cube_xy)


def summarize_carry(out):
    held = [o for o in out if o["holding0"]]
    f = lambda xs, k: float(np.mean([o[k] for o in xs])) if xs else None
    return {"n": len(out),
            "grasp_held_rate": f(out, "holding0"),
            "success_rate_e2e": f(out, "success"),
            "carry_success_given_holding": f(held, "success"),
            "pos_ok_given_holding": f(held, "pos_ok"),
            "mean_err_cm_given_holding": f(held, "err_cm"),
            "mean_pitch_err_deg_given_holding": f(held, "pitch_err_deg"),
            "slip_rate_given_holding": f(held, "slipped"),
            "collision_rate_given_holding": f(held, "collided"),
            "mean_steps_given_holding": f(held, "steps"),
            "n_held": len(held)}


def run_carry(seed, n, dr, policy_path=None, retry=False):
    args = [(ep, seed, dr, policy_path, retry) for ep in range(n)]
    with Pool(MAX_WORKERS) as pool:
        out = pool.map(carry_ep, args)
    s = summarize_carry(out)
    s["episodes"] = out
    return s


# ---------------------------------------------------------------- place_air
def setup_holding(cb, cube_pos, rng):
    cb.reset(cube_pos[:2], rng=rng)
    hold_spec = {"pos": np.asarray(cube_pos, float),
                 "quat": np.array([1.0, 0, 0, 0]), "sway_amp": 0.0,
                 "sway_freq": 1.0, "sway_phase": np.zeros(3)}
    hold = G.AirHold(hold_spec)
    goal = E.grasp_tip(np.asarray(cube_pos, float))
    for t in range(110):
        hold.apply()
        dq = E.ik_dq(goal, E.GRASP_PITCH, gain_p=0.5, max_dq=0.05)
        dq[5] = np.clip(0.30 - E.DATA.qpos[5], -0.03, 0.03) if t > 50 \
            else np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
        cb._execute(dq, "setup_hold")
    hold.release()
    cb._vision_update()
    return cb


def place_ep(arg):
    ep, n, seed, realistic = arg
    import domain_randomization_v3 as DR3
    rng = np.random.default_rng(seed)
    pose = cube_pos = None
    take = 60
    drv = None
    for i in range(ep + 1):
        pose = G.sample_end_pose(rng)
        cube_pos = np.array([rng.uniform(0.22, 0.32), rng.uniform(-0.12, 0.12), 0.17])
        if realistic:
            drv = DR3.sample_dr(rng)
            take = int(rng.integers(30, 120))
    cb = AP.CerebellumV09AirPlace(None, np.array([0.30, 0.10]), [], dr=drv,
                                  rng=np.random.default_rng(seed + ep))
    try:
        setup_holding(cb, cube_pos, np.random.default_rng(seed + ep))
        held_setup = bool(cb._holding())
        r = cb.place_air(pose, takeaway_after=take)
        cube_final = E.cube_pos()
        return {"ep": ep, "success": r["status"] == "success",
                "arrival_cm": float(r["arrival_err_est_m"] * 100),
                "arrival_true_cm": float(np.linalg.norm(
                    E.grasp_tip(np.asarray(pose["pos"], float), np.radians(pose["pitch_deg"]))
                    - E.tip_pos()) * 100),
                "hold_std_mm": float(r["hold_std_m"] * 1000),
                "taken": bool(r["taken"]), "held_setup": held_setup,
                "reason": r.get("reason"),
                "pitch_err_deg": float(r["pitch_err_deg"])}
    finally:
        cb.close()


def run_place(seed, n, realistic):
    with Pool(MAX_WORKERS) as pool:
        out = pool.map(place_ep, [(ep, n, seed, realistic) for ep in range(n)])
    return {"n": n,
            "success_rate": float(np.mean([o["success"] for o in out])),
            "mean_arrival_cm": float(np.mean([o["arrival_cm"] for o in out])),
            "mean_hold_std_mm": float(np.mean([o["hold_std_mm"] for o in out])),
            "taken_rate": float(np.mean([o["taken"] for o in out])),
            "episodes": out}


# ---------------------------------------------------------------- search
def search_ep(arg):
    ep, seed, dr = arg
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(6000 if dr else 5000)
    layout = None
    drv = None
    for i in range(ep + 1):
        layout = L.simple_layout(rng)
        drv = SK3.sample_dr_v073(dr_rng) if dr else None
    cube_xy, tgt, obstacles = layout
    ep_seed = (6000 if dr else 5000) + ep
    cb = AP.CerebellumV09AirPlace(None, tgt, obstacles, dr=drv,
                                  rng=np.random.default_rng(ep_seed))
    try:
        cb.reset(cube_xy, rng=np.random.default_rng(ep_seed))
        r = cb.search_observe()
        est_err = None
        if cb.cube_est is not None:
            est_err = float(np.linalg.norm(np.asarray(cb.cube_est)[:2] - E.cube_pos()[:2]) * 100)
        return {"ep": ep, "success": r["status"] == "success",
                "search_err_cm": float(r["search_err_m"] * 100),
                "visible": bool(r["cube_visible"]),
                "est_err_cm": est_err,
                "loc_ok_3cm": bool(est_err is not None and est_err < 3.0)}
    finally:
        cb.close()


def run_search(seed, n, dr):
    with Pool(MAX_WORKERS) as pool:
        out = pool.map(search_ep, [(ep, seed, dr) for ep in range(n)])
    ests = [o["est_err_cm"] for o in out if o["est_err_cm"] is not None]
    return {"n": n,
            "success_rate": float(np.mean([o["success"] for o in out])),
            "visible_rate": float(np.mean([o["visible"] for o in out])),
            "mean_search_err_cm": float(np.mean([o["search_err_cm"] for o in out])),
            "mean_cube_est_err_cm": float(np.mean(ests)) if ests else None,
            "loc_within_3cm_rate": float(np.mean([o["loc_ok_3cm"] for o in out])),
            "episodes": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True)
    ap.add_argument("--seed", type=int, default=8000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t = time.time()
    if a.skill == "carry":
        res = run_carry(a.seed, a.n, a.dr, a.policy, a.retry)
    elif a.skill == "place":
        res = run_place(a.seed, a.n, a.dr)
    elif a.skill == "search":
        res = run_search(a.seed, a.n, a.dr)
    res["wall_s"] = round(time.time() - t, 1)
    brief = {k: v for k, v in res.items() if k != "episodes"}
    print(json.dumps(brief), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
