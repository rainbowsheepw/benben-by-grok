"""笨笨 v1.0 地面抓取评估（grasp_ground v1.0 deep residual RL）。

用法：
  .venv/bin/python eval_v10_ground.py [--policy policy_v10_ground.npz] [--dev] [--tag xxx] [--out path.json] [--no-zero]
评估集与 v0.9/v0.95 完全一致：
  Benchmark std n=50 seed=31000, Benchmark realistic n=40 seed=21000,
  Held-out std n=50 seed=81000, Held-out realistic n=50 seed=91000。
默认同时评估 v1.0 零残差底座与给定策略，便于对比。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import sys, json, time
from multiprocessing import Pool
import numpy as np
import mujoco
import expert_grasp as E
from train_v073 import set_cube_half
from train_v08 import ground_specs, reward_ground
import closed_loop_v10_ground as CL

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WORKERS = 2


def run_ep(arg):
    ep, spec, params, seed, deterministic = arg
    cb = CL.ClosedLoopGroundV09(spec["target"], spec["obstacles"], dr=spec["dr"],
                                rng=np.random.default_rng(seed + ep))
    cb.cl_policy = None if params is None else CL.ClosedLoopActorCriticPPO().load(params)
    cb.cl_rng = np.random.default_rng(seed + 888000 + ep)
    cb.cl_deterministic = deterministic
    try:
        cb.reset(spec["cube_xy"], rng=np.random.default_rng(seed + ep))
        if spec["realistic"]:
            set_cube_half(spec["half"])
            E.DATA.qpos[6:9] = [spec["cube_xy"][0], spec["cube_xy"][1], spec["half"]]
            yaw = spec["yaw"]
            E.DATA.qpos[9:13] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mujoco.mj_forward(E.MODEL, E.DATA)
        cb.search_observe()
        col0 = cb.collision_steps
        r = cb.grasp_ground(end_pose=spec["end_pose"])
        cols = int(cb.collision_steps - col0)
        return {"ep": ep, "realistic": bool(spec["realistic"]),
                "holding": bool(r["holding_true"]),
                "success": bool(r["holding_true"] and r["end_err_true_m"] < 0.06),
                "err_cm": float(r["end_err_true_m"]) * 100.0,
                "collision_steps": cols, "reward": reward_ground(r, cols),
                "reason": r.get("reason"), "steps": int(cb.step_count),
                "half": float(spec["half"]), "yaw": float(spec["yaw"]),
                "cube_xy": [float(v) for v in spec["cube_xy"]],
                "n_dec": len(cb._rl_traj),
                "events": dict(cb.v10_events)}
    finally:
        cb.close()
        set_cube_half(0.018)


def suites(dev=False):
    if dev:
        return {
            "dev_std": ([s for s in ground_specs(120, 69000) if not s["realistic"]][:50], 69000),
            "dev_realistic": ([s for s in ground_specs(120, 69000) if s["realistic"]][:50], 69000),
        }
    return {
        "std": ([s for s in ground_specs(100, 31000) if not s["realistic"]][:50], 31000),
        "realistic": ([s for s in ground_specs(80, 21000) if s["realistic"]][:40], 21000),
        "heldout_std": ([s for s in ground_specs(100, 81000) if not s["realistic"]][:50], 81000),
        "heldout_realistic": ([s for s in ground_specs(100, 91000) if s["realistic"]][:50], 91000),
    }


def agg(rows):
    return {"n": len(rows),
            "holding_rate": float(np.mean([r["holding"] for r in rows])),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "reward_mean": float(np.mean([r["reward"] for r in rows])),
            "err_cm_mean": float(np.mean([r["err_cm"] for r in rows])),
            "collision_steps_mean": float(np.mean([r["collision_steps"] for r in rows])),
            "zero_collision_rate": float(np.mean([r["collision_steps"] == 0 for r in rows]))}


def evaluate(params=None, dev=False, include_zero=True, pool=None):
    out = {}
    own = pool is None
    if own:
        pool = Pool(MAX_WORKERS)
    try:
        for name, (specs, seed) in suites(dev).items():
            variants = []
            if include_zero or params is None:
                variants.append(("zero", None))
            if params is not None:
                variants.append(("rl", params))
            for v, p in variants:
                rows = pool.map(run_ep, [(ep, s, p, seed, True) for ep, s in enumerate(specs)])
                out[f"{v}_{name}"] = {"agg": agg(rows), "rows": rows}
    finally:
        if own:
            pool.close()
            pool.join()
    return out


if __name__ == "__main__":
    dev = "--dev" in sys.argv
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ("dev" if dev else "final")
    pol = None
    if "--policy" in sys.argv:
        pol = dict(np.load(sys.argv[sys.argv.index("--policy") + 1]))
    out_path = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, f"eval_v10_ground_{tag}.json")
    t0 = time.time()
    out = evaluate(pol, dev=dev, include_zero="--no-zero" not in sys.argv)
    for k, v in out.items():
        a = v["agg"]
        fails = [r["ep"] for r in v["rows"] if not r["success"]]
        print(f"{k:26s} succ={a['success_rate']:.3f} hold={a['holding_rate']:.3f} err={a['err_cm_mean']:.2f} col={a['collision_steps_mean']:.1f} fails={fails}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("wall", round(time.time() - t0, 1))
