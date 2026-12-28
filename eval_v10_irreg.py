"""笨笨 v1.0 异形物体深度残差 RL 评测脚本（eval_v10_irreg.py）。

与 v0.9 完全同口径（max_workers=2）：
1. 基准：irreg_specs(60, 41000)
2. 留出泛化集：seed=52000 (n=60) 与 seed=63000 (n=60)
对比：v0.9 闭环零残差底盘（params=None）vs v1.0 深度残差 RL（policy_v10_irreg.npz）。
输出 /workspace/benben/metrics_v10_irreg.json。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v08.xml")
import json
import time
from multiprocessing import Pool

import numpy as np

import train_v08 as T8
import train_v10_irreg as T10

HERE = os.path.dirname(os.path.abspath(__file__))


def merge_evals(ev_list):
    total_n = sum(e["n"] for e in ev_list)
    fams = {}
    for e in ev_list:
        for k, v in e["by_family"].items():
            fams.setdefault(k, [0, 0.0])
            fams[k][0] += v["n"]
            fams[k][1] += v["n"] * v["held_rate"]
    return {
        "n": total_n,
        "holding_rate": float(sum(e["n"] * e["holding_rate"] for e in ev_list) / total_n),
        "reward_v08_mean": float(sum(e["n"] * e["reward_v08_mean"] for e in ev_list) / total_n),
        "collision_steps_mean": float(sum(e["n"] * e["collision_steps_mean"] for e in ev_list) / total_n),
        "recovery_rate": float(sum(e["n"] * e["recovery_rate"] for e in ev_list) / total_n),
        "by_family": {
            k: {"n": int(cnt), "held_rate": float(hits / cnt)}
            for k, (cnt, hits) in sorted(fams.items())
        },
    }


def _paired(a, b):
    """逐集对比：b 相对 a 新增成功 / 丢失成功的集数。"""
    ea, eb = a.get("episodes", []), b.get("episodes", [])
    gained = sum((not x["holding"]) and y["holding"] for x, y in zip(ea, eb))
    lost = sum(x["holding"] and (not y["holding"]) for x, y in zip(ea, eb))
    return {"gained": int(gained), "lost": int(lost)}


def run_full_eval(policy_path=None, train_log=None, out_path=None):
    t0 = time.time()
    policy_path = policy_path or os.path.join(HERE, "policy_v10_irreg.npz")
    out_path = out_path or os.path.join(HERE, "metrics_v10_irreg.json")
    pol = T10.PPOActorCriticV10()
    pol.load(np.load(policy_path))
    params_rl = pol.params()
    if train_log is None:
        lp = os.path.join(HERE, "train_log_v10_irreg.json")
        train_log = json.load(open(lp)) if os.path.exists(lp) else {}
    v09_path = os.path.join(HERE, "metrics_v09_irreg.json")
    v09 = json.load(open(v09_path)) if os.path.exists(v09_path) else {}

    out = {
        "version": "v1.0_irreg",
        "date": "2026-12-27",
        "method": "v0.9 closed-loop chassis + deep residual PPO (3x wider residual bounds, 49D shape/geometry-aware obs with running normalization, 64x64 actor/critic, dense phase rewards, extra post-close grip decision, hard-shape oversampling, 40 PPO iters)",
        "policy": policy_path,
        "reference_v09": {
            "benchmark_seed41000_n60": v09.get("benchmark_seed41000_n60"),
            "heldout_seeds": v09.get("heldout_seeds"),
            "heldout_combined_n120": v09.get("heldout_combined_n120"),
        },
        "benchmark_seed41000_n60": {},
        "heldout_seeds": {},
        "training_summary": {
            "total_episodes": train_log.get("total_episodes"),
            "wall_s": train_log.get("wall_s"),
            "best_val_holding_rate": train_log.get("best_val_holding_rate"),
            "best_iter": train_log.get("best_iter"),
            "zero_val_holding_rate": train_log.get("zero_val_holding_rate"),
            "n_iters": len(train_log.get("iters", [])),
            "val_seed": train_log.get("val_seed"),
        },
    }

    with Pool(min(2, T10.MAX_WORKERS)) as pool:
        specs_41k = T8.irreg_specs(60, 41000)
        evs = {}
        for name, params in [("v10_closed_loop_zero", None), ("v10_deep_residual_rl", params_rl)]:
            ev = T10.eval_on_specs(pool, specs_41k, params, 41000, max_retries=1, keep_rows=True)
            evs[name] = ev
            fams_str = {k: round(v["held_rate"] * 100, 1) for k, v in ev["by_family"].items()}
            print(f"[bench 41000] {name:22s}: held={ev['holding_rate']*100:5.1f}% rew={ev['reward_v08_mean']:.3f} "
                  f"col={ev['collision_steps_mean']:.2f} rec={ev['recovery_rate']*100:.1f}% fams={fams_str}", flush=True)
        evs_pair = _paired(evs["v10_closed_loop_zero"], evs["v10_deep_residual_rl"])
        out["benchmark_seed41000_n60"] = {**evs, "rl_vs_zero_paired": evs_pair}

        ho_zero, ho_rl = [], []
        for hseed in (52000, 63000):
            hspecs = T8.irreg_specs(60, hseed)
            ev_z = T10.eval_on_specs(pool, hspecs, None, hseed, max_retries=1, keep_rows=True)
            ev_r = T10.eval_on_specs(pool, hspecs, params_rl, hseed, max_retries=1, keep_rows=True)
            out["heldout_seeds"][f"seed_{hseed}_n60"] = {
                "v10_closed_loop_zero": ev_z,
                "v10_deep_residual_rl": ev_r,
                "rl_vs_zero_paired": _paired(ev_z, ev_r),
            }
            ho_zero.append(ev_z)
            ho_rl.append(ev_r)
            for tag, ev in [("zero", ev_z), ("rl  ", ev_r)]:
                fams_str = {k: round(v["held_rate"] * 100, 1) for k, v in ev["by_family"].items()}
                print(f"[heldout {hseed}] {tag}: held={ev['holding_rate']*100:5.1f}% rew={ev['reward_v08_mean']:.3f} "
                      f"col={ev['collision_steps_mean']:.2f} fams={fams_str}", flush=True)

        out["heldout_combined_n120"] = {
            "v10_closed_loop_zero": merge_evals(ho_zero),
            "v10_deep_residual_rl": merge_evals(ho_rl),
        }

    out["eval_wall_s"] = round(time.time() - t0, 1)
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    c = out["heldout_combined_n120"]
    print(f"[summary] bench zero={out['benchmark_seed41000_n60']['v10_closed_loop_zero']['holding_rate']*100:.1f}% "
          f"rl={out['benchmark_seed41000_n60']['v10_deep_residual_rl']['holding_rate']*100:.1f}% | "
          f"heldout120 zero={c['v10_closed_loop_zero']['holding_rate']*100:.1f}% "
          f"rl={c['v10_deep_residual_rl']['holding_rate']*100:.1f}%", flush=True)
    print(f"Saved {out_path} in {out['eval_wall_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_full_eval()
