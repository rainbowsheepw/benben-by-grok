"""笨笨 v0.9 异形物体全闭环 + 强化学习评测脚本（eval_v09_irreg.py）。

在以下基准上公平评测（max_workers=2）：
1. v0.8 原基准：irreg_specs(60, 41000)
   - v0.8 基线（metrics_v0.8.json 原始数据）
   - v0.9_closed_loop_zero（纯全闭环控制器，无 RL，隔离闭环控制增益）
   - v0.9_closed_loop_rl（全闭环控制器 + 训练好的 PPO Actor-Critic 策略 policy_v09_irreg.npz）
2. 独立留出泛化集：seed=52000 (n=60) 与 seed=63000 (n=60)，共 n=120 集
   - 对比 v0.9_closed_loop_zero 与 v0.9_closed_loop_rl，验证真实泛化能力。

输出结构化结果至 /workspace/benben/metrics_v09_irreg.json。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v08.xml")
import json
import time
from multiprocessing import Pool

import numpy as np

import train_v08 as T8
import train_v09_irreg as T9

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


def main():
    t0 = time.time()
    pol_path = os.path.join(HERE, "policy_v09_irreg.npz")
    pol = T9.PPOActorCriticV09()
    pol.load(np.load(pol_path))
    params_rl = pol.params()

    v08_metrics = json.load(open(os.path.join(HERE, "metrics_v0.8.json")))
    v08_irreg = v08_metrics["eval"]["irreg"]

    tlog_path = os.path.join(HERE, "train_log_v09_irreg.json")
    tlog = json.load(open(tlog_path)) if os.path.exists(tlog_path) else {}

    out = {
        "version": "v0.9_irreg",
        "date": "2026-12-27",
        "method": "Full closed-loop control (5DOF radial-vertical jaw frame + 180deg symmetry, multi-angle collision-aware candidate selection, live q5 pad-midpoint compensation, orientation-converged servoing, stall/slip/empty-pinch detection & live wrist-camera rescan recovery) + Phase-wise PPO Actor-Critic with GAE and hard-family balanced curriculum",
        "baseline_v08": v08_irreg,
        "benchmark_seed41000_n60": {},
        "heldout_seeds": {},
        "training_summary": {
            "total_episodes": tlog.get("total_episodes"),
            "wall_s": tlog.get("wall_s"),
            "best_val_holding_rate": tlog.get("best_val_holding_rate"),
            "n_iters": len(tlog.get("iters", [])),
        },
    }

    with Pool(2) as pool:
        specs_41k = T8.irreg_specs(60, 41000)
        for name, params in [("v09_closed_loop_zero", None), ("v09_closed_loop_rl", params_rl)]:
            ev = T9.eval_on_specs(pool, specs_41k, params, 41000, max_retries=1)
            out["benchmark_seed41000_n60"][name] = ev
            fams_str = {k: round(v["held_rate"] * 100, 1) for k, v in ev["by_family"].items()}
            print(f"[bench 41000] {name:22s}: held={ev['holding_rate']*100:5.1f}% rew={ev['reward_v08_mean']:.3f} col={ev['collision_steps_mean']:.2f} rec={ev['recovery_rate']*100:.1f}% fams={fams_str}", flush=True)

        ho_zero_list, ho_rl_list = [], []
        for hseed in (52000, 63000):
            hspecs = T8.irreg_specs(60, hseed)
            ev_z = T9.eval_on_specs(pool, hspecs, None, hseed, max_retries=1)
            ev_r = T9.eval_on_specs(pool, hspecs, params_rl, hseed, max_retries=1)
            out["heldout_seeds"][f"seed_{hseed}_n60"] = {
                "v09_closed_loop_zero": ev_z,
                "v09_closed_loop_rl": ev_r,
            }
            ho_zero_list.append(ev_z)
            ho_rl_list.append(ev_r)
            for tag, ev in [("zero", ev_z), ("rl  ", ev_r)]:
                fams_str = {k: round(v["held_rate"] * 100, 1) for k, v in ev["by_family"].items()}
                print(f"[heldout {hseed}] {tag}: held={ev['holding_rate']*100:5.1f}% rew={ev['reward_v08_mean']:.3f} col={ev['collision_steps_mean']:.2f} fams={fams_str}", flush=True)

        out["heldout_combined_n120"] = {
            "v09_closed_loop_zero": merge_evals(ho_zero_list),
            "v09_closed_loop_rl": merge_evals(ho_rl_list),
        }

    out["eval_wall_s"] = round(time.time() - t0, 1)
    out_path = os.path.join(HERE, "metrics_v09_irreg.json")
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_path} in {out['eval_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
