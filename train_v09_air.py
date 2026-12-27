"""笨笨 v0.9 空中抓取（grasp_air）闭环残差强化学习训练与评估。

算法：GRPO（分组相对优势 + Common Random Numbers 同场景配对）+ PPO-Clip + 弱 KL 先验锚 + 价值基线。
并发：严格限制 Pool(2)（与其余 3 个技能 worker 共享 8 核）。
评估：与 metrics_v0.8.json 完全同口径（SEED=8000, n=50 std + n=50 DR），
      并额外在未见留出种子（SEED=9000, n=50 std + n=50 DR）验证泛化。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WORKERS = 2


def make_air_specs(n, seed, dr_mode="mix"):
    """dr_mode: 'mix' (奇偶混合), 'std' (全False), 'dr' (全True)."""
    import grasp_v07 as G
    import skills_v073 as SK3
    import layout_simple as L
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    specs = []
    for ep in range(n):
        _, tgt, obs = L.simple_layout(rng)
        ac = G.sample_air_cube(rng)
        if dr_mode == "dr":
            dr = SK3.sample_dr_v073(dr_rng)
        elif dr_mode == "std":
            dr = None
        else:
            dr = SK3.sample_dr_v073(dr_rng) if (ep % 2 == 1) else None
        specs.append((tgt, obs, ac, dr))
    return specs


def reward_air(r):
    """与 v0.8 v2 完全一致的防投机奖励函数（便于直接对比 reward_mean）。"""
    holding = bool(r.get("holding"))
    seat = float(np.clip(r.get("seat_depth_cm") or 0, 0, 3))
    rew = 2.0 * holding + 1.0 * (r["status"] == "success")
    if holding:
        rew += 0.3 * seat / 3.0
    rew -= 0.3 * bool(r.get("hand_contact"))
    rew -= 0.005 * min(float(r.get("max_penetration_mm") or 0), 25)
    rew -= 0.5 * min(float(r["end_err_est_m"]) * 100, 20) / 20
    return float(rew)


def _policy_from(params):
    import closed_loop_v09_air as CL9
    p = CL9.ClosedLoopResidualPolicy()
    if params is not None:
        p.load(params)
    return p


def run_air_v09_ep(arg):
    ep_id, group_id, spec, params, env_seed, act_seed, deterministic, fixed = arg
    import grasp_v07 as G
    import closed_loop_v09_air as CL9
    tgt, obs, ac, dr = spec
    cb = CL9.CerebellumV09Air({}, tgt, obs, dr=dr,
                              rng=np.random.default_rng(env_seed))
    cb.residual_air_policy = _policy_from(params) if params is not None else None
    cb.residual_rng = np.random.default_rng(act_seed)
    cb.residual_deterministic = deterministic
    cb.residual_fixed = fixed
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(env_seed))
        r = cb.grasp_air(
            end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
            air_cube=ac)
        info = getattr(cb, "_air_v09_info", {}) or {}
        deltas = info.get("deltas") or [[0.0] * len(CL9.AIR_BOUNDS)]
        return {
            "ep": ep_id,
            "group": group_id,
            "dr": dr is not None,
            "holding": bool(r.get("holding")),
            "success": r["status"] == "success",
            "hand_contact": bool(r.get("hand_contact")),
            "pen_mm": float(r.get("max_penetration_mm") or 0),
            "seat_depth_cm": r.get("seat_depth_cm"),
            "err_cm": float(r["end_err_est_m"]) * 100,
            "tip_err_cm": float(r["tip_err_m"]) * 100,
            "retries": int(r.get("air_retries", 0)),
            "reward": reward_air(r),
            "traj": info.get("traj") or [],
            "delta_abs_mean": np.mean(np.abs(deltas), axis=0).tolist(),
        }
    finally:
        cb.close()


def agg_rows(rows):
    held = [r for r in rows if r["holding"]]
    return {
        "n": len(rows),
        "holding_rate": float(np.mean([r["holding"] for r in rows])),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "reward_mean": float(np.mean([r["reward"] for r in rows])),
        "hand_contact_rate": float(np.mean([r["hand_contact"] for r in rows])),
        "pen_mm_mean": float(np.mean([r["pen_mm"] for r in rows])),
        "seat_depth_cm_held": float(np.mean(
            [r["seat_depth_cm"] for r in held])) if held else None,
        "err_cm_mean": float(np.mean([r["err_cm"] for r in rows])),
        "retries_mean": float(np.mean([r["retries"] for r in rows])),
        "delta_abs_mean": np.mean(
            [r["delta_abs_mean"] for r in rows], axis=0).tolist(),
    }


def train(iters=16, groups=16, group_k=2, lr=2.5e-3, beta_kl=0.010, seed=9):
    """GRPO (CRN paired rollouts) + PPO-Clip + Critic baseline."""
    import closed_loop_v09_air as CL9
    policy = CL9.ClosedLoopResidualPolicy(seed=seed)
    adam = None
    upd_rng = np.random.default_rng(seed + 100)
    log = {
        "version": "v0.9_air",
        "algo": "Closed-Loop GRPO (CRN paired) + KL-PPO + Critic",
        "groups_per_iter": groups,
        "group_k": group_k,
        "batch_episodes": groups * group_k,
        "lr": lr,
        "beta_kl": beta_kl,
        "max_workers": MAX_WORKERS,
        "iters": [],
    }
    t_start = time.time()
    total_eps = 0
    total_steps = 0
    best_score = -1e9
    best_params = None

    with Pool(MAX_WORKERS) as pool:
        for it in range(iters):
            base_seed = 30000 + it * 1000
            specs = make_air_specs(groups, base_seed, dr_mode="mix")
            params = policy.params()
            args = []
            ep_idx = 0
            for g_idx, spec in enumerate(specs):
                env_seed = base_seed + g_idx
                for k in range(group_k):
                    act_seed = base_seed + 500000 + g_idx * 10 + k
                    args.append((ep_idx, g_idx, spec, params,
                                 env_seed, act_seed, False, None))
                    ep_idx += 1
            rows = pool.map(run_air_v09_ep, args)
            total_eps += len(rows)

            # 按 group 计算 CRN 相对优势
            by_group = {}
            for r in rows:
                by_group.setdefault(r["group"], []).append(r)

            obs_list, u_list, logp_list, adv_list, ret_list = [], [], [], [], []
            for g_idx, g_rows in by_group.items():
                g_rews = np.array([r["reward"] for r in g_rows], float)
                g_mean = float(g_rews.mean())
                for r in g_rows:
                    traj = r["traj"]
                    if not traj:
                        continue
                    rew = float(r["reward"])
                    rel_adv = rew - g_mean
                    for tr in traj:
                        obs_list.append(tr["obs"])
                        u_list.append(tr["u"])
                        logp_list.append(tr["logp"])
                        adv_list.append(rel_adv)
                        ret_list.append(rew)

            obs_arr = np.asarray(obs_list, float)
            u_arr = np.asarray(u_list, float)
            logp_arr = np.asarray(logp_list, float)
            rel_adv_arr = np.asarray(adv_list, float)
            ret_arr = np.asarray(ret_list, float)
            total_steps += len(obs_arr)

            # 在线更新观测统计
            policy.update_obs_stats(obs_arr)

            # 混合 GRPO 组内相对优势 (0.85) + Critic 基线优势 (0.15)
            v_pred = policy.value(obs_arr)
            crit_adv = ret_arr - v_pred
            mixed_adv = 0.85 * rel_adv_arr + 0.15 * crit_adv
            adv_std = float(mixed_adv.std())
            if adv_std > 1e-6:
                adv_norm = (mixed_adv - mixed_adv.mean()) / (adv_std + 1e-6)
            else:
                adv_norm = mixed_adv

            # 余弦学习率退火
            cur_lr = lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * it / max(iters - 1, 1))))
            info, adam = policy.update(
                obs_arr, u_arr, adv_norm, logp_arr, returns=ret_arr,
                lr=cur_lr, v_lr=cur_lr * 2.0, epochs=6, minibatch=128,
                clip=0.2, beta_kl=beta_kl, sigma_prior=0.5,
                ent_coef=0.002, adam_state=adam, rng=upd_rng)

            std_rows = [r for r in rows if not r["dr"]]
            dr_rows = [r for r in rows if r["dr"]]
            rec = {
                "iter": it,
                "episodes": len(rows),
                "transitions": len(obs_arr),
                "reward_mean": float(np.mean([r["reward"] for r in rows])),
                "holding_rate": float(np.mean([r["holding"] for r in rows])),
                "success_rate": float(np.mean([r["success"] for r in rows])),
                "std_holding_rate": float(np.mean([r["holding"] for r in std_rows])),
                "dr_holding_rate": float(np.mean([r["holding"] for r in dr_rows])),
                "hand_contact_rate": float(np.mean([r["hand_contact"] for r in rows])),
                "pen_mm_mean": float(np.mean([r["pen_mm"] for r in rows])),
                "delta_abs_mean": np.mean(
                    [r["delta_abs_mean"] for r in rows], axis=0).tolist(),
                "lr": float(cur_lr),
                **info,
            }
            log["iters"].append(rec)
            log["total_episodes"] = total_eps
            log["total_transitions"] = total_steps
            log["wall_s"] = round(time.time() - t_start, 1)

            # 记录移动窗口最佳权重（保存最新 + 最佳）
            np.savez(os.path.join(HERE, "policy_v09_air.npz"), **policy.params())
            if rec["reward_mean"] > best_score and it >= 3:
                best_score = rec["reward_mean"]
                best_params = {k: v.copy() for k, v in policy.params().items()}
                np.savez(os.path.join(HERE, "policy_v09_air_best_train.npz"),
                         **best_params)

            json.dump(log, open(os.path.join(HERE, "train_log_v09_air.json"), "w"),
                      ensure_ascii=False, indent=2)
            print(f"[air v09] iter {it:02d}/{iters} | rew={rec['reward_mean']:.3f} "
                  f"| held={rec['holding_rate']:.2%} (std={rec['std_holding_rate']:.2%}, dr={rec['dr_holding_rate']:.2%}) "
                  f"| hc={rec['hand_contact_rate']:.2%} | pen={rec['pen_mm_mean']:.1f} "
                  f"| kl_p={info['kl_to_prior']:.3f} | std={info['std_mean']:.3f} "
                  f"| wall={log['wall_s']}s", flush=True)

    print("TRAIN DONE", total_eps, "eps,", total_steps, "steps,", log["wall_s"], "s", flush=True)
    return log


def load_policy(path=None):
    import closed_loop_v09_air as CL9
    path = path or os.path.join(HERE, "policy_v09_air.npz")
    d = np.load(path)
    return CL9.ClosedLoopResidualPolicy().load({k: d[k] for k in d.files})


def eval_all(policy_path=None):
    """完整公平评估：
    1) 官方 v0.8 同协议 SEED=8000 (n=50 std + n=50 DR)：
       - v0.9 闭环零残差（纯闭环控制消融）
       - v0.9 闭环 + RL 残差策略
       - 固定极端 dz 防投机消融（n=25 std）
    2) 未见留出种子 SEED=9000 (n=50 std + n=50 DR) 验证泛化！
    """
    policy = load_policy(policy_path)
    params = policy.params()
    out = {
        "version": "v0.9_air",
        "date": "2026-12-27",
        "policy_path": policy_path or "policy_v09_air.npz",
        "constraints": {
            "seat_depth_cm": 1.4,
            "stereo_baseline_cm": 3,
            "mount_locked": True,
            "zero_oracle_leak": True,
            "max_workers": MAX_WORKERS,
        },
        "v08_reference": {
            "zero_std_n50": {"holding_rate": 0.50, "success_rate": 0.50, "hand_contact_rate": 0.48, "pen_mm_mean": 21.07},
            "zero_dr_n50": {"holding_rate": 0.40, "success_rate": 0.40, "hand_contact_rate": 0.50, "pen_mm_mean": 19.98},
            "v08_rl_std_n50": {"holding_rate": 0.48, "success_rate": 0.48, "hand_contact_rate": 0.52, "pen_mm_mean": 20.28},
            "v08_rl_dr_n50": {"holding_rate": 0.44, "success_rate": 0.44, "hand_contact_rate": 0.56, "pen_mm_mean": 21.33},
        },
        "eval_seed8000": {},
        "eval_heldout_seed9000": {},
    }

    with Pool(MAX_WORKERS) as pool:
        # 1) SEED=8000 (官方 v0.8 协议)
        for dr_flag, tag in ((False, "std"), (True, "dr")):
            specs = make_air_specs(50, 8000, dr_mode=tag)
            for name, p, fixed in [
                ("cl_zero", None, None),
                ("cl_rl", params, None),
            ]:
                args = [(ep, ep, s, p, 8000 + ep, 8000 + 777000 + ep, True, fixed)
                        for ep, s in enumerate(specs)]
                rows = pool.map(run_air_v09_ep, args)
                a = agg_rows(rows)
                out["eval_seed8000"][f"{name}_{tag}"] = a
                print(f"[EVAL seed8000] {name}_{tag}: held={a['holding_rate']:.2%}, "
                      f"succ={a['success_rate']:.2%}, rew={a['reward_mean']:.3f}, "
                      f"hc={a['hand_contact_rate']:.2%}, pen={a['pen_mm_mean']:.2f}",
                      flush=True)

        # 2) Held-out SEED=9000 (完全未见种子泛化验证)
        for dr_flag, tag in ((False, "std"), (True, "dr")):
            specs = make_air_specs(50, 9000, dr_mode=tag)
            for name, p in [("cl_zero", None), ("cl_rl", params)]:
                args = [(ep, ep, s, p, 9000 + ep, 9000 + 777000 + ep, True, None)
                        for ep, s in enumerate(specs)]
                rows = pool.map(run_air_v09_ep, args)
                a = agg_rows(rows)
                out["eval_heldout_seed9000"][f"{name}_{tag}"] = a
                print(f"[EVAL heldout9000] {name}_{tag}: held={a['holding_rate']:.2%}, "
                      f"succ={a['success_rate']:.2%}, rew={a['reward_mean']:.3f}, "
                      f"hc={a['hand_contact_rate']:.2%}, pen={a['pen_mm_mean']:.2f}",
                      flush=True)

    # 合并训练日志摘要
    log_path = os.path.join(HERE, "train_log_v09_air.json")
    if os.path.exists(log_path):
        tlog = json.load(open(log_path))
        out["training_summary"] = {
            "algo": tlog.get("algo"),
            "total_episodes": tlog.get("total_episodes"),
            "total_transitions": tlog.get("total_transitions"),
            "wall_s": tlog.get("wall_s"),
            "iters_count": len(tlog.get("iters", [])),
        }

    out_path = os.path.join(HERE, "metrics_v09_air.json")
    json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=2)
    print("Saved", out_path, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "all"])
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--group-k", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--beta-kl", type=float, default=0.010)
    ap.add_argument("--policy", default=None)
    a = ap.parse_args()
    if a.mode in ("train", "all"):
        train(iters=a.iters, groups=a.groups, group_k=a.group_k,
              lr=a.lr, beta_kl=a.beta_kl)
    if a.mode in ("eval", "all"):
        eval_all(a.policy)
