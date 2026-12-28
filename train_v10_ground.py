"""笨笨 v1.0 地面抓取深度残差 Actor-Critic PPO 训练（grasp_ground 专属）。

相对 v0.95 的升级：
- 残差权限 3x（XYZ ±4.5cm，pitch/jaw ±0.36rad），输出层零初始化 -> iter 0 等于闭环底座。
- 36 维富观测（seat-目标相对误差、误差速度、腕部俯仰、夹爪宽度/速度、桌面间隙、
  触桌/障碍/夹持接触、滑脱/弱夹指示、相位 one-hot 等），运行时观测归一化。
- 64x64 tanh Actor + 64x64 tanh Critic，GAE(0.98, 0.95)，PPO clip，KL 早停保护，
  余弦学习率，熵奖励。
- 稠密阶段奖励（对准、无碰撞下探、居中闭合、稳固抬起、终局成功 + 触桌/碰撞惩罚）。
- 训练分布以 realistic + DR 为主（默认 75%），seed >= 50000，与全部评估种子隔离。
- 每 2 轮在固定混合验证集（std+realistic）上确定性验证，提升则保存 policy_v10_ground.npz；
  每轮保存 policy_v10_ground_last.npz 并追加 train_log_v10_ground.json。
- 训练结束后自动在最优权重上跑 4 组全量评估并写 metrics_v10_ground.json，打印 ALL_DONE。

用法：
  .venv/bin/python -u train_v10_ground.py --iters 40
  .venv/bin/python -u train_v10_ground.py --iters 2 --smoke
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import argparse
import json
import time
from multiprocessing import Pool
import numpy as np
import mujoco

import expert_grasp as E
from train_v073 import set_cube_half
from train_v08 import ground_specs, reward_ground
import closed_loop_v10_ground as CL
from closed_loop_v10_ground import (
    ClosedLoopActorCriticPPO,
    GROUND_CL_OBS_DIM,
    GROUND_CL_ACT_DIM,
    GROUND_CL_BOUNDS,
)
import eval_v10_ground as EV

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WORKERS = 2
POLICY_BEST = os.path.join(HERE, "policy_v10_ground.npz")
POLICY_LAST = os.path.join(HERE, "policy_v10_ground_last.npz")
TRAIN_LOG = os.path.join(HERE, "train_log_v10_ground.json")
METRICS = os.path.join(HERE, "metrics_v10_ground.json")


def _policy_from(params):
    if params is None:
        return None
    p = ClosedLoopActorCriticPPO(obs_dim=GROUND_CL_OBS_DIM, act_dim=GROUND_CL_ACT_DIM,
                                 bounds=GROUND_CL_BOUNDS)
    return p.load(params)


def train_specs(n, seed, realistic_frac=0.75):
    """以 realistic+DR 为主的训练规格（仍由 ground_specs 生成，保证分布一致）。"""
    pool = ground_specs(max(4 * n, 64), seed)
    real = [s for s in pool if s["realistic"]]
    std = [s for s in pool if not s["realistic"]]
    n_real = int(round(n * realistic_frac))
    n_std = n - n_real
    while len(real) < n_real or len(std) < n_std:
        pool = pool + pool
        real = [s for s in pool if s["realistic"]]
        std = [s for s in pool if not s["realistic"]]
    specs = real[:n_real] + std[:n_std]
    rng = np.random.default_rng(seed + 7)
    order = rng.permutation(len(specs))
    return [specs[i] for i in order]


def run_ep(arg):
    ep, spec, params, seed, deterministic = arg
    cb = CL.ClosedLoopGroundV09(spec["target"], spec["obstacles"], dr=spec["dr"],
                                rng=np.random.default_rng(seed + ep))
    cb.cl_policy = _policy_from(params)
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
        rew = reward_ground(r, cols)
        success = bool(r["holding_true"] and r["end_err_true_m"] < 0.06)
        traj = []
        n = len(cb._rl_traj)
        for idx, item in enumerate(cb._rl_traj):
            sr = float(item["step_rew"])
            if idx == n - 1:
                # terminal: benchmark reward + explicit success bonus / failure penalty
                sr += rew + (1.0 if success else -0.5)
            traj.append({
                "obs": item["obs"].tolist(),
                "u": None if item["u"] is None else item["u"].tolist(),
                "logp": item["logp"],
                "val": float(item["val"]),
                "delta": item["delta"].tolist(),
                "phase": int(item["phase"]),
                "rew": sr,
            })
        return {
            "ep": ep,
            "realistic": bool(spec["realistic"]),
            "holding": bool(r["holding_true"]),
            "success": success,
            "err_cm": float(r["end_err_true_m"]) * 100.0,
            "collision_steps": cols,
            "reward": rew,
            "traj": traj,
        }
    finally:
        cb.close()
        set_cube_half(0.018)


def compute_gae(rows, gamma=0.98, lam=0.95):
    obs_l, u_l, logp_l, adv_l, ret_l, delta_l = [], [], [], [], [], []
    for r in rows:
        tr = r["traj"]
        if not tr:
            continue
        T = len(tr)
        rews = np.array([t["rew"] for t in tr], dtype=float)
        vals = np.array([t["val"] for t in tr], dtype=float)
        adv = np.zeros(T, dtype=float)
        gae = 0.0
        for t in reversed(range(T)):
            next_v = vals[t + 1] if t + 1 < T else 0.0
            delta = rews[t] + gamma * next_v - vals[t]
            gae = delta + gamma * lam * gae
            adv[t] = gae
        ret = adv + vals
        for t in range(T):
            if tr[t]["u"] is None:
                continue
            obs_l.append(tr[t]["obs"])
            u_l.append(tr[t]["u"])
            logp_l.append(tr[t]["logp"])
            adv_l.append(adv[t])
            ret_l.append(ret[t])
            delta_l.append(tr[t]["delta"])
    return (np.array(obs_l, dtype=float).reshape(-1, GROUND_CL_OBS_DIM),
            np.array(u_l, dtype=float).reshape(-1, GROUND_CL_ACT_DIM),
            np.array(logp_l, dtype=float), np.array(adv_l, dtype=float),
            np.array(ret_l, dtype=float),
            np.array(delta_l, dtype=float).reshape(-1, GROUND_CL_ACT_DIM))


def _summ(rows):
    return {
        "reward": float(np.mean([r["reward"] for r in rows])),
        "holding": float(np.mean([r["holding"] for r in rows])),
        "success": float(np.mean([r["success"] for r in rows])),
        "success_std": float(np.mean([r["success"] for r in rows if not r["realistic"]])) if any(not r["realistic"] for r in rows) else None,
        "success_realistic": float(np.mean([r["success"] for r in rows if r["realistic"]])) if any(r["realistic"] for r in rows) else None,
        "err_cm": float(np.mean([r["err_cm"] for r in rows])),
        "collision_steps": float(np.mean([r["collision_steps"] for r in rows])),
    }


def _dump_log(log):
    tmp = TRAIN_LOG + ".tmp"
    with open(tmp, "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    os.replace(tmp, TRAIN_LOG)


def final_eval(best_params, train_info, smoke=False):
    t0 = time.time()
    if smoke:
        # Exercise all four evaluation conditions with two episodes per variant.
        res = {}
        with Pool(MAX_WORKERS) as pool:
            for name, (specs, seed) in EV.suites(dev=False).items():
                for v, p in (("zero", None), ("rl", best_params)):
                    rows = pool.map(EV.run_ep, [(ep, s, p, seed, True) for ep, s in enumerate(specs[:2])])
                    res[f"{v}_{name}"] = {"agg": EV.agg(rows), "rows": rows}
    else:
        res = EV.evaluate(best_params, dev=False, include_zero=True)
    summary = {k: v["agg"] for k, v in res.items()}
    for k, a in summary.items():
        print(f"[final] {k:26s} succ={a['success_rate']:.3f} hold={a['holding_rate']:.3f} "
              f"err={a['err_cm_mean']:.2f}cm col={a['collision_steps_mean']:.1f}", flush=True)
    ref = {}
    for name in ("metrics_v09_ground.json", "metrics_v095_ground.json"):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            try:
                ref[name] = json.load(open(p))
            except Exception:
                pass
    out = {
        "skill": "grasp_ground_v10",
        "version": "v1.0_deep_residual_rl",
        "date": time.strftime("%Y-%m-%d"),
        "base_controller": "closed_loop_v10_ground.py = v0.95 closed loop + pre-close pitch settle, 3rd grasp attempt, weak-grip retry, slow carry pitch transition",
        "rl": {
            "residual_bounds": [float(v) for v in GROUND_CL_BOUNDS],
            "residual_bounds_v095": [float(v) for v in CL.GROUND_CL_BOUNDS_V095],
            "obs_dim": GROUND_CL_OBS_DIM,
            "networks": "64x64 tanh actor + 64x64 tanh critic, zero-init actor output, running obs normalization",
        },
        "train": train_info,
        "eval": summary,
        "eval_rows": {k: v["rows"] for k, v in res.items()},
        "eval_wall_s": round(time.time() - t0, 1),
        "reference_previous": {
            "v09": ref.get("metrics_v09_ground.json", {}).get("v09_eval"),
            "v095_zero_final": ref.get("metrics_v095_ground.json", {}).get("v095_zero_final"),
            "v095_rl_partial": ref.get("metrics_v095_ground.json", {}).get("v095_rl_partial"),
        },
        "files": ["closed_loop_v10_ground.py", "train_v10_ground.py", "eval_v10_ground.py",
                  *[os.path.basename(p) for p in (POLICY_BEST, POLICY_LAST, TRAIN_LOG, METRICS)]],
    }
    with open(METRICS, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"Saved {METRICS}", flush=True)


def train(iters=40, batch=56, val_n=32, seed0=50000, realistic_frac=0.75,
          smoke=False, do_final_eval=True, sigma0=0.30):
    global POLICY_BEST, POLICY_LAST, TRAIN_LOG, METRICS
    suffix = "_smoke" if smoke else ""
    POLICY_BEST = os.path.join(HERE, f"policy_v10_ground{suffix}.npz")
    POLICY_LAST = os.path.join(HERE, f"policy_v10_ground{suffix}_last.npz")
    TRAIN_LOG = os.path.join(HERE, f"train_log_v10_ground{suffix}.json")
    METRICS = os.path.join(HERE, f"metrics_v10_ground{suffix}.json")
    if smoke:
        batch = min(batch, 8)
        val_n = min(val_n, 4)
    t_start = time.time()
    policy = ClosedLoopActorCriticPPO(obs_dim=GROUND_CL_OBS_DIM, act_dim=GROUND_CL_ACT_DIM,
                                      bounds=GROUND_CL_BOUNDS, hidden=64, sigma0=sigma0, seed=2026)
    adam_state = None
    upd_rng = np.random.default_rng(202610)

    val_specs = ground_specs(val_n, 69000)
    log = {"skill": "ground_v10", "iters_planned": iters, "batch": batch, "val_n": val_n,
           "realistic_frac": realistic_frac, "smoke": smoke,
           "bounds": [float(v) for v in GROUND_CL_BOUNDS], "iters": [], "val": []}

    with Pool(MAX_WORKERS) as pool:
        tv = time.time()
        v0_rows = pool.map(run_ep, [(ep, s, None, 69000, True) for ep, s in enumerate(val_specs)])
        v0 = _summ(v0_rows)
        best_score = v0["reward"] + 0.5 * v0["success"]
        best_params = policy.params()
        best_iter = -1
        policy.save(POLICY_BEST)  # zero-residual base is the initial "best"
        log["val"].append({"iter": -1, **v0, "score": best_score, "best": True})
        print(f"[val init] zero-res rew={v0['reward']:.3f} hold={v0['holding']:.3f} succ={v0['success']:.3f} "
              f"(std={v0['success_std']}, real={v0['success_realistic']}) [{time.time()-tv:.0f}s]", flush=True)
        _dump_log(log)

        for it in range(iters):
            ti = time.time()
            seed = seed0 + it * 1000
            specs = train_specs(batch, seed, realistic_frac)
            params = policy.params()
            rows = pool.map(run_ep, [(ep, s, params, seed, False) for ep, s in enumerate(specs)])
            t_roll = time.time() - ti

            obs, u, old_logp, adv, ret, deltas = compute_gae(rows)
            if len(obs) == 0:
                print(f"[it {it:02d}] no transitions!", flush=True)
                continue
            policy.update_obs_stats(obs, blend=1.0 if it == 0 else 0.10)

            cos = 0.5 * (1.0 + np.cos(np.pi * it / max(iters - 1, 1)))
            lr_a = 3.0e-4 + (2.5e-3 - 3.0e-4) * cos
            lr_c = 6.0e-4 + (5.0e-3 - 6.0e-4) * cos
            ent = 0.001 + 0.004 * cos
            # KL anchor to zero-residual prior decays over training so residuals can grow
            beta_kl = 0.020 * (0.25 + 0.75 * cos)
            info, adam_state = policy.update(
                obs, u, adv, ret, old_logp,
                lr_actor=lr_a, lr_critic=lr_c, epochs=8, minibatch=64,
                clip=0.2, beta_kl=beta_kl, ent_coef=ent,
                sigma_prior=0.40, adam_state=adam_state, rng=upd_rng, target_kl=0.03)

            tr = _summ(rows)
            rec = {
                "iter": it, "n_episodes": len(rows), "n_transitions": int(len(obs)),
                "train": tr,
                "delta_abs_mean": [float(v) for v in np.mean(np.abs(deltas), axis=0)],
                "delta_abs_max": [float(v) for v in np.max(np.abs(deltas), axis=0)],
                "lr_actor": float(lr_a), "beta_kl": float(beta_kl),
                **info,
            }

            policy.save(POLICY_LAST)

            # validation every 2 iterations and on the final iteration
            if (it + 1) % 2 == 0 or it == iters - 1:
                tv = time.time()
                v_params = policy.params()
                v_rows = pool.map(run_ep, [(ep, s, v_params, 69000, True) for ep, s in enumerate(val_specs)])
                v = _summ(v_rows)
                score = v["reward"] + 0.5 * v["success"]
                improved = score > best_score + 1e-9
                if improved:
                    best_score = score
                    best_params = v_params
                    best_iter = it
                    policy.save(POLICY_BEST)
                log["val"].append({"iter": it, **v, "score": score, "best": improved})
                rec["val"] = {**v, "score": score, "improved": improved}
                print(f"  [val it {it:02d}] rew={v['reward']:.3f} hold={v['holding']:.3f} succ={v['success']:.3f} "
                      f"(std={v['success_std']}, real={v['success_realistic']}) score={score:.3f} "
                      f"best={best_score:.3f}@it{best_iter}{' *saved*' if improved else ''} [{time.time()-tv:.0f}s]",
                      flush=True)

            rec["iter_wall_s"] = round(time.time() - ti, 1)
            rec["rollout_wall_s"] = round(t_roll, 1)
            rec["elapsed_s"] = round(time.time() - t_start, 1)
            log["iters"].append(rec)
            _dump_log(log)
            print(f"[it {it:02d}] n={len(obs):3d} rew={tr['reward']:.3f} hold={tr['holding']:.3f} "
                  f"succ={tr['success']:.3f} (real={tr['success_realistic']}) err={tr['err_cm']:.1f}cm "
                  f"col={tr['collision_steps']:.1f} vloss={info['v_loss']:.3f} kl={info['approx_kl']:.4f} "
                  f"ep_done={info['epochs_done']} std={info['std_mean']:.3f} "
                  f"|d|={np.round(rec['delta_abs_mean'], 4).tolist()} "
                  f"roll={t_roll:.0f}s iter={rec['iter_wall_s']:.0f}s", flush=True)

    best_pol = _policy_from(best_params)
    best_pol.save(POLICY_BEST)
    log["best_iter"] = best_iter
    log["best_val_score"] = best_score
    log["wall_s"] = round(time.time() - t_start, 1)
    _dump_log(log)
    print(f"Training done in {log['wall_s']}s. best_iter={best_iter} best_val_score={best_score:.3f}. "
          f"Saved {os.path.basename(POLICY_BEST)}", flush=True)

    if do_final_eval:
        final_eval(best_params, {"iters": iters, "batch": batch, "best_iter": best_iter,
                                 "best_val_score": best_score, "wall_s": log["wall_s"],
                                 "smoke": smoke}, smoke=smoke)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--batch", type=int, default=56)
    ap.add_argument("--val_n", type=int, default=32)
    ap.add_argument("--realistic_frac", type=float, default=0.75)
    ap.add_argument("--sigma0", type=float, default=0.30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no_final_eval", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        print(f"[smoke] {args.iters}-iteration smoke test; outputs use separate _smoke files", flush=True)
    train(iters=args.iters, batch=args.batch, val_n=args.val_n,
          realistic_frac=args.realistic_frac, smoke=args.smoke,
          do_final_eval=not args.no_final_eval, sigma0=args.sigma0)
