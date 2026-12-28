"""笨笨 v1.0 hold（第三只手）深度残差 Actor-Critic PPO 训练（train_v10_hold.py）。

- 底盘：closed_loop_v10_hold.HoldV10（DR 夹爪偏置补偿闭环 + 宽幅多步残差）。
- 策略：closed_loop_v10_hold.HoldActorCriticPPO —— 64x64 tanh actor + 独立 64x64 tanh critic，
  运行时观测归一化，输出层零初始化 => 初始策略 = 零残差 v1.0 闭环。
  决策点：align(0) / clamp(1) / teach(2) / lock(3)，teach/lock 每 20 控制步重决策一次。
- 训练分布：6 种板尺寸均衡，全部 DR，训练 seed0 = 42000 + it*10（与 benchmark 12000 /
  held-out 22000 / 验证 52000 不重叠），每轮 --episodes（默认 48）集，随机探索。
- 奖励：稠密阶段奖励（决策间隔内板相对期望位姿误差、板掉落）+ 终局
  （grasp 失败 -1.5；否则 1 - 40*hold_slip - 0.05*max(0, rot-3) - 2*recovery_err，
  full 成功 +1，hold 失败 -1）- 小幅动作幅度惩罚。GAE(gamma=0.99, lambda=0.95)。
- PPO：clip 0.2，熵奖励，minibatch，KL 早停保护，余弦退火学习率。
- 每 2 轮在固定 DR 验证集（seed0=52000，6 尺寸 x 8 = 48 集，确定性动作）上验证；
  验证 full 成功率提升（并列时比平均奖励）即保存 policy_v10_hold.npz；
  起点为零残差策略的验证成绩，因此保存的最佳权重不会劣于零残差底盘。
  每轮保存 policy_v10_hold_last.npz 并写 train_log_v10_hold.json。
- 训练结束后自动用最佳权重跑 4 条件完整评测（benchmark std/DR seed 12000，
  held-out std/DR seed 22000，n=8/尺寸 => 48 集），写 metrics_v10_hold.json，打印 ALL_DONE。
- --smoke：文件名加 _smoke 后缀，跳过最终评测，结束打印 SMOKE_DONE。
- MAX_WORKERS = 2。
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v073.xml"
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

import closed_loop_v10_hold as H10
import eval_v10_hold as EV

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WORKERS = 2
VAL_SEED = 52000
VAL_N = 48
TRAIN_SEED0 = 42000


def _make_policy(params):
    pol = H10.HoldActorCriticPPO(seed=0)
    if params is not None:
        pol.load(params)
    return pol


def run_one(si, seed0, ep, dr, pol, state, stochastic, rng_seed):
    orig_init = H10.HoldV10.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.policy = pol
        self.zero_residual = False
        self.deterministic = not stochastic
        self.policy_rng = np.random.default_rng(rng_seed)
        self.collect_dense = True

    H10.HoldV10.__init__ = init
    EV.COLLECT_DENSE = True
    try:
        rec = EV.run_episode("v10_rl", EV.SIZES[si], seed0, si, ep, dr, policy_path=None, state=state)
    finally:
        H10.HoldV10.__init__ = orig_init
    return rec


def rollout(arg):
    """One training episode (ep index within its size stream, replaying the stream rng)."""
    params, seed0, si, ep, stochastic, rng_seed = arg
    pol = _make_policy(params)
    state = {"rng": np.random.default_rng(seed0 + si * 100)}
    rec = None
    for e in range(ep + 1):
        rec = run_one(si, seed0, e, True, pol, state, stochastic, rng_seed + e)
    return pack(rec, pol)


def val_chunk(arg):
    """All episodes of one size on the fixed DR validation split (sequential stream, as eval)."""
    params, si, n = arg
    pol = _make_policy(params)
    state = {"rng": np.random.default_rng(VAL_SEED + si * 100)}
    out = []
    for ep in range(n):
        rec = run_one(si, VAL_SEED, ep, True, pol, state, False, 7)
        out.append(pack(rec, pol, keep_traj=False))
    return out


def pack(rec, pol, keep_traj=True):
    log = rec.pop("_rl_log", None) or []
    dense = rec.pop("_dense", None) or []
    rec.pop("rl_actions", None)
    rec.pop("rl_phases", None)
    row = {"rec": {k: v for k, v in rec.items() if not k.startswith("_")},
           "reward": episode_reward(rec, log, dense)}
    if keep_traj:
        traj = []
        if log:
            obs = np.array([s["obs"] for s in log], float)
            u = np.array([s["u"] for s in log], float)
            lp = pol.logp(obs, u)
            val = pol.value(obs)
            rews = step_rewards(rec, log, dense)
            for t, s in enumerate(log):
                traj.append({"obs": s["obs"], "u": s["u"], "logp": float(lp[t]),
                             "value": float(val[t]), "reward": float(rews[t])})
        row["traj"] = traj
    return row


def terminal_reward(rec):
    if not rec.get("grasp_ok"):
        return -1.5
    slip = min(float(rec.get("hold_slip_mm", 1000.0) or 0.0), 50.0) / 1000.0
    rot = min(float(rec.get("rot_slip_deg", 180.0) or 0.0), 90.0)
    r = 1.0 - 40.0 * slip - 0.05 * max(0.0, rot - 3.0) - 2.0 * float(rec.get("recovery_err_rad", 0.0) or 0.0)
    if rec.get("full_ok"):
        r += 1.0
    elif not rec.get("hold_ok"):
        r -= 1.0
    return r


def step_rewards(rec, log, dense):
    T = len(log)
    rews = []
    for t in range(T):
        a0 = int(log[t].get("dense_idx", 0))
        a1 = int(log[t + 1].get("dense_idx", len(dense))) if t + 1 < T else len(dense)
        seg = dense[a0:a1]
        r = 0.0
        if seg:
            err = float(np.mean([np.linalg.norm(s["err"]) for s in seg]))
            drop = float(np.mean([max(0.0, 0.08 - s["z"]) for s in seg]))
            r += -6.0 * min(err, 0.05) - 10.0 * min(drop, 0.1)
        u = np.asarray(log[t]["u"], float)
        r += -0.01 * float(np.mean(u ** 2))
        rews.append(r)
    if T:
        rews[-1] += terminal_reward(rec)
    return rews


def episode_reward(rec, log, dense):
    if log:
        return float(np.sum(step_rewards(rec, log, dense)))
    return float(terminal_reward(rec))


def compute_gae(rows, gamma=0.99, lam=0.95):
    O, U, LP, ADV, RET = [], [], [], [], []
    for row in rows:
        tr = row["traj"]
        T = len(tr)
        if T == 0:
            continue
        adv = np.zeros(T)
        g = 0.0
        for t in range(T - 1, -1, -1):
            nv = tr[t + 1]["value"] if t + 1 < T else 0.0
            delta = tr[t]["reward"] + gamma * nv - tr[t]["value"]
            g = delta + gamma * lam * g
            adv[t] = g
        for t in range(T):
            O.append(tr[t]["obs"])
            U.append(tr[t]["u"])
            LP.append(tr[t]["logp"])
            ADV.append(adv[t])
            RET.append(adv[t] + tr[t]["value"])
    return (np.array(O, float), np.array(U, float), np.array(LP, float),
            np.array(ADV, float), np.array(RET, float))


def validate(pool, params):
    n_per = VAL_N // 6
    chunks = pool.map(val_chunk, [(params, si, n_per) for si in range(6)])
    rows = [r for c in chunks for r in c]
    full = float(np.mean([r["rec"].get("full_ok", False) for r in rows]))
    grasp = float(np.mean([r["rec"].get("grasp_ok", False) for r in rows]))
    rew = float(np.mean([r["reward"] for r in rows]))
    errs = sum(1 for r in rows if r["rec"].get("error"))
    by_size = {}
    for si, c in enumerate(chunks):
        by_size[str(EV.SIZES[si])] = round(float(np.mean([r["rec"].get("full_ok", False) for r in c])), 4)
    return {"val_full": full, "val_grasp": grasp, "val_reward": rew, "val_errors": errs,
            "val_by_size": by_size, "val_n": len(rows)}


def better(v, best):
    if v["val_full"] > best["val_full"] + 1e-9:
        return True
    return abs(v["val_full"] - best["val_full"]) <= 1e-9 and v["val_reward"] > best["val_reward"] + 1e-6


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def train(iters=40, episodes=48, smoke=False, final_eval=True):
    t_start = time.time()
    suffix = "_smoke" if smoke else ""
    policy_path = os.path.join(HERE, f"policy_v10_hold{suffix}.npz")
    last_path = os.path.join(HERE, f"policy_v10_hold{suffix}_last.npz")
    log_path = os.path.join(HERE, f"train_log_v10_hold{suffix}.json")
    ckpt_dir = os.path.join(HERE, f"ckpt_v10_hold{suffix}")
    os.makedirs(ckpt_dir, exist_ok=True)

    pol = H10.HoldActorCriticPPO(seed=0, sigma0=0.30)
    rng = np.random.default_rng(20261227)
    rng_upd = np.random.default_rng(1234)
    log = {"version": "v1.0_hold", "smoke": bool(smoke), "planned_iters": iters,
           "episodes_per_iter": episodes, "max_workers": MAX_WORKERS,
           "train_dr": True, "train_seed0_base": TRAIN_SEED0,
           "val_seed": VAL_SEED, "val_n": VAL_N, "val_dr": True,
           "obs_dim": H10.HOLD_OBS_DIM, "act_dim": H10.HOLD_ACT_DIM,
           "bounds": [float(b) for b in H10.HOLD_BOUNDS],
           "iters": [], "val_checks": []}

    with Pool(MAX_WORKERS) as pool:
        tv = time.time()
        v0 = validate(pool, pol.params())
        best = dict(v0)
        best_params = pol.params()
        best_iter = 0
        pol.save(policy_path)
        pol.save(last_path)
        log["val_checks"].append({"iter": 0, "is_best": True, "zero_residual": True, **v0})
        log["zero_val_full"] = v0["val_full"]
        dump(log_path, log)
        print(f"[val iter 0 zero residual] full={v0['val_full']*100:.1f}% grasp={v0['val_grasp']*100:.1f}% "
              f"rew={v0['val_reward']:.3f} errors={v0['val_errors']} by_size={v0['val_by_size']} "
              f"t={time.time()-tv:.0f}s", flush=True)

        for it in range(1, iters + 1):
            t_it = time.time()
            seed0 = TRAIN_SEED0 + it * 10
            jobs = []
            per = episodes // 6
            extra = episodes - per * 6
            plan = []
            for si in range(6):
                for _ in range(per + (1 if si < extra else 0)):
                    plan.append(si)
            rng.shuffle(plan)
            for k, si in enumerate(plan):
                # ep=0: fresh stream per job, no replay of earlier episodes (4x faster rollouts);
                # seed0 differs per iteration so episodes differ across iterations.
                jobs.append((pol.params(), seed0, si, 0, True, 100000 * it + 97 * k))
            rows = pool.map(rollout, jobs)
            t_roll = time.time() - t_it
            obs, u, lp, adv, ret = compute_gae(rows)
            if len(obs) < 4:
                print(f"[it {it}] too few transitions ({len(obs)})", flush=True)
                continue
            frac = (it - 1) / max(1, iters - 1)
            decay = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
            # smoke (lr 3e-4) hit KL 0.10 on iter 1 and the KL guard cut the update after 2 epochs;
            # 1e-4 keeps the first updates near the 0.02 target.
            lr = 1e-4 * decay
            vlr = 1e-3 * decay
            info = pol.update(obs, u, adv, ret, lp, epochs=8, lr=lr, clip=0.2, vlr=vlr,
                              ent_coef=0.002, target_kl=0.02, minibatch=256, rng=rng_upd)
            # update running obs stats after the PPO update so rollout logp and update share normalization
            pol.update_obs_stats(obs)
            mu_abs = float(np.mean(np.abs(pol.mean_action(obs))))
            it_info = {
                "iter": it, "seed0": seed0, "n_episodes": len(rows), "n_steps": int(len(obs)),
                "train_full": float(np.mean([r["rec"].get("full_ok", False) for r in rows])),
                "train_grasp": float(np.mean([r["rec"].get("grasp_ok", False) for r in rows])),
                "train_reward": float(np.mean([r["reward"] for r in rows])),
                "train_errors": sum(1 for r in rows if r["rec"].get("error")),
                "mean_abs_u": float(np.mean(np.abs(u))),
                "mu_abs_mean": mu_abs,
                "std_mean": float(np.mean(np.exp(pol.logstd))),
                "lr": lr, "vlr": vlr,
                "kl": float(info["kl"]), "entropy": float(info["entropy"]),
                "epochs_done": int(info["epochs_done"]), "early_stop": bool(info["early_stop"]),
                "clip_frac": float(info["clip_frac"]),
                "rollout_s": round(t_roll, 1),
            }
            pol.save(last_path)
            pol.save(os.path.join(ckpt_dir, f"ckpt_it{it:02d}.npz"))
            msg = ""
            if it % 2 == 0 or it == iters:
                tv = time.time()
                v = validate(pool, pol.params())
                is_best = better(v, best)
                if is_best:
                    best = dict(v)
                    best_params = pol.params()
                    best_iter = it
                    pol.save(policy_path)
                it_info.update({"val_full": v["val_full"], "val_reward": v["val_reward"],
                                "val_is_best": bool(is_best), "val_s": round(time.time() - tv, 1)})
                log["val_checks"].append({"iter": it, "is_best": bool(is_best), **v})
                msg = (f" || val full={v['val_full']*100:5.1f}% rew={v['val_reward']:.3f} "
                       f"by_size={v['val_by_size']}{'  -> NEW BEST' if is_best else ''} "
                       f"(val {time.time()-tv:.0f}s)")
            it_info["wall_s"] = round(time.time() - t_it, 1)
            log["iters"].append(it_info)
            log["best_iter"] = best_iter
            log["best_val_full"] = best["val_full"]
            log["best_val_reward"] = best["val_reward"]
            log["elapsed_s"] = round(time.time() - t_start, 1)
            log["status"] = "running"
            dump(log_path, log)
            print(f"[it {it:02d}/{iters}] train full={it_info['train_full']*100:5.1f}% "
                  f"grasp={it_info['train_grasp']*100:5.1f}% rew={it_info['train_reward']:.3f} "
                  f"kl={it_info['kl']:.4f} ep_done={it_info['epochs_done']} "
                  f"early_stop={int(it_info['early_stop'])} std={it_info['std_mean']:.3f} "
                  f"|mu|={mu_abs:.3f} mean|u|={it_info['mean_abs_u']:.3f} steps={it_info['n_steps']} "
                  f"err={it_info['train_errors']} t={it_info['wall_s']:.0f}s{msg}", flush=True)

    bp = H10.HoldActorCriticPPO(seed=0)
    bp.load(best_params)
    bp.save(policy_path)
    log["status"] = "trained"
    log["best_iter"] = best_iter
    log["best_val_full"] = best["val_full"]
    log["best_val_reward"] = best["val_reward"]
    log["wall_s"] = round(time.time() - t_start, 1)
    dump(log_path, log)
    print(f"DONE training: {len(log['iters'])} iters in {log['wall_s']}s, zero val full="
          f"{v0['val_full']*100:.1f}%, best val full={best['val_full']*100:.1f}% (iter {best_iter})",
          flush=True)

    if final_eval and not smoke:
        import subprocess
        import sys
        metrics = os.path.join(HERE, "metrics_v10_hold.json")
        cmd = [sys.executable, "-u", os.path.join(HERE, "eval_v10_hold.py"), "--n", "8",
               "--policy", policy_path, "--out", metrics, "--workers", "2"]
        print("final eval:", " ".join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=HERE)
        log["final_eval_rc"] = rc
        log["status"] = "done" if rc == 0 else "final_eval_failed"
        dump(log_path, log)
        if rc != 0:
            print("FINAL_EVAL_FAILED rc", rc, flush=True)
    print("SMOKE_DONE" if smoke else "ALL_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=48)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    a = ap.parse_args()
    train(iters=a.iters, episodes=a.episodes, smoke=a.smoke, final_eval=not a.no_final_eval)
