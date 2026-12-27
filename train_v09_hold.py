"""笨笨 v0.9 hold（第三只手）残差 Actor-Critic PPO 训练。

- 基线：closed_loop_v09_hold.HoldV09 闭环控制器（视觉门控对准 + 接触推断夹紧 + 柔顺示教 + PI-D 锁定 + 防滑）。
- 策略：HoldActorCriticPPO（闭环文件内，NumPy），在 align / clamp / lock 三个决策点输出有界残差
  [align_gain_delta, preload_delta, lock_gain_delta, integral_gain, slip_deepen]。
  输出层零初始化 => 初始策略 = 零残差闭环基线。
- 训练分布：6 尺寸，seed0=42000（与 benchmark 12000 / held-out 22000 完全不重叠），50% DR。
- 奖励（训练时可用仿真真值，仅用于奖励，不进入观测）：
  grasp 失败 -1；否则 1 - 40*hold_slip_m - 0.5*max(0, rot_slip_deg-3)/10 - 2*recovery_err，hold 失败再 -1。
- 每个 episode 是 3 步决策序列，逐步奖励：align/clamp 步给 grasp 结果，lock 步给 hold 结果；GAE。
- 独立验证集 seed0=52000 选优；若 RL 不优于零残差则保存零残差权重（保证不退化）。
- max_workers=2。
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v073.xml"
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import closed_loop_v09_hold as H
import eval_v09_hold as EV9

HERE = os.path.dirname(os.path.abspath(__file__))


def rollout(arg):
    params, seed0, si, ep, dr, stochastic, seed_offset = arg
    pol = H.HoldActorCriticPPO()
    if params is not None:
        pol.load(params)
    holder = {}
    orig_rl = H.HoldV09._rl

    def rl(self, phase, obs):
        if self.zero_residual or self.policy is None:
            a = np.zeros(H.HOLD_ACT_DIM)
            u = np.zeros(H.HOLD_ACT_DIM)
        else:
            a, u = self.policy.act(obs, self.policy_rng, not stochastic)
        lp = float(pol.logp(np.asarray(obs, float)[None], np.asarray(u, float)[None])[0])
        v = float(pol.value(np.asarray(obs, float))[0])
        self.rl_log.append({"phase": phase, "obs": np.asarray(obs, float).tolist(),
                            "u": np.asarray(u, float).tolist(), "logp": lp, "value": v})
        return a
    H.HoldV09._rl = rl
    try:
        state = {"rng": np.random.default_rng(seed0 + si * 100)}
        rec = None
        for e in range(ep + 1):
            rec, log = _run_one(si, seed0, e, dr, pol, state, stochastic, seed_offset)
    finally:
        H.HoldV09._rl = orig_rl
    return rec, log


def _run_one(si, seed0, ep, dr, pol, state, stochastic, seed_offset):
    holder = {}
    orig = H.HoldV09.grasp_board_air

    def g(self, *a, **k):
        self.policy = pol
        self.zero_residual = False
        self.policy_rng = np.random.default_rng(seed_offset + si * 1000 + ep)
        r = orig(self, *a, **k)
        holder["cb"] = self
        return r
    H.HoldV09.grasp_board_air = g
    try:
        rec = EV9.run_episode("v09_rl", EV9.SIZES[si], seed0, si, ep, dr, policy_path=None)
    finally:
        H.HoldV09.grasp_board_air = orig
    cb = holder.get("cb")
    log = list(cb.rl_log) if cb is not None else []
    return rec, log


def reward_of(rec):
    if not rec.get("grasp_ok"):
        return -1.0, -1.0
    slip = min(float(rec.get("hold_slip_mm", 1000.0)), 50.0) / 1000.0
    rot = min(float(rec.get("rot_slip_deg", 180.0)), 90.0)
    r_hold = 1.0 - 40.0 * slip - 0.05 * max(0.0, rot - 3.0) - 2.0 * float(rec.get("recovery_err_rad", 0.0))
    if not rec.get("hold_ok"):
        r_hold -= 1.0
    return 0.3, r_hold


def gae(log, rec, gamma=0.99, lam=0.95):
    if not log:
        return []
    r_g, r_h = reward_of(rec)
    T = len(log)
    rews = []
    for i, s in enumerate(log):
        if i == T - 1:
            rews.append(r_h if rec.get("grasp_ok") else r_g)
        else:
            rews.append(0.0)
    # put grasp reward on the clamp decision (phase 1) if present, else first step
    if T > 1:
        idx = [i for i, s in enumerate(log) if s["phase"] == 1]
        rews[idx[-1] if idx else 0] += r_g
    else:
        rews[0] += r_g
    adv = np.zeros(T)
    g = 0.0
    for t in range(T - 1, -1, -1):
        nv = log[t + 1]["value"] if t + 1 < T else 0.0
        delta = rews[t] + gamma * nv - log[t]["value"]
        g = delta + gamma * lam * g
        adv[t] = g
    out = []
    for t in range(T):
        out.append((log[t]["obs"], log[t]["u"], adv[t], adv[t] + log[t]["value"], log[t]["logp"]))
    return out


def validate(pool, params, seed0=52000, n=4):
    jobs = []
    for dr in (False, True):
        for si in range(6):
            for ep in range(n):
                jobs.append((params, seed0, si, ep, dr, False, 7))
    rows = pool.map(rollout, jobs)
    full = [r[0].get("full_ok", False) for r in rows]
    rew = [sum(reward_of(r[0])) for r in rows]
    return float(np.mean(full)), float(np.mean(rew))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(HERE, "policy_v09_hold.npz"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pol = H.HoldActorCriticPPO(seed=0, sigma0=0.25)
    log = []
    t0 = time.time()
    with Pool(2) as pool:
        zf, zr = validate(pool, pol.params())
        print(f"iter 0 (zero residual) val_full {zf:.3f} val_reward {zr:.3f}", flush=True)
        best = (zf, zr, pol.params(), 0)
        log.append({"iter": 0, "val_full": zf, "val_reward": zr})
        for it in range(1, a.iters + 1):
            jobs = []
            for k in range(a.episodes):
                si = int(rng.integers(6))
                ep = int(rng.integers(0, 8))
                dr = bool(rng.random() < 0.5)
                jobs.append((pol.params(), 42000 + it * 100, si, ep, dr, True, 1000 * it))
            rows = pool.map(rollout, jobs)
            samples = []
            for rec, lg in rows:
                samples += gae(lg, rec)
            if len(samples) < 4:
                continue
            obs = np.array([s[0] for s in samples])
            if it == 1:
                pol.update_obs_stats(obs)
            u = np.array([s[1] for s in samples])
            adv = np.array([s[2] for s in samples])
            ret = np.array([s[3] for s in samples])
            lp = np.array([s[4] for s in samples])
            pol.update(obs, u, adv, ret, lp, epochs=5, lr=2e-3, beta_kl=0.02, anchor=0.0)
            pol.logstd = np.maximum(pol.logstd - 0.03, np.log(0.08))
            vf, vr = validate(pool, pol.params())
            train_full = float(np.mean([r[0].get("full_ok", False) for r in rows]))
            mean_abs_u = float(np.mean(np.abs(u)))
            print(f"iter {it} train_full {train_full:.3f} val_full {vf:.3f} val_reward {vr:.3f} "
                  f"mean|u| {mean_abs_u:.3f} elapsed {time.time()-t0:.0f}s", flush=True)
            log.append({"iter": it, "train_full": train_full, "val_full": vf, "val_reward": vr,
                        "mean_abs_u": mean_abs_u})
            if (vf, vr) > (best[0], best[1]):
                best = (vf, vr, pol.params(), it)
            # checkpoint best-so-far every update (zero residual kept unless beaten)
            cp = H.HoldActorCriticPPO()
            cp.load(best[2])
            cp.save(a.out + ".tmp.npz")
            os.replace(a.out + ".tmp.npz", a.out)
            pol.save(os.path.join(HERE, "policy_v09_hold_last.npz"))
            with open(os.path.join(HERE, "train_log_v09_hold.json"), "w") as f:
                json.dump({"log": log, "best_iter": best[3], "best_val_full": best[0],
                           "best_val_reward": best[1], "status": "running"}, f, indent=1)
        bp = H.HoldActorCriticPPO()
        bp.load(best[2])
        bp.save(a.out)
        print("best iter", best[3], "val_full", best[0], "val_reward", best[1], "saved", a.out)
    with open(os.path.join(HERE, "train_log_v09_hold.json"), "w") as f:
        json.dump({"log": log, "best_iter": best[3], "best_val_full": best[0],
                   "best_val_reward": best[1]}, f, indent=1)


if __name__ == "__main__":
    main()
