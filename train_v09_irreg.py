"""笨笨 v0.9 异形物体全闭环强化学习训练（train_v09_irreg.py）。

算法升级（对比 v0.8 1-step episodic KL-PPO 无 critic）：
- 阶段化全闭环 PPO（每集 3~6 个闭环决策步，覆盖悬停对准、中段微调、闭合接触适应、重抓恢复）
- 独立双层 Actor + Value Critic 网络（64-64 tanh MLP，NumPy CPU 高效实现）
- 完整 GAE (gamma=0.98, lam=0.95) + mini-batch PPO clipped surrogate + Value clipping + Entropy bonus + 轻度 KL 锚
- 困难族均衡课程采样（重点加权 L / dumbbell / T / random_union，同时保留 bar / cube 防遗忘）
- 独立验证集（seed=310000）择优保存最佳权重 policy_v09_irreg.npz，绝不触碰评测集 seed=41000 与留出集 seed=52000/63000
- 多进程严格限制 max_workers=2，与其他并行任务和平共享 CPU。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v08.xml")
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import mujoco

import expert_grasp as E
import shape_perception_v0710 as SP
import skills_v08 as SK8
import train_v08 as T8
import closed_loop_v09_irreg as CL9

HERE = os.path.dirname(os.path.abspath(__file__))


class PPOActorCriticV09:
    """2层 MLP Actor + 独立 2层 MLP Critic（纯 NumPy，支持 GAE + Mini-batch PPO）。"""

    def __init__(self, obs_dim=CL9.OBS_DIM, act_dim=CL9.ACT_DIM,
                 bounds=CL9.ACT_BOUNDS, hidden=64, sigma0=0.30, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.bounds = np.asarray(bounds, dtype=float)
        self.obs_mean = np.zeros(self.obs_dim, dtype=float)
        self.obs_std = np.ones(self.obs_dim, dtype=float)

        # Actor: obs -> hidden -> hidden -> act_dim (小输出层初始化，起点=闭环基线)
        self.a_W1 = rng.normal(0, np.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.a_b1 = np.zeros(hidden)
        self.a_W2 = rng.normal(0, np.sqrt(2.0 / (hidden + hidden)), (hidden, hidden))
        self.a_b2 = np.zeros(hidden)
        self.a_W3 = rng.normal(0, 0.01, (hidden, act_dim))
        self.a_b3 = np.zeros(act_dim)
        self.logstd = np.full(act_dim, np.log(sigma0), dtype=float)

        # Critic: obs -> hidden -> hidden -> 1
        self.c_W1 = rng.normal(0, np.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.c_b1 = np.zeros(hidden)
        self.c_W2 = rng.normal(0, np.sqrt(2.0 / (hidden + hidden)), (hidden, hidden))
        self.c_b2 = np.zeros(hidden)
        self.c_W3 = rng.normal(0, 0.05, (hidden, 1))
        self.c_b3 = np.zeros(1)

    ACTOR_KEYS = ["a_W1", "a_b1", "a_W2", "a_b2", "a_W3", "a_b3", "logstd"]
    CRITIC_KEYS = ["c_W1", "c_b1", "c_W2", "c_b2", "c_W3", "c_b3"]

    def params(self):
        d = {k: getattr(self, k).copy() for k in self.ACTOR_KEYS + self.CRITIC_KEYS}
        d["obs_mean"] = self.obs_mean.copy()
        d["obs_std"] = self.obs_std.copy()
        d["bounds"] = self.bounds.copy()
        return d

    def load(self, d):
        for k in self.ACTOR_KEYS + self.CRITIC_KEYS + ["obs_mean", "obs_std", "bounds"]:
            setattr(self, k, np.asarray(d[k], dtype=float).copy())
        self.obs_dim = self.a_W1.shape[0]
        self.act_dim = self.a_W3.shape[1]
        return self

    def save(self, path):
        np.savez(path, **self.params())

    def set_obs_stats(self, obs_batch):
        obs_batch = np.asarray(obs_batch, dtype=float)
        self.obs_mean = obs_batch.mean(0)
        self.obs_std = np.maximum(obs_batch.std(0), 1e-3)

    def _norm(self, obs):
        o = (np.asarray(obs, dtype=float) - self.obs_mean) / self.obs_std
        return np.clip(o, -5.0, 5.0)

    def _actor_fwd(self, o):
        h1 = np.tanh(o @ self.a_W1 + self.a_b1)
        h2 = np.tanh(h1 @ self.a_W2 + self.a_b2)
        mu = h2 @ self.a_W3 + self.a_b3
        return h1, h2, mu

    def _critic_fwd(self, o):
        h1 = np.tanh(o @ self.c_W1 + self.c_b1)
        h2 = np.tanh(h1 @ self.c_W2 + self.c_b2)
        v = (h2 @ self.c_W3 + self.c_b3).squeeze(-1)
        return h1, h2, v

    def act(self, obs, rng=None, deterministic=False):
        o = self._norm(obs)
        _, _, mu = self._actor_fwd(o)
        _, _, val = self._critic_fwd(o)
        std = np.exp(self.logstd)
        if deterministic:
            u = mu.copy()
        else:
            u = mu + std * rng.standard_normal(self.act_dim)
        logp = float(-0.5 * np.sum(((u - mu) / std) ** 2)
                     - np.sum(self.logstd)
                     - 0.5 * self.act_dim * np.log(2.0 * np.pi))
        delta = np.tanh(u) * self.bounds
        return delta, u, logp, float(val)

    def update(self, obs, u, adv, ret, old_logp, old_val,
               lr_actor=2.5e-3, lr_critic=4.0e-3, epochs=6, mb_size=64,
               clip=0.20, vclip=0.30, ent_coef=0.0, beta_kl=0.030,
               sigma_prior=0.35, target_kl=0.03, adam_state=None,
               grad_clip=1.0, rng=None):
        obs = np.asarray(obs, dtype=float)
        u = np.asarray(u, dtype=float)
        adv = np.asarray(adv, dtype=float)
        ret = np.asarray(ret, dtype=float)
        old_logp = np.asarray(old_logp, dtype=float)
        old_val = np.asarray(old_val, dtype=float)

        # 标准化 advantage
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        o_all = self._norm(obs)
        N = len(obs)
        if rng is None:
            rng = np.random.default_rng(0)

        if adam_state is None:
            adam_state = {
                k: [np.zeros_like(getattr(self, k)), np.zeros_like(getattr(self, k)), 0]
                for k in self.ACTOR_KEYS + self.CRITIC_KEYS
            }

        def adam_step(keys, grads, lr):
            gn = np.sqrt(sum(float(np.sum(grads[k] ** 2)) for k in keys))
            if gn > grad_clip:
                scale = grad_clip / gn
                for k in keys:
                    grads[k] = grads[k] * scale
            for k in keys:
                m, v, t = adam_state[k]
                t += 1
                m[:] = 0.9 * m + 0.1 * grads[k]
                v[:] = 0.999 * v + 0.001 * (grads[k] ** 2)
                mh = m / (1.0 - 0.9 ** t)
                vh = v / (1.0 - 0.999 ** t)
                p = getattr(self, k)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
                adam_state[k][2] = t

        clip_fracs, approx_kls, v_losses = [], [], []
        for ep in range(epochs):
            perm = rng.permutation(N)
            ep_kls = []
            for start in range(0, N, mb_size):
                idx = perm[start:start + mb_size]
                if len(idx) < 4:
                    continue
                ob = o_all[idx]
                ub = u[idx]
                ab = adv[idx]
                rb = ret[idx]
                olp = old_logp[idx]
                ov = old_val[idx]
                B = len(idx)

                # ---- Actor forward & PPO loss ----
                h1, h2, mu = self._actor_fwd(ob)
                std = np.exp(self.logstd)
                z = (ub - mu) / std
                logp = -0.5 * np.sum(z ** 2, 1) - np.sum(self.logstd)                     - 0.5 * self.act_dim * np.log(2.0 * np.pi)
                log_ratio = np.clip(logp - olp, -10.0, 10.0)
                ratio = np.exp(log_ratio)
                approx_kl = float(np.mean((ratio - 1.0) - log_ratio))
                ep_kls.append(approx_kl)

                clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
                use_ratio = (ratio * ab) <= (clipped * ab)
                clip_fracs.append(float(np.mean(~use_ratio)))

                dlogp = -np.where(use_ratio, ratio * ab, 0.0) / B
                dmu = dlogp[:, None] * (z / std)
                dlogstd = np.sum(dlogp[:, None] * (z ** 2 - 1.0), 0)

                # Entropy bonus: H = sum(logstd) + const => d(-ent_coef*H)/dlogstd = -ent_coef
                dlogstd = dlogstd - ent_coef
                # 轻度 KL 锚（防止残差无界漂移，同时允许学习有效形状修正）
                dmu = dmu + beta_kl * mu / (sigma_prior ** 2) / B
                dlogstd = dlogstd + beta_kl * (np.exp(2.0 * self.logstd) / (sigma_prior ** 2) - 1.0) * 0.08

                a_grads = {}
                a_grads["a_W3"] = h2.T @ dmu
                a_grads["a_b3"] = dmu.sum(0)
                dh2 = (dmu @ self.a_W3.T) * (1.0 - h2 ** 2)
                a_grads["a_W2"] = h1.T @ dh2
                a_grads["a_b2"] = dh2.sum(0)
                dh1 = (dh2 @ self.a_W2.T) * (1.0 - h1 ** 2)
                a_grads["a_W1"] = ob.T @ dh1
                a_grads["a_b1"] = dh1.sum(0)
                a_grads["logstd"] = dlogstd
                adam_step(self.ACTOR_KEYS, a_grads, lr_actor)
                self.logstd[:] = np.clip(self.logstd, np.log(0.08), np.log(0.45))

                # ---- Critic forward & clipped value loss ----
                ch1, ch2, v = self._critic_fwd(ob)
                v_clipped = ov + np.clip(v - ov, -vclip, vclip)
                err1 = v - rb
                err2 = v_clipped - rb
                use_unclipped = (err1 ** 2) >= (err2 ** 2)
                dv = np.where(use_unclipped, err1, np.where(np.abs(v - ov) <= vclip, err2, 0.0)) / B
                v_losses.append(float(0.5 * np.mean(np.maximum(err1 ** 2, err2 ** 2))))

                dv2 = dv[:, None]
                c_grads = {}
                c_grads["c_W3"] = ch2.T @ dv2
                c_grads["c_b3"] = dv2.sum(0)
                dch2 = (dv2 @ self.c_W3.T) * (1.0 - ch2 ** 2)
                c_grads["c_W2"] = ch1.T @ dch2
                c_grads["c_b2"] = dch2.sum(0)
                dch1 = (dch2 @ self.c_W2.T) * (1.0 - ch1 ** 2)
                c_grads["c_W1"] = ob.T @ dch1
                c_grads["c_b1"] = dch1.sum(0)
                adam_step(self.CRITIC_KEYS, c_grads, lr_critic)

            mean_kl = float(np.mean(ep_kls)) if ep_kls else 0.0
            approx_kls.append(mean_kl)
            if mean_kl > target_kl:
                break

        _, _, mu_all = self._actor_fwd(o_all)
        return {
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "mu_abs_mean": float(np.mean(np.abs(mu_all))),
            "std_mean": float(np.mean(np.exp(self.logstd))),
        }, adam_state


def balanced_train_specs(batch_size, seed):
    """困难族均衡课程采样（训练专用，与评测 seed=41000 / 留出集 seed=52000,63000 完全不重叠）。"""
    rng = np.random.default_rng(seed)
    # 重点强化 L / dumbbell / random_union / T，同时保留 bar / cube
    weights = [
        ("L", 0.20),
        ("dumbbell", 0.18),
        ("random_union", 0.22),
        ("T", 0.16),
        ("bar", 0.12),
        ("cube", 0.12),
    ]
    fams = [w[0] for w in weights]
    probs = np.array([w[1] for w in weights], dtype=float)
    probs /= probs.sum()

    specs = []
    for _ in range(batch_size):
        fam = str(rng.choice(fams, p=probs))
        if fam == "random_union":
            rects = []
            for _ in range(int(rng.integers(2, 4))):
                rects.append((float(rng.uniform(-0.02, 0.02)),
                              float(rng.uniform(-0.02, 0.02)),
                              float(rng.uniform(0.018, 0.055)),
                              float(rng.uniform(0.016, 0.040))))
            height = float(rng.uniform(0.020, 0.032))
        else:
            rects0, height, _ = SP.FAMILIES[fam]
            scale = float(rng.uniform(0.85, 1.15))
            rects = [(cx * scale, cy * scale, sx * scale, sy * scale)
                     for cx, cy, sx, sy in rects0]
            height = float(height * scale)
        r = float(rng.uniform(0.22, 0.34))
        th = float(rng.uniform(-0.7, 0.7))
        specs.append({
            "family": fam, "rects": rects, "height": height,
            "center": np.array([r * np.cos(th), r * np.sin(th)]),
            "yaw": float(rng.uniform(-np.pi, np.pi)),
        })
    return specs


def run_v09_ep(arg):
    ep, spec, params, seed, deterministic, max_retries = arg
    rng = np.random.default_rng(seed + ep)
    cb = CL9.ClosedLoopIrregController(None, np.array([0.28, -0.16]), [], rng=rng)
    if params is not None:
        pol = PPOActorCriticV09()
        pol.load(params)
        cb.v09_policy = pol
    cb.v09_rng = np.random.default_rng(seed + 888000 + ep)
    cb.v09_deterministic = deterministic
    try:
        cb.reset(spec["center"], rng=rng)
        CL9.apply_irreg_mode(spec["rects"], spec["height"])
        E.DATA.qpos[6:9] = [spec["center"][0], spec["center"][1], spec["height"] / 2.0]
        yaw = spec["yaw"]
        E.DATA.qpos[9:13] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        mujoco.mj_forward(E.MODEL, E.DATA)
        SP.set_scan_pose(spec["center"])
        cb.q_des = E.DATA.qpos[:6].copy()

        live_fn = CL9.make_live_mask_fn(spec, rng)
        mask, cam, Rc = live_fn()
        est = SP.estimate_shape(mask, cam, Rc, z_plane=float(np.clip(spec["height"] * 0.55, 0.008, 0.025)))
        if est is None:
            return {
                "ep": ep, "family": spec["family"], "holding": False,
                "obj_z_cm": 0.0, "collision_steps": 0, "reward_v08": -0.5,
                "reward_train": -0.5, "used_recovery": False, "traj": [],
            }

        r = cb.grasp_irregular_v09(est, spec["height"], live_mask_fn=live_fn, max_retries=max_retries)
        holding = bool(r["holding"])
        obj_z_cm = float(r["obj_z_cm"])
        col = int(r["collision_steps"])
        used_rec = bool(r["used_recovery"])
        # v0.8 原始奖励（严格同口径汇报）
        rew_v08 = T8.reward_irreg(r)
        # 训练终局奖励（与持物+防碰撞严格对齐）
        rew_term = (
            3.0 * holding
            + 0.4 * min(obj_z_cm, 18.0) / 18.0
            + 0.2 * (holding and not used_rec)
            - 0.05 * min(col, 25)
        )
        traj = []
        for i, step in enumerate(cb.v09_trajectory):
            u_arr = np.asarray(step["u"], dtype=float)
            r_step = float(step["reward"]) - 0.015 * float(np.mean(u_arr ** 2))
            if i == len(cb.v09_trajectory) - 1:
                r_step += rew_term
            traj.append({
                "obs": step["obs"].tolist(),
                "u": u_arr.tolist(),
                "logp": float(step["logp"]),
                "value": float(step["value"]),
                "reward": r_step,
            })
        return {
            "ep": ep, "family": spec["family"], "holding": holding,
            "obj_z_cm": obj_z_cm, "collision_steps": col,
            "reward_v08": float(rew_v08), "reward_train": float(rew_term),
            "used_recovery": used_rec, "q5": float(r["q5"]), "traj": traj,
        }
    finally:
        cb.close()


def compute_gae_batch(rows, gamma=0.98, lam=0.95):
    obs_l, u_l, lp_l, val_l, adv_l, ret_l = [], [], [], [], [], []
    for r in rows:
        tr = r["traj"]
        if not tr:
            continue
        T = len(tr)
        rews = np.array([s["reward"] for s in tr], dtype=float)
        vals = np.array([s["value"] for s in tr], dtype=float)
        advs = np.zeros(T, dtype=float)
        gae = 0.0
        for t in range(T - 1, -1, -1):
            next_v = vals[t + 1] if t + 1 < T else 0.0
            delta = rews[t] + gamma * next_v - vals[t]
            gae = delta + gamma * lam * gae
            advs[t] = gae
        rets = advs + vals
        for t in range(T):
            obs_l.append(tr[t]["obs"])
            u_l.append(tr[t]["u"])
            lp_l.append(tr[t]["logp"])
            val_l.append(vals[t])
            adv_l.append(advs[t])
            ret_l.append(rets[t])
    return (np.asarray(obs_l, float), np.asarray(u_l, float),
            np.asarray(lp_l, float), np.asarray(val_l, float),
            np.asarray(adv_l, float), np.asarray(ret_l, float))


def eval_on_specs(pool, specs, params, seed, max_retries=1):
    args = [(ep, s, params, seed, True, max_retries) for ep, s in enumerate(specs)]
    rows = pool.map(run_v09_ep, args)
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r["holding"])
    return {
        "n": len(rows),
        "holding_rate": float(np.mean([r["holding"] for r in rows])),
        "reward_v08_mean": float(np.mean([r["reward_v08"] for r in rows])),
        "collision_steps_mean": float(np.mean([r["collision_steps"] for r in rows])),
        "recovery_rate": float(np.mean([r["used_recovery"] for r in rows])),
        "by_family": {k: {"n": len(v), "held_rate": float(np.mean(v))} for k, v in sorted(fams.items())},
    }


def make_zero_policy(bound_scale=0.15, sigma0=0.20, seed=42):
    """精确零残差初始化：输出层全零 => 确定性动作恒为 0，与闭环底盘完全一致。"""
    pol = PPOActorCriticV09(sigma0=sigma0, seed=seed)
    pol.a_W3[:] = 0.0
    pol.a_b3[:] = 0.0
    pol.bounds = np.asarray(CL9.ACT_BOUNDS, dtype=float) * float(bound_scale)
    return pol


def train(iters=12, batch=64, max_workers=2, seed_base=240000, bound_scale=0.15,
          max_wall_s=720.0, lr_scale=0.45, beta_kl=0.12, ckpt_dir=None):
    """在当前 closed_loop_v09_irreg.py 底盘上，从精确零残差出发做受信域 PPO。
    - 每次更新后都在独立验证集 (seed=310000) 上评估，并把当前权重存档到 ckpt_dir；
    - 只有严格优于零残差底盘（held 更高，或 held 相同且 reward 更高）才替换 best；
    - policy_v09_irreg.npz 始终保存当前 best，训练中断也不会丢失进度。
    """
    t_start = time.time()
    max_workers = min(int(max_workers), 2)
    policy = make_zero_policy(bound_scale=bound_scale)
    adam_state = None
    rng_upd = np.random.default_rng(12345)
    val_specs = T8.irreg_specs(72, 310000)
    ckpt_dir = ckpt_dir or os.path.join(HERE, "ckpt_v09_irreg")
    os.makedirs(ckpt_dir, exist_ok=True)

    log = {"iters": [], "val_checks": [], "batch": batch, "max_workers": max_workers,
           "bound_scale": bound_scale, "beta_kl": beta_kl, "lr_scale": lr_scale,
           "init": "exact_zero_residual"}
    policy_path = os.path.join(HERE, "policy_v09_irreg.npz")
    log_path = os.path.join(HERE, "train_log_v09_irreg.json")

    def better(ev, best):
        if ev["holding_rate"] > best["holding_rate"] + 1e-9:
            return True
        if abs(ev["holding_rate"] - best["holding_rate"]) <= 1e-9 and ev["reward_v08_mean"] > best["reward_v08_mean"] + 1e-6:
            return True
        return False

    with Pool(max_workers) as pool:
        # 零残差底盘基线（params=None）
        val0 = eval_on_specs(pool, val_specs, None, 310000)
        best_val = val0
        best_params = policy.params()
        best_iter = -1
        policy.save(policy_path)
        log["val_checks"].append({"iter": -1, "is_best": True, **val0})
        print(f"[val zero chassis] held={val0['holding_rate']*100:.1f}% rew={val0['reward_v08_mean']:.3f} "
              f"col={val0['collision_steps_mean']:.2f} fams={ {k: round(v['held_rate']*100,1) for k,v in val0['by_family'].items()} }", flush=True)

        for it in range(iters):
            if time.time() - t_start > max_wall_s:
                print(f"[stop] wall budget {max_wall_s}s reached before iter {it}", flush=True)
                break
            t_it = time.time()
            ep_seed = seed_base + it * 1000
            specs = balanced_train_specs(batch, ep_seed)
            args = [(ep, s, policy.params(), ep_seed, False, 1) for ep, s in enumerate(specs)]
            rows = pool.map(run_v09_ep, args)

            obs, u, old_lp, old_v, adv, ret = compute_gae_batch(rows)
            if it == 0:
                policy.set_obs_stats(obs)

            frac = it / max(1, iters - 1)
            decay = 0.3 + 0.7 * 0.5 * (1.0 + np.cos(np.pi * frac))
            lr_a = 1.8e-3 * lr_scale * decay
            lr_c = 3.5e-3 * decay

            upd_info, adam_state = policy.update(
                obs, u, adv, ret, old_lp, old_v,
                lr_actor=lr_a, lr_critic=lr_c, epochs=4, mb_size=64,
                clip=0.15, vclip=0.30, ent_coef=0.0, beta_kl=beta_kl,
                target_kl=0.015, adam_state=adam_state, rng=rng_upd)

            fams = {}
            for r in rows:
                fams.setdefault(r["family"], []).append(r["holding"])
            fam_rates = {k: round(float(np.mean(v)) * 100, 1) for k, v in sorted(fams.items())}
            it_info = {
                "iter": it,
                "n_steps": int(len(obs)),
                "holding_rate": float(np.mean([r["holding"] for r in rows])),
                "reward_v08_mean": float(np.mean([r["reward_v08"] for r in rows])),
                "collision_steps_mean": float(np.mean([r["collision_steps"] for r in rows])),
                "wall_s": round(time.time() - t_it, 1),
                "by_family_pct": fam_rates,
                **upd_info,
            }

            # 每次更新后都验证并存档
            policy.save(os.path.join(ckpt_dir, f"ckpt_it{it:02d}.npz"))
            val = eval_on_specs(pool, val_specs, policy.params(), 310000)
            is_best = better(val, best_val)
            if is_best:
                best_val = val
                best_params = policy.params()
                best_iter = it
                policy.save(policy_path)
            it_info["val_holding_rate"] = val["holding_rate"]
            it_info["val_reward"] = val["reward_v08_mean"]
            log["iters"].append(it_info)
            log["val_checks"].append({"iter": it, "is_best": bool(is_best), **val})
            vf = {k: round(v["held_rate"] * 100, 1) for k, v in val["by_family"].items()}
            print(f"[it {it:02d}/{iters}] train held={it_info['holding_rate']*100:5.1f}% kl={it_info['approx_kl']:.4f} "
                  f"std={it_info['std_mean']:.3f} |mu|={it_info['mu_abs_mean']:.3f} t={time.time()-t_it:.0f}s || "
                  f"val held={val['holding_rate']*100:5.1f}% rew={val['reward_v08_mean']:.3f} fams={vf}"
                  f"{'  -> NEW BEST saved' if is_best else ''}", flush=True)
            with open(log_path, "w") as f:
                json.dump(log, f, ensure_ascii=False, indent=2)

    policy.load(best_params)
    policy.save(policy_path)
    log["total_episodes"] = len(log["iters"]) * batch
    log["wall_s"] = round(time.time() - t_start, 1)
    log["best_val_holding_rate"] = float(best_val["holding_rate"])
    log["best_iter"] = best_iter
    log["zero_val_holding_rate"] = float(val0["holding_rate"])
    with open(log_path, "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"DONE training: {len(log['iters'])} iters in {log['wall_s']}s, zero val={val0['holding_rate']*100:.1f}%, "
          f"best val={best_val['holding_rate']*100:.1f}% (iter {best_iter})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bound-scale", type=float, default=0.15)
    ap.add_argument("--max-wall-s", type=float, default=720.0)
    ap.add_argument("--beta-kl", type=float, default=0.12)
    ap.add_argument("--lr-scale", type=float, default=0.45)
    args = ap.parse_args()
    train(iters=args.iters, batch=args.batch, max_workers=min(args.workers, 2),
          bound_scale=args.bound_scale, max_wall_s=args.max_wall_s,
          beta_kl=args.beta_kl, lr_scale=args.lr_scale)
