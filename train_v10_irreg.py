"""笨笨 v1.0 异形物体深度残差强化学习训练（train_v10_irreg.py）。

相对 v0.9（9 轮、bound_scale=0.15、beta_kl=0.12，最终未能稳定超过零残差底盘）的升级：
- 残差幅度放宽为 v0.9 标称上限的 3 倍（ACT_BOUNDS_V10），输出层零初始化 => iter 0 等于 v0.9 闭环底盘
- 49 维形状/几何感知观测 + 运行时观测归一化（running mean/std）
- 64x64 tanh Actor + 独立 64x64 tanh Critic
- 稠密阶段奖励：主轴对齐、下降无扰动、闭合落座/双垫对称接触、预抬与终抬稳定（抗旋转滑脱）+ 强终局成功奖励
- 新增闭合后第 4 个决策步（夹持力/抬升适应），专门针对“夹住后终抬滑脱/翻转”这一最大失败来源
- 困难形状过采样（L / dumbbell / random_union），40 轮 PPO，每轮 48~60 集
- GAE + KL guard + 余弦退火学习率 + 熵奖励
- 每 2 轮在固定验证集（seed=910000, n=60，多形状）上验证，验证成功率提升即保存 policy_v10_irreg.npz；
  每轮保存 policy_v10_irreg_last.npz 并立即写 train_log_v10_irreg.json
- 训练结束后自动在最佳权重上跑完整评测（benchmark seed 41000 n=60 + 留出集 52000/63000），写 metrics_v10_irreg.json 并打印 ALL_DONE
- 多进程严格限制 MAX_WORKERS = 2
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
import closed_loop_v10_irreg as CL10

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_WORKERS = 2
VAL_SEED = 910000
VAL_N = 60

class PPOActorCriticV10:
    """2层 MLP Actor + 独立 2层 MLP Critic（纯 NumPy，支持 GAE + Mini-batch PPO）。"""

    def __init__(self, obs_dim=CL10.OBS_DIM_V10, act_dim=CL10.ACT_DIM,
                 bounds=CL10.ACT_BOUNDS_V10, hidden=64, sigma0=0.30, seed=0):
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
        d["stats_seen"] = np.array([getattr(self, "_stats_seen", 0)])
        return d

    def load(self, d):
        for k in self.ACTOR_KEYS + self.CRITIC_KEYS + ["obs_mean", "obs_std", "bounds"]:
            setattr(self, k, np.asarray(d[k], dtype=float).copy())
        self.obs_dim = self.a_W1.shape[0]
        self.act_dim = self.a_W3.shape[1]
        if "stats_seen" in d:
            self._stats_seen = int(np.asarray(d["stats_seen"]).ravel()[0])
        return self

    def save(self, path):
        np.savez(path, **self.params())

    def update_obs_stats(self, obs_batch, momentum=0.15):
        """运行时观测归一化：指数滑动更新均值/方差。"""
        obs_batch = np.asarray(obs_batch, dtype=float)
        if not hasattr(self, "_stats_seen"):
            self._stats_seen = 0
        if self._stats_seen == 0:
            self.obs_mean = obs_batch.mean(0)
            self.obs_std = np.maximum(obs_batch.std(0), 1e-3)
        else:
            self.obs_mean = (1 - momentum) * self.obs_mean + momentum * obs_batch.mean(0)
            self.obs_std = np.maximum((1 - momentum) * self.obs_std + momentum * obs_batch.std(0), 1e-3)
        self._stats_seen += 1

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
                self.logstd[:] = np.clip(self.logstd, np.log(0.10), np.log(0.70))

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




def balanced_train_specs(batch_size, seed):
    """困难形状过采样课程（训练专用 seed，与验证 910000 / 评测 41000 / 留出 52000,63000 不重叠）。"""
    rng = np.random.default_rng(seed)
    weights = [
        ("L", 0.26),
        ("dumbbell", 0.22),
        ("random_union", 0.26),
        ("T", 0.08),
        ("bar", 0.09),
        ("cube", 0.09),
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


def run_v10_ep(arg):
    ep, spec, params, seed, deterministic, max_retries = arg
    rng = np.random.default_rng(seed + ep)
    cb = CL10.DeepResidualIrregController(None, np.array([0.28, -0.16]), [], rng=rng)
    if params is not None:
        pol = PPOActorCriticV10()
        pol.load(params)
        cb.v10_policy = pol
    cb.v10_rng = np.random.default_rng(seed + 888000 + ep)
    cb.v10_deterministic = deterministic
    try:
        cb.reset(spec["center"], rng=rng)
        CL10.apply_irreg_mode(spec["rects"], spec["height"])
        E.DATA.qpos[6:9] = [spec["center"][0], spec["center"][1], spec["height"] / 2.0]
        yaw = spec["yaw"]
        E.DATA.qpos[9:13] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        mujoco.mj_forward(E.MODEL, E.DATA)
        SP.set_scan_pose(spec["center"])
        cb.q_des = E.DATA.qpos[:6].copy()

        live_fn = CL10.make_live_mask_fn(spec, rng)
        mask, cam, Rc = live_fn()
        est = SP.estimate_shape(mask, cam, Rc, z_plane=float(np.clip(spec["height"] * 0.55, 0.008, 0.025)))
        if est is None:
            return {
                "ep": ep, "family": spec["family"], "holding": False,
                "obj_z_cm": 0.0, "collision_steps": 0, "reward_v08": -0.5,
                "reward_train": -0.5, "used_recovery": False, "traj": [],
            }

        r = cb.grasp_irregular_v10(est, spec["height"], live_mask_fn=live_fn, max_retries=max_retries)
        holding = bool(r["holding"])
        obj_z_cm = float(r["obj_z_cm"])
        col = int(r["collision_steps"])
        used_rec = bool(r["used_recovery"])
        rew_v08 = T8.reward_irreg(r)
        # 强终局成功奖励
        rew_term = (
            4.0 * holding
            + 0.5 * min(obj_z_cm, 18.0) / 18.0
            + 0.3 * (holding and not used_rec)
            - 0.05 * min(col, 25)
            - 0.3 * used_rec
        )
        traj = []
        n = len(cb.v10_trajectory)
        for i, step in enumerate(cb.v10_trajectory):
            u_arr = np.asarray(step["u"], dtype=float)
            r_step = float(step["reward"]) - 0.004 * float(np.mean(np.tanh(u_arr) ** 2))
            if i == n - 1:
                r_step += rew_term
            traj.append({
                "obs": np.asarray(step["obs"], dtype=float).tolist(),
                "u": u_arr.tolist(),
                "logp": float(step["logp"]),
                "value": float(step["value"]),
                "reward": float(r_step),
            })
        return {
            "ep": ep, "family": spec["family"], "holding": holding,
            "obj_z_cm": obj_z_cm, "collision_steps": col,
            "reward_v08": float(rew_v08), "reward_train": float(rew_term + sum(s["reward"] for s in traj)),
            "used_recovery": used_rec, "q5": float(r["q5"]), "traj": traj,
        }
    finally:
        cb.close()


def eval_on_specs(pool, specs, params, seed, max_retries=1, keep_rows=False):
    args = [(ep, s, params, seed, True, max_retries) for ep, s in enumerate(specs)]
    rows = pool.map(run_v10_ep, args)
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r["holding"])
    out = {
        "n": len(rows),
        "holding_rate": float(np.mean([r["holding"] for r in rows])),
        "reward_v08_mean": float(np.mean([r["reward_v08"] for r in rows])),
        "collision_steps_mean": float(np.mean([r["collision_steps"] for r in rows])),
        "recovery_rate": float(np.mean([r["used_recovery"] for r in rows])),
        "by_family": {k: {"n": len(v), "held_rate": float(np.mean(v))} for k, v in sorted(fams.items())},
    }
    if keep_rows:
        out["episodes"] = [{"ep": r["ep"], "family": r["family"], "holding": bool(r["holding"]),
                            "obj_z_cm": round(float(r["obj_z_cm"]), 2),
                            "used_recovery": bool(r["used_recovery"])} for r in rows]
    return out


def make_zero_policy(sigma0=0.35, seed=42):
    """精确零残差初始化：输出层全零 => 确定性动作恒为 0，与 v0.9 闭环底盘完全一致。"""
    pol = PPOActorCriticV10(sigma0=sigma0, seed=seed)
    pol.a_W3[:] = 0.0
    pol.a_b3[:] = 0.0
    pol.bounds = np.asarray(CL10.ACT_BOUNDS_V10, dtype=float).copy()
    return pol


def _dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def train(iters=40, batch=56, max_workers=2, seed_base=540000, smoke=False, run_final_eval=True):
    t_start = time.time()
    max_workers = min(int(max_workers), MAX_WORKERS)
    policy = make_zero_policy()
    adam_state = None
    rng_upd = np.random.default_rng(20261227)
    val_specs = T8.irreg_specs(VAL_N, VAL_SEED)

    suffix = "_smoke" if smoke else ""
    policy_path = os.path.join(HERE, f"policy_v10_irreg{suffix}.npz")
    last_path = os.path.join(HERE, f"policy_v10_irreg{suffix}_last.npz")
    log_path = os.path.join(HERE, f"train_log_v10_irreg{suffix}.json")
    ckpt_dir = os.path.join(HERE, f"ckpt_v10_irreg{suffix}")
    os.makedirs(ckpt_dir, exist_ok=True)

    log = {"version": "v1.0_irreg", "iters": [], "val_checks": [], "batch": batch,
           "max_workers": max_workers, "planned_iters": iters, "smoke": bool(smoke),
           "bounds": [float(b) for b in CL10.ACT_BOUNDS_V10],
           "v09_nominal_bounds": [float(b) for b in CL10.ACT_BOUNDS],
           "obs_dim": CL10.OBS_DIM_V10, "val_seed": VAL_SEED, "val_n": VAL_N,
           "init": "exact_zero_residual"}

    def better(ev, best):
        if ev["holding_rate"] > best["holding_rate"] + 1e-9:
            return True
        if abs(ev["holding_rate"] - best["holding_rate"]) <= 1e-9 and \
                ev["reward_v08_mean"] > best["reward_v08_mean"] + 1e-6:
            return True
        return False

    with Pool(max_workers) as pool:
        tv = time.time()
        val0 = eval_on_specs(pool, val_specs, None, VAL_SEED)
        best_val = val0
        best_params = policy.params()
        best_iter = -1
        policy.save(policy_path)
        policy.save(last_path)
        log["val_checks"].append({"iter": -1, "is_best": True, **val0})
        log["zero_val_holding_rate"] = float(val0["holding_rate"])
        _dump(log_path, log)
        print(f"[val zero chassis] held={val0['holding_rate']*100:.1f}% rew={val0['reward_v08_mean']:.3f} "
              f"col={val0['collision_steps_mean']:.2f} t={time.time()-tv:.0f}s fams="
              f"{ {k: round(v['held_rate']*100,1) for k,v in val0['by_family'].items()} }", flush=True)

        for it in range(iters):
            t_it = time.time()
            ep_seed = seed_base + it * 1000
            specs = balanced_train_specs(batch, ep_seed)
            args = [(ep, s, policy.params(), ep_seed, False, 1) for ep, s in enumerate(specs)]
            rows = pool.map(run_v10_ep, args)
            t_roll = time.time() - t_it

            obs, u, old_lp, old_v, adv, ret = compute_gae_batch(rows)
            if len(obs) == 0:
                print(f"[it {it}] no transitions collected", flush=True)
                continue

            frac = it / max(1, iters - 1)
            decay = 0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))
            lr_a = 1.0e-3 * decay
            lr_c = 3.0e-3 * decay

            upd_info, adam_state = policy.update(
                obs, u, adv, ret, old_lp, old_v,
                lr_actor=lr_a, lr_critic=lr_c, epochs=6, mb_size=64,
                clip=0.20, vclip=0.30, ent_coef=0.003, beta_kl=0.0,
                target_kl=0.025, adam_state=adam_state, rng=rng_upd)
            # 运行时观测归一化：在本轮更新之后更新统计量，保证本轮 old logp 与更新使用同一归一化
            policy.update_obs_stats(obs)

            fams = {}
            for r in rows:
                fams.setdefault(r["family"], []).append(r["holding"])
            fam_rates = {k: round(float(np.mean(v)) * 100, 1) for k, v in sorted(fams.items())}
            it_info = {
                "iter": it,
                "n_episodes": len(rows),
                "n_steps": int(len(obs)),
                "holding_rate": float(np.mean([r["holding"] for r in rows])),
                "reward_v08_mean": float(np.mean([r["reward_v08"] for r in rows])),
                "reward_train_mean": float(np.mean([r["reward_train"] for r in rows])),
                "collision_steps_mean": float(np.mean([r["collision_steps"] for r in rows])),
                "recovery_rate": float(np.mean([r["used_recovery"] for r in rows])),
                "lr_actor": float(lr_a),
                "rollout_s": round(t_roll, 1),
                "by_family_pct": fam_rates,
                **upd_info,
            }
            policy.save(last_path)
            policy.save(os.path.join(ckpt_dir, f"ckpt_it{it:02d}.npz"))

            msg_val = ""
            if (it + 1) % 2 == 0 or it == iters - 1:
                tv = time.time()
                val = eval_on_specs(pool, val_specs, policy.params(), VAL_SEED)
                is_best = better(val, best_val)
                if is_best:
                    best_val = val
                    best_params = policy.params()
                    best_iter = it
                    policy.save(policy_path)
                it_info["val_holding_rate"] = val["holding_rate"]
                it_info["val_reward"] = val["reward_v08_mean"]
                it_info["val_is_best"] = bool(is_best)
                log["val_checks"].append({"iter": it, "is_best": bool(is_best), **val})
                vf = {k: round(v["held_rate"] * 100, 1) for k, v in val["by_family"].items()}
                msg_val = (f" || val held={val['holding_rate']*100:5.1f}% rew={val['reward_v08_mean']:.3f} "
                           f"fams={vf}{'  -> NEW BEST saved' if is_best else ''} (val {time.time()-tv:.0f}s)")
            it_info["wall_s"] = round(time.time() - t_it, 1)
            log["iters"].append(it_info)
            log["best_iter"] = best_iter
            log["best_val_holding_rate"] = float(best_val["holding_rate"])
            log["elapsed_s"] = round(time.time() - t_start, 1)
            _dump(log_path, log)
            print(f"[it {it:02d}/{iters}] train held={it_info['holding_rate']*100:5.1f}% "
                  f"rew_train={it_info['reward_train_mean']:.3f} kl={it_info['approx_kl']:.4f} "
                  f"std={it_info['std_mean']:.3f} |mu|={it_info['mu_abs_mean']:.3f} "
                  f"steps={it_info['n_steps']} t={it_info['wall_s']:.0f}s{msg_val}", flush=True)

    policy.load(best_params)
    policy.save(policy_path)
    log["total_episodes"] = int(sum(i["n_episodes"] for i in log["iters"]))
    log["wall_s"] = round(time.time() - t_start, 1)
    log["best_val_holding_rate"] = float(best_val["holding_rate"])
    log["best_iter"] = best_iter
    _dump(log_path, log)
    print(f"DONE training: {len(log['iters'])} iters in {log['wall_s']}s, zero val={val0['holding_rate']*100:.1f}%, "
          f"best val={best_val['holding_rate']*100:.1f}% (iter {best_iter})", flush=True)

    if run_final_eval and not smoke:
        import eval_v10_irreg as EV
        EV.run_full_eval(policy_path=policy_path, train_log=log)
    print("ALL_DONE" if not smoke else "SMOKE_DONE", flush=True)
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--batch", type=int, default=56)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    args = ap.parse_args()
    train(iters=args.iters, batch=args.batch, max_workers=min(args.workers, MAX_WORKERS),
          smoke=args.smoke, run_final_eval=not args.no_final_eval)
