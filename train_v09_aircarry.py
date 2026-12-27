"""Residual PPO trainer for v0.9 air-origin carry (carry_air_ground / carry_air_air).

Actor-critic residual policy over the closed-loop controller, with a KL penalty
toward the zero-residual prior. One residual decision per carry, taken from
vision + proprioception only, applied to the destination aim (radial,
tangential, z, pitch) and the ground release height.
Training seeds are disjoint from benchmark (8000) and held-out (18000) seeds.
max_workers <= 2.
"""
import argparse
import json
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time
from multiprocessing import Pool

import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v073 as SK3
import layout_simple as L
import closed_loop_v09_aircarry as AC
from eval_v09_aircarry import sample_dest

HERE = os.path.dirname(os.path.abspath(__file__))


class ActorCriticResidual:
    def __init__(self, obs_dim, bounds, hidden=32, init_std=0.30, seed=7):
        self.obs_dim = int(obs_dim)
        self.bounds = np.asarray(bounds, float)
        self.act_dim = len(self.bounds)
        self.hidden = int(hidden)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / (2 * hidden)), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = np.zeros((hidden, self.act_dim))
        self.b3 = np.zeros(self.act_dim)
        self.log_std = np.full(self.act_dim, np.log(init_std))
        self.VW1 = rng.normal(0, np.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.Vb1 = np.zeros(hidden)
        self.VW2 = np.zeros((hidden, 1))
        self.Vb2 = np.zeros(1)
        self._m, self._v, self._t = {}, {}, 0

    def names(self):
        return ["W1", "b1", "W2", "b2", "W3", "b3", "log_std", "VW1", "Vb1", "VW2", "Vb2"]

    def save_prefixed(self, prefix):
        d = {f"{prefix}{k}": getattr(self, k).copy() for k in self.names()}
        d[f"{prefix}bounds"] = self.bounds.copy()
        return d

    def load_prefixed(self, d, prefix):
        for k in self.names():
            if f"{prefix}{k}" in d:
                setattr(self, k, np.asarray(d[f"{prefix}{k}"], float).copy())
        return self

    def actor(self, X):
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return h2 @ self.W3 + self.b3, (h1, h2)

    def critic(self, X):
        vh1 = np.tanh(X @ self.VW1 + self.Vb1)
        return (vh1 @ self.VW2 + self.Vb2).squeeze(-1), vh1

    def act(self, obs, rng=None, deterministic=True):
        X = np.clip(np.asarray(obs, float), -5, 5)[None, :]
        mu, _ = self.actor(X)
        mu = mu[0]
        val = float(self.critic(X)[0][0])
        std = np.exp(np.clip(self.log_std, np.log(0.05), np.log(0.6)))
        if deterministic or rng is None:
            u = mu.copy()
            logp = 0.0
        else:
            u = mu + std * rng.normal(size=self.act_dim)
            logp = float(-0.5 * np.sum(((u - mu) / std) ** 2 + 2 * np.log(std) + np.log(2 * np.pi)))
        return np.tanh(u) * self.bounds, u, logp, val

    def _adam(self, grads, lr, clip=1.0):
        self._t += 1
        tot = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        sc = min(1.0, clip / (tot + 1e-8))
        for k, g in grads.items():
            g = g * sc
            m = 0.9 * self._m.get(k, 0) + 0.1 * g
            v = 0.999 * self._v.get(k, 0) + 0.001 * g * g
            self._m[k], self._v[k] = m, v
            mh = m / (1 - 0.9 ** self._t)
            vh = v / (1 - 0.999 ** self._t)
            p = getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8)
            if k == "log_std":
                p = np.clip(p, np.log(0.06), np.log(0.5))
            setattr(self, k, p)

    def ppo_update(self, obs, u, old_logp, adv, ret, epochs=4, clip_eps=0.2,
                   kl_coef=0.15, lr=2e-3):
        X = np.clip(np.asarray(obs, float), -5, 5)
        U = np.asarray(u, float)
        old = np.asarray(old_logp, float)
        A = np.asarray(adv, float)
        R = np.asarray(ret, float)
        if len(X) == 0:
            return {}
        A = (A - A.mean()) / (A.std() + 1e-6)
        N = len(X)
        info = {}
        for _ in range(epochs):
            mu, (h1, h2) = self.actor(X)
            std = np.exp(np.clip(self.log_std, np.log(0.06), np.log(0.5)))
            var = std ** 2
            diff = U - mu
            lp = -0.5 * np.sum(diff ** 2 / var + 2 * np.log(std) + np.log(2 * np.pi), axis=1)
            ratio = np.exp(np.clip(lp - old, -8, 8))
            clipped = ((A >= 0) & (ratio > 1 + clip_eps)) | ((A < 0) & (ratio < 1 - clip_eps))
            dlp = np.where(clipped, 0.0, -ratio * A) / N
            dmu = dlp[:, None] * diff / var
            # KL to zero-mean prior keeps residuals near the closed-loop controller
            prior_var = 0.30 ** 2
            dmu += kl_coef * mu / (N * prior_var)
            g = {}
            g["W3"] = h2.T @ dmu + 1e-4 * self.W3
            g["b3"] = dmu.sum(0)
            dh2 = dmu @ self.W3.T
            dz2 = dh2 * (1 - h2 ** 2)
            g["W2"] = h1.T @ dz2 + 1e-4 * self.W2
            g["b2"] = dz2.sum(0)
            dz1 = (dz2 @ self.W2.T) * (1 - h1 ** 2)
            g["W1"] = X.T @ dz1 + 1e-4 * self.W1
            g["b1"] = dz1.sum(0)
            g["log_std"] = np.sum(dlp[:, None] * (diff ** 2 / var - 1), axis=0)
            val, vh1 = self.critic(X)
            dv = ((val - R) / N)[:, None]
            g["VW2"] = vh1.T @ dv + 1e-4 * self.VW2
            g["Vb2"] = dv.sum(0)
            dvh = (dv @ self.VW2.T) * (1 - vh1 ** 2)
            g["VW1"] = X.T @ dvh + 1e-4 * self.VW1
            g["Vb1"] = dvh.sum(0)
            self._adam(g, lr)
            info = {"approx_kl": float(np.mean(old - lp)),
                    "kl_to_prior": float(np.mean(0.5 * np.sum(mu ** 2 / prior_var + prior_var - 1 - np.log(prior_var), axis=1))),
                    "mu_abs_mean": float(np.mean(np.abs(np.tanh(mu) * self.bounds)))}
        return info


def run_train_ep(arg):
    kind, seed, dr, params, stochastic, noise_seed = arg
    rng = np.random.default_rng(seed)
    cube_xy, tgt, obstacles = L.simple_layout(rng)
    drs = SK3.sample_dr_v073(np.random.default_rng(seed + 77)) if dr else None
    ac = G.sample_air_cube(rng)
    end_kind = "ground" if kind.endswith("_ground") else "air"
    dest, dp = sample_dest(rng, end_kind, obstacles, ac["pos"][:2])
    cb = AC.CerebellumV09AirCarry(None, tgt, obstacles, dr=drs,
                                  rng=np.random.default_rng(seed + 5))
    if params is not None:
        pol = ActorCriticResidual(AC.CARRY_OBS_DIM, AC.CARRY_BOUNDS)
        pol.load_prefixed(params, "carry_")
        cb.carry_policy = pol
    cb.carry_deterministic = not stochastic
    cb.carry_rng = np.random.default_rng(noise_seed)
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(seed + 5))
        cb.pickup_air(ac)
        holding0 = bool(cb._holding() and E.cube_pos()[2] > 0.05)
        res = getattr(cb, kind)(dest, dp)
        cube = E.cube_pos()
        if end_kind == "ground":
            err = float(np.linalg.norm(cube[:2] - dest[:2]) * 100)
            pos_ok = err < 6 and cube[2] < 0.05
        else:
            err = float(np.linalg.norm(cube - dest) * 100)
            pos_ok = err < 6 and bool(cb._holding())
        pe = float(res["pitch_err_deg"])
        success = bool(pos_ok and pe <= 15)
        slipped = bool(res.get("slipped"))
        collided = bool(res.get("collision_steps", 0) > 0)
        reward = (2.0 if success else 0.0) + max(0.0, 1.0 - err / 6.0) \
            + 0.3 * max(0.0, 1.0 - pe / 15.0) - (1.0 if slipped else 0.0) \
            - (1.0 if collided else 0.0)
        recs = cb._carry_records
        return {"kind": kind, "dr": dr, "holding0": holding0, "success": success,
                "slipped": slipped, "collided": collided, "err": err, "pitch": pe,
                "reward": float(reward),
                "obs": [r["obs"].tolist() for r in recs],
                "u": [None if r["u"] is None else r["u"].tolist() for r in recs],
                "logp": [r["logp"] for r in recs],
                "val": [r["val"] for r in recs]}
    finally:
        cb.close()


def make_specs(n, base, it):
    specs = []
    for i in range(n):
        seed = base + it * 1000 + i
        kind = "carry_air_ground" if i % 2 == 0 else "carry_air_air"
        dr = (i % 4) >= 2
        specs.append((kind, seed, dr))
    return specs


def evaluate(pool, specs, params, scale_tag=""):
    rows = pool.map(run_train_ep, [(k, s, d, params, False, 0) for k, s, d in specs])
    held = [r for r in rows if r["holding0"]]
    return {
        "n": len(rows),
        "hold": float(np.mean([r["holding0"] for r in rows])),
        "e2e": float(np.mean([r["success"] for r in rows])),
        "cgh": float(np.mean([r["success"] for r in held])) if held else 0.0,
        "reward": float(np.mean([r["reward"] for r in rows])),
        "slip": float(np.mean([r["slipped"] for r in held])) if held else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--kl", type=float, default=0.15)
    ap.add_argument("--out", default=os.path.join(HERE, "policy_v09_aircarry.npz"))
    args = ap.parse_args()
    t0 = time.time()
    pol = ActorCriticResidual(AC.CARRY_OBS_DIM, AC.CARRY_BOUNDS)
    val_specs = make_specs(24, 70000, 0)
    log = {"algo": "residual PPO actor-critic + KL-to-zero-prior", "max_workers": 2,
           "obs_dim": AC.CARRY_OBS_DIM, "bounds": AC.CARRY_BOUNDS.tolist(),
           "train_seed_base": 50000, "val_seed_base": 70000, "iters": []}
    best_score, best = -1e9, None
    with Pool(2) as pool:
        v = evaluate(pool, val_specs, None)
        print("val zero-residual", v, flush=True)
        log["val_zero_residual"] = v
        best_score = v["cgh"] + 0.5 * v["e2e"] + 0.1 * v["reward"]
        best = pol.save_prefixed("carry_")
        for it in range(args.iters):
            params = pol.save_prefixed("carry_")
            specs = make_specs(args.batch, 50000, it)
            rows = pool.map(run_train_ep, [(k, s, d, params, True, 900 + it * 100 + i)
                                           for i, (k, s, d) in enumerate(specs)])
            obs, u, lp, adv, ret = [], [], [], [], []
            for r in rows:
                for o, uu, l, vv in zip(r["obs"], r["u"], r["logp"], r["val"]):
                    if uu is None:
                        continue
                    obs.append(o); u.append(uu); lp.append(l)
                    adv.append(r["reward"] - vv); ret.append(r["reward"])
            info = pol.ppo_update(obs, u, lp, adv, ret, kl_coef=args.kl, lr=args.lr)
            v = evaluate(pool, val_specs, pol.save_prefixed("carry_"))
            score = v["cgh"] + 0.5 * v["e2e"] + 0.1 * v["reward"]
            train_held = [r for r in rows if r["holding0"]]
            entry = {"iter": it, "episodes": len(rows), "transitions": len(obs),
                     "train_reward": float(np.mean([r["reward"] for r in rows])),
                     "train_cgh": float(np.mean([r["success"] for r in train_held])) if train_held else None,
                     "val": v, "score": score, **info}
            log["iters"].append(entry)
            print(json.dumps(entry), flush=True)
            if score > best_score + 1e-9:
                best_score, best = score, pol.save_prefixed("carry_")
                entry["saved_best"] = True
    np.savez(args.out, **best, obs_dim=AC.CARRY_OBS_DIM, act_dim=len(AC.CARRY_BOUNDS))
    log["best_score"] = best_score
    log["wall_s"] = round(time.time() - t0, 1)
    log["policy"] = os.path.basename(args.out)
    with open(os.path.join(HERE, "train_log_v09_aircarry.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("saved", args.out, "best_score", best_score, flush=True)


if __name__ == "__main__":
    main()
