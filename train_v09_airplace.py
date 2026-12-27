"""Residual PPO (Actor-Critic + KL-to-zero-residual prior) for v0.9 carry_ground_air.

One decision per episode at the terminal hover: observation is built from the
destination command, proprioceptive seat estimate and FK prediction; the action
is a bounded residual on the IK target (dx, dy, dz, pitch-band).
Training reward uses the simulator outcome (allowed for learning); the
controller itself never reads ground-truth object poses.
Training seeds are disjoint from benchmark (8000) and held-out seeds.
"""
import argparse
import json
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import expert_grasp as E
import grasp_v07 as G
import skills_v073 as SK3
import layout_simple as L
import closed_loop_v09_airplace as AP
from eval_v09_airplace import sample_dest

OBS_DIM = AP.AIRPLACE_OBS_DIM
BOUNDS = AP.AIRPLACE_BOUNDS
ACT_DIM = AP.AIRPLACE_ACT_DIM


class ResidualPPO:
    def __init__(self, obs_dim=OBS_DIM, bounds=BOUNDS, hidden=32, init_std=0.5, seed=7):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.bounds = obs_dim, np.asarray(bounds, float)
        self.act_dim = len(self.bounds)
        h = hidden
        self.W1 = rng.normal(0, np.sqrt(2 / (obs_dim + h)), (obs_dim, h)); self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, np.sqrt(2 / (2 * h)), (h, h)); self.b2 = np.zeros(h)
        self.W3 = np.zeros((h, self.act_dim)); self.b3 = np.zeros(self.act_dim)
        self.log_std = np.full(self.act_dim, np.log(init_std))
        self.VW1 = rng.normal(0, np.sqrt(2 / (obs_dim + h)), (obs_dim, h)); self.Vb1 = np.zeros(h)
        self.VW2 = np.zeros((h, 1)); self.Vb2 = np.zeros(1)
        self.obs_mean = np.zeros(obs_dim); self.obs_std = np.ones(obs_dim)
        self._m, self._v, self._t = {}, {}, 0

    NAMES = ["W1", "b1", "W2", "b2", "W3", "b3", "log_std", "VW1", "Vb1", "VW2", "Vb2",
             "obs_mean", "obs_std"]

    def save(self, path):
        np.savez(path, **{k: getattr(self, k) for k in self.NAMES})

    def load(self, path):
        d = np.load(path)
        for k in self.NAMES:
            if k in d:
                setattr(self, k, np.asarray(d[k], float).copy())
        return self

    def state(self):
        return {k: getattr(self, k).copy() for k in self.NAMES}

    def restore(self, s):
        for k, v in s.items():
            setattr(self, k, v.copy())

    def _norm(self, X):
        return np.clip((X - self.obs_mean) / self.obs_std, -5, 5)

    def forward_actor(self, X):
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return h2 @ self.W3 + self.b3, (h1, h2)

    def value(self, X):
        vh1 = np.tanh(X @ self.VW1 + self.Vb1)
        return (vh1 @ self.VW2 + self.Vb2).ravel(), vh1

    def act(self, obs, rng=None, deterministic=True):
        X = self._norm(np.atleast_2d(np.asarray(obs, float)))
        mu, _ = self.forward_actor(X)
        mu = mu[0]
        val = float(self.value(X)[0][0])
        std = np.exp(np.clip(self.log_std, np.log(0.05), np.log(1.0)))
        if deterministic or rng is None:
            u = mu.copy(); logp = 0.0
        else:
            u = mu + std * rng.normal(size=self.act_dim)
            logp = float(-0.5 * np.sum(((u - mu) / std) ** 2 + 2 * np.log(std) + np.log(2 * np.pi)))
        return np.tanh(u) * self.bounds, u, logp, val

    def _adam(self, grads, lr):
        self._t += 1
        tot = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        sc = min(1.0, 1.0 / (tot + 1e-8))
        for k, g in grads.items():
            g = g * sc
            m = 0.9 * self._m.get(k, 0) + 0.1 * g
            v = 0.999 * self._v.get(k, 0) + 0.001 * g * g
            self._m[k], self._v[k] = m, v
            mh = m / (1 - 0.9 ** self._t); vh = v / (1 - 0.999 ** self._t)
            p = getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8)
            if k == "log_std":
                p = np.clip(p, np.log(0.1), np.log(0.9))
            setattr(self, k, p)

    def update(self, obs, U, old_logp, rew, epochs=8, clip=0.2, kl_coef=0.05, lr=3e-3):
        X = self._norm(np.asarray(obs, float))
        U = np.asarray(U, float); old = np.asarray(old_logp, float)
        R = np.asarray(rew, float)
        # critic baseline
        for _ in range(20):
            val, vh1 = self.value(X)
            err = val - R
            dv = (err / len(X))[:, None]
            self._adam({"VW2": vh1.T @ dv, "Vb2": dv.sum(0),
                        "VW1": X.T @ (dv @ self.VW2.T * (1 - vh1 ** 2)),
                        "Vb1": (dv @ self.VW2.T * (1 - vh1 ** 2)).sum(0)}, lr=5e-3)
        val, _ = self.value(X)
        A = R - val
        A = (A - A.mean()) / (A.std() + 1e-6)
        N = len(X)
        for _ in range(epochs):
            mu, (h1, h2) = self.forward_actor(X)
            std = np.exp(np.clip(self.log_std, np.log(0.1), np.log(0.9)))
            var = std ** 2
            diff = U - mu
            lp = -0.5 * np.sum(diff ** 2 / var + 2 * np.log(std) + np.log(2 * np.pi), axis=1)
            ratio = np.exp(np.clip(lp - old, -8, 8))
            clipped = ((A >= 0) & (ratio > 1 + clip)) | ((A < 0) & (ratio < 1 - clip))
            dlp = np.where(clipped, 0.0, -ratio * A) / N
            dmu = dlp[:, None] * diff / var
            dmu += (kl_coef / N) * mu / (0.5 ** 2)   # KL to zero-residual prior
            dW3 = h2.T @ dmu + 1e-4 * self.W3; db3 = dmu.sum(0)
            dz2 = (dmu @ self.W3.T) * (1 - h2 ** 2)
            dW2 = h1.T @ dz2 + 1e-4 * self.W2; db2 = dz2.sum(0)
            dz1 = (dz2 @ self.W2.T) * (1 - h1 ** 2)
            dW1 = X.T @ dz1 + 1e-4 * self.W1; db1 = dz1.sum(0)
            dls = np.sum(dlp[:, None] * (diff ** 2 / var - 1), axis=0) - 0.003
            self._adam({"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3,
                        "b3": db3, "log_std": dls}, lr=lr)


class ExplorePolicy:
    """Wraps a policy; samples stochastically, or forces zero residual."""
    def __init__(self, params, seed, zero=False):
        self.p = ResidualPPO()
        self.p.restore(params)
        self.rng = np.random.default_rng(seed)
        self.zero = zero

    def act(self, obs, rng=None, deterministic=True):
        if self.zero:
            return np.zeros(ACT_DIM), np.zeros(ACT_DIM), 0.0, 0.0
        return self.p.act(obs, rng=self.rng, deterministic=False)


def rollout(arg):
    seed, ep, dr, params, zero, explore_seed = arg
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    layout = drv = None
    for i in range(ep + 1):
        layout = L.simple_layout(rng)
        drv = SK3.sample_dr_v073(dr_rng) if dr else None
        if i < ep:
            sample_dest(rng, "air", layout[2], layout[0])
    cube_xy, tgt, obstacles = layout
    cb = AP.CerebellumV09AirPlace(None, tgt, obstacles, dr=drv,
                                  rng=np.random.default_rng(seed + ep))
    cb.airplace_policy = ExplorePolicy(params, explore_seed, zero=zero)
    try:
        cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
        cb.search_observe()
        cb.grasp_ground(end_pose=G.carry_ready_end_pose(cb._cube()[:2]))
        holding0 = bool(cb._holding() and E.cube_pos()[2] > 0.05)
        dest, dp = sample_dest(rng, "air", obstacles, cube_xy)
        res = cb.carry_ground_air(dest, dp, use_rl=True)
        cube = E.cube_pos()
        err = float(np.linalg.norm(cube - dest) * 100)
        pe = float(res["pitch_err_deg"])
        held_end = bool(cb._holding())
        succ = bool(holding0 and err < 6 and held_end and pe <= 15)
        rec = cb._air_rl_records[0] if cb._air_rl_records else None
        # reward: success bonus + smooth shaping on error margins
        rew = (1.0 if succ else 0.0) - 0.04 * min(err, 15.0) - 0.01 * min(pe, 40.0)
        if res.get("collision_steps", 0) > 0:
            rew -= 0.5
        if holding0 and not held_end:
            rew -= 0.5
        return {"holding0": holding0, "succ": succ, "err": err, "pe": pe, "rew": rew,
                "obs": None if rec is None else rec["obs"],
                "u": None if rec is None else rec["u"],
                "logp": None if rec is None else rec["logp"],
                "delta": None if rec is None else rec["delta"]}
    finally:
        cb.close()


def run_batch(pool, jobs):
    return pool.map(rollout, jobs)


def evaluate(pool, params, seeds, n, zero):
    jobs = []
    for seed, dr in seeds:
        for ep in range(n):
            jobs.append((seed, ep, dr, params, zero, 0))
    out = run_batch(pool, jobs)
    held = [o for o in out if o["holding0"]]
    return {"succ_given_held": float(np.mean([o["succ"] for o in held])) if held else 0.0,
            "e2e": float(np.mean([o["succ"] for o in out])),
            "held": len(held), "n": len(out),
            "mean_rew": float(np.mean([o["rew"] for o in held])) if held else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--val-n", type=int, default=16)
    a = ap.parse_args()
    pol = ResidualPPO()
    log = {"iters": [], "config": vars(a)}
    t0 = time.time()
    train_seeds = [40000, 41000, 42000, 43000]
    val_seeds = [(50000, False), (51000, True)]
    rng = np.random.default_rng(123)
    with Pool(2) as pool:
        v0 = evaluate(pool, pol.state(), val_seeds, a.val_n, zero=True)
        print("val zero", json.dumps(v0), flush=True)
        log["val_zero"] = v0
        best = (v0["succ_given_held"], v0["mean_rew"])
        best_state = pol.state()
        best_iter = 0
        ckpt = os.path.join(HERE, "policy_v09_airplace.npz")
        pol.save(ckpt)  # zero-residual init checkpoint
        obs_bank = []
        for it in range(1, a.iters + 1):
            jobs = []
            for b in range(a.batch):
                seed = train_seeds[(it + b) % len(train_seeds)] + 100 * it
                ep = int(rng.integers(0, 40))
                dr = bool(rng.random() < 0.6)
                jobs.append((seed, ep, dr, pol.state(), False, int(rng.integers(1, 1 << 30))))
            out = run_batch(pool, jobs)
            recs = [o for o in out if o["obs"] is not None and o["u"] is not None and o["holding0"]]
            if len(recs) >= 4:
                obs = np.array([r["obs"] for r in recs])
                obs_bank.append(obs)
                allobs = np.concatenate(obs_bank, axis=0)
                pol.obs_mean = allobs.mean(0)
                pol.obs_std = allobs.std(0) + 1e-3
                pol.update(obs, [r["u"] for r in recs], [r["logp"] for r in recs],
                           [r["rew"] for r in recs])
            vz = evaluate(pool, pol.state(), val_seeds, a.val_n, zero=False)
            deltas = [np.abs(r["delta"]).mean() for r in recs]
            row = {"iter": it, "train_succ": float(np.mean([o["succ"] for o in out if o["holding0"]])) if any(o["holding0"] for o in out) else 0.0,
                   "train_rew": float(np.mean([r["rew"] for r in recs])) if recs else None,
                   "mean_abs_delta": float(np.mean(deltas)) if deltas else None,
                   "val": vz, "wall_s": round(time.time() - t0, 1)}
            log["iters"].append(row)
            print(json.dumps(row), flush=True)
            key = (vz["succ_given_held"], vz["mean_rew"])
            if key > best:
                best = key
                best_state = pol.state()
                best_iter = it
            row["best_iter"] = best_iter
            # checkpoint every update: always the best validated policy so far
            # (starts from zero residual, so the saved policy never regresses below it on validation)
            cur = pol.state()
            pol.restore(best_state)
            pol.save(ckpt)
            pol.restore(cur)
            with open(os.path.join(HERE, "train_log_v09_airplace.json"), "w") as f:
                json.dump(log, f, indent=1)
        pol.restore(best_state)
        pol.save(os.path.join(HERE, "policy_v09_airplace.npz"))
        log["best_val"] = {"succ_given_held": best[0], "mean_rew": best[1]}
        log["best_iter"] = best_iter
        log["total_wall_s"] = round(time.time() - t0, 1)
        with open(os.path.join(HERE, "train_log_v09_airplace.json"), "w") as f:
            json.dump(log, f, indent=1)
        print("DONE", json.dumps(log["best_val"]), flush=True)


if __name__ == "__main__":
    main()
