"""Benben v0.9 Chain Strengthened Residual PPO Trainer (Actor-Critic + GAE + KL).

Exclusive ownership: chain skill pipeline.
Trains dual-phase closed-loop residual policies (grasp + place) end-to-end on
full chain episodes (75% DR, 25% STD) using strictly disjoint training seeds
(>= 30000). Saves best checkpoint to policy_v09_chain.npz.
Respects max_workers=2 for clean CPU sharing.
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
import closed_loop_v09_chain as CL9

HERE = os.path.dirname(os.path.abspath(__file__))


class ActorCriticResidual:
    """Pure-NumPy 2-layer tanh MLP Actor-Critic with bounded tanh residual output."""

    def __init__(self, obs_dim, bounds, hidden=36, init_std=0.35, seed=42):
        self.obs_dim = int(obs_dim)
        self.bounds = np.asarray(bounds, dtype=float)
        self.act_dim = len(self.bounds)
        self.hidden = int(hidden)
        rng = np.random.default_rng(seed)

        # Actor weights (zero-init output layer so iter 0 == exact closed-loop baseline)
        self.W1 = rng.normal(0, np.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / (hidden + hidden)), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = np.zeros((hidden, self.act_dim))
        self.b3 = np.zeros(self.act_dim)
        self.log_std = np.full(self.act_dim, np.log(init_std))

        # Critic weights
        self.VW1 = rng.normal(0, np.sqrt(2.0 / (obs_dim + hidden)), (obs_dim, hidden))
        self.Vb1 = np.zeros(hidden)
        self.VW2 = rng.normal(0, np.sqrt(2.0 / (hidden + 1)), (hidden, 1))
        self.Vb2 = np.zeros(1)

        # Adam state
        self._m = {}
        self._v = {}
        self._t = 0

    def _param_names(self):
        return ["W1", "b1", "W2", "b2", "W3", "b3", "log_std",
                "VW1", "Vb1", "VW2", "Vb2"]

    def get_params(self):
        return {k: getattr(self, k).copy() for k in self._param_names()}

    def load_params(self, d):
        for k in self._param_names():
            if k in d:
                setattr(self, k, np.asarray(d[k], dtype=float).copy())
        return self

    def save_prefixed(self, prefix):
        return {f"{prefix}{k}": getattr(self, k).copy()
                for k in self._param_names()}

    def load_prefixed(self, d, prefix):
        for k in self._param_names():
            pk = f"{prefix}{k}"
            if pk in d:
                setattr(self, k, np.asarray(d[pk], dtype=float).copy())
        return self

    def forward_actor(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        mu = h2 @ self.W3 + self.b3
        return mu, (X, h1, h2)

    def forward_critic(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        vh1 = np.tanh(X @ self.VW1 + self.Vb1)
        val = (vh1 @ self.VW2 + self.Vb2).squeeze(-1)
        return val, (X, vh1)

    def act(self, obs, rng=None, deterministic=True):
        obs = np.clip(np.asarray(obs, dtype=float), -5.0, 5.0)
        mu, _ = self.forward_actor(obs)
        mu = mu[0]
        val, _ = self.forward_critic(obs)
        val = float(val[0])
        std = np.exp(np.clip(self.log_std, np.log(0.06), np.log(0.55)))
        if deterministic or rng is None:
            u = mu.copy()
            logp = 0.0
        else:
            u = mu + std * rng.normal(size=self.act_dim)
            logp = float(-0.5 * np.sum(((u - mu) / std) ** 2
                                       + 2.0 * np.log(std) + np.log(2.0 * np.pi)))
        delta = np.tanh(u) * self.bounds
        return delta, u, logp, val

    def _adam_step(self, grads, lr=2.5e-3, max_grad_norm=1.0):
        self._t += 1
        # Global gradient norm clip
        tot_sq = sum(float(np.sum(g * g)) for g in grads.values())
        scale = min(1.0, max_grad_norm / (np.sqrt(tot_sq) + 1e-8))
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            g = g * scale
            m = self._m.get(k, np.zeros_like(g))
            v = self._v.get(k, np.zeros_like(g))
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            self._m[k] = m
            self._v[k] = v
            mh = m / (1.0 - b1 ** self._t)
            vh = v / (1.0 - b2 ** self._t)
            p = getattr(self, k) - lr * mh / (np.sqrt(vh) + eps)
            if k == "log_std":
                p = np.clip(p, np.log(0.08), np.log(0.50))
            setattr(self, k, p)

    def ppo_update(self, obs_arr, u_arr, old_logp_arr, ret_arr, adv_arr,
                   epochs=6, clip_eps=0.20, kl_coef=0.08, ent_coef=0.004,
                   lr_actor=2.5e-3, lr_critic=5e-3):
        if len(obs_arr) == 0:
            return {"n": 0}
        X = np.clip(np.asarray(obs_arr, dtype=float), -5.0, 5.0)
        U = np.asarray(u_arr, dtype=float)
        old_lp = np.asarray(old_logp_arr, dtype=float)
        R = np.asarray(ret_arr, dtype=float)
        A = np.asarray(adv_arr, dtype=float)
        A = (A - A.mean()) / (A.std() + 1e-6)
        N = len(X)
        clip_fracs = []
        kls = []
        v_losses = []

        for _ in range(epochs):
            # --- Actor forward & PPO clipped surrogate ---
            mu, (Xa, h1, h2) = self.forward_actor(X)
            std = np.exp(np.clip(self.log_std, np.log(0.08), np.log(0.50)))
            var = std ** 2
            diff = U - mu
            lp = -0.5 * np.sum((diff ** 2) / var + 2.0 * np.log(std)
                               + np.log(2.0 * np.pi), axis=1)
            ratio = np.exp(np.clip(lp - old_lp, -8.0, 8.0))
            unclipped = ratio * A
            clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * A
            use_clip = ((A >= 0) & (ratio > 1.0 + clip_eps)) |                        ((A < 0) & (ratio < 1.0 - clip_eps))
            clip_fracs.append(float(np.mean(use_clip)))

            # dL_ppo / d(lp) = -ratio * A where unclipped, else 0
            dlp = np.where(use_clip, 0.0, -ratio * A) / N  # (N,)
            # d(lp)/d(mu) = (U - mu) / var
            dmu = dlp[:, None] * (diff / var)
            # KL to zero-mean prior N(0, 0.35^2): 0.5 * mu^2 / 0.35^2
            dmu += (kl_coef / (N * 0.35 ** 2)) * mu
            # L2 weight decay on W3
            dW3 = h2.T @ dmu + 1e-4 * self.W3
            db3 = np.sum(dmu, axis=0)
            dh2 = dmu @ self.W3.T
            dz2 = dh2 * (1.0 - h2 * h2)
            dW2 = h1.T @ dz2 + 1e-4 * self.W2
            db2 = np.sum(dz2, axis=0)
            dh1 = dz2 @ self.W2.T
            dz1 = dh1 * (1.0 - h1 * h1)
            dW1 = Xa.T @ dz1 + 1e-4 * self.W1
            db1 = np.sum(dz1, axis=0)

            # d(lp)/d(log_std) = (diff^2 / var - 1)
            d_logstd = np.sum(dlp[:, None] * ((diff ** 2) / var - 1.0), axis=0)
            # Entropy bonus: H = sum(log_std + const) -> maximize H => -ent_coef
            d_logstd -= ent_coef

            # --- Critic forward & MSE loss ---
            val, (Xc, vh1) = self.forward_critic(X)
            verr = val - R
            v_losses.append(float(0.5 * np.mean(verr ** 2)))
            dval = (verr / N)[:, None]
            dVW2 = vh1.T @ dval + 1e-4 * self.VW2
            dVb2 = np.sum(dval, axis=0)
            dvh1 = dval @ self.VW2.T
            dvz1 = dvh1 * (1.0 - vh1 * vh1)
            dVW1 = Xc.T @ dvz1 + 1e-4 * self.VW1
            dVb1 = np.sum(dvz1, axis=0)

            # Update actor + critic
            self._adam_step({
                "W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
                "W3": dW3, "b3": db3, "log_std": d_logstd,
            }, lr=lr_actor)
            self._adam_step({
                "VW1": dVW1, "Vb1": dVb1, "VW2": dVW2, "Vb2": dVb2,
            }, lr=lr_critic)
            kls.append(float(0.5 * np.mean(np.sum((mu / 0.35) ** 2, axis=1))))

        return {
            "n": N,
            "clip_frac": float(np.mean(clip_fracs)),
            "kl_prior": float(np.mean(kls)),
            "v_loss": float(np.mean(v_losses)),
            "std_mean": float(np.mean(np.exp(self.log_std))),
            "mu_abs_mean": float(np.mean(np.abs(mu))),
        }


def _rollout_ep(arg):
    layout_seed, dr_mode, dr_seed, ep_seed, g_params, p_params, deterministic = arg
    rng_l = np.random.default_rng(layout_seed)
    c, t, o = L.simple_layout(rng_l)
    dr = SK3.sample_dr_v073(np.random.default_rng(dr_seed)) if dr_mode else None

    gp = ActorCriticResidual(CL9.CHAIN_GRASP_OBS_DIM, CL9.CHAIN_GRASP_BOUNDS)
    pp = ActorCriticResidual(CL9.CHAIN_PLACE_OBS_DIM, CL9.CHAIN_PLACE_BOUNDS)
    if g_params is not None:
        gp.load_params(g_params)
    if p_params is not None:
        pp.load_params(p_params)

    cb = CL9.CerebellumV09Chain(
        models=None, target=t, obstacles=o, dr=dr,
        rng=np.random.default_rng(ep_seed))
    cb.chain_grasp_policy = gp
    cb.chain_place_policy = pp
    cb.residual_rng = np.random.default_rng(ep_seed + 999111)
    cb.residual_deterministic = deterministic

    grasp_outcomes = []
    place_outcomes = []
    try:
        cb.reset(c, rng=np.random.default_rng(ep_seed))
        cb.search_observe()
        end_pose = G.carry_ready_end_pose(cb._cube()[:2])
        first = True
        while True:
            col0 = cb.collision_steps
            n_g0 = len(cb._grasp_rl_records)
            if first:
                g = cb.grasp_ground(end_pose=end_pose)
                first = False
            else:
                g = cb.retry(reason="regrasp", mode="ground", end_pose=end_pose)
            col_g = cb.collision_steps - col0
            grasp_ok = g["status"] == "success" or (
                g.get("holding") and (g.get("cube_z_est") or 0) > 0.08
            )
            if len(cb._grasp_rl_records) > n_g0:
                grasp_outcomes.append({
                    "rec": cb._grasp_rl_records[-1],
                    "ok": bool(grasp_ok),
                    "col": int(col_g),
                })
            if not grasp_ok:
                if cb.attempts >= 3:
                    break
                continue
            col1 = cb.collision_steps
            n_p0 = len(cb._place_rl_records)
            cc = cb.carry_ground_ground(np.array([t[0], t[1], 0.018]), 68.0)
            col_c = cb.collision_steps - col1
            cp_after = E.cube_pos()
            perr_after = float(np.linalg.norm(cp_after[:2] - np.asarray(t)))
            placed_after = bool(perr_after < 0.06 and cp_after[2] < 0.05)
            if len(cb._place_rl_records) > n_p0:
                place_outcomes.append({
                    "rec": cb._place_rl_records[-1],
                    "placed": placed_after,
                    "err_cm": perr_after * 100.0,
                    "slipped": bool(cc.get("slipped")),
                    "col": int(col_c),
                })
            if cc["status"] == "success":
                break
            if cb.attempts >= 3:
                break
        cb.home()
        final = E.cube_pos()
        perr = float(np.linalg.norm(final[:2] - np.asarray(t)))
        placed = bool(perr < 0.06 and final[2] < 0.05)
        collided = bool(cb.collision_steps > 0)

        # Compute dense shaped returns for grasp & place decisions (GAE-style)
        ep_place_rew = (
            3.5 * placed
            + 2.5 * float(np.exp(-(perr * 100.0) / 2.2))
            - 0.12 * min(perr * 100.0, 25.0)
            - 3.0 * collided
            - 0.15 * min(cb.collision_steps, 20)
            - 0.10 * (cb.attempts - 1)
        )

        g_samples = []
        for go in grasp_outcomes:
            r_imm = (1.6 if go["ok"] else -1.2) - 0.15 * min(go["col"], 15)
            u_norm2 = float(np.sum(go["rec"]["u"] ** 2)) if go["rec"]["u"] is not None else 0.0
            ret = r_imm + (0.65 * ep_place_rew if go["ok"] else 0.0) - 0.03 * u_norm2
            g_samples.append({
                "obs": go["rec"]["obs"],
                "u": go["rec"]["u"],
                "logp": go["rec"]["logp"],
                "val": go["rec"]["val"],
                "ret": float(ret),
            })

        p_samples = []
        for po in place_outcomes:
            u_norm2 = float(np.sum(po["rec"]["u"] ** 2)) if po["rec"]["u"] is not None else 0.0
            ret = (
                3.5 * po["placed"]
                + 2.5 * float(np.exp(-po["err_cm"] / 2.2))
                - 0.12 * min(po["err_cm"], 25.0)
                - (1.5 if po["slipped"] else 0.0)
                - 3.0 * (po["col"] > 0)
                - 0.15 * min(po["col"], 20)
                - 0.03 * u_norm2
            )
            p_samples.append({
                "obs": po["rec"]["obs"],
                "u": po["rec"]["u"],
                "logp": po["rec"]["logp"],
                "val": po["rec"]["val"],
                "ret": float(ret),
            })

        return {
            "dr": dr_mode,
            "lifted": bool(cb.lifted),
            "placed": placed,
            "collided": collided,
            "err_cm": float(perr * 100.0),
            "attempts": int(cb.attempts),
            "ep_rew": float(ep_place_rew),
            "g_samples": g_samples,
            "p_samples": p_samples,
        }
    finally:
        cb.close()


def save_checkpoint(path, gp, pp):
    data = {}
    data.update(gp.save_prefixed("grasp_"))
    data.update(pp.save_prefixed("place_"))
    np.savez(path, **data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-n", type=int, default=12)
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "policy_v09_chain.npz"))
    ap.add_argument("--log", type=str, default=os.path.join(HERE, "train_log_v09_chain.json"))
    args = ap.parse_args()

    gp = ActorCriticResidual(CL9.CHAIN_GRASP_OBS_DIM, CL9.CHAIN_GRASP_BOUNDS, hidden=36, init_std=0.28, seed=101)
    pp = ActorCriticResidual(CL9.CHAIN_PLACE_OBS_DIM, CL9.CHAIN_PLACE_BOUNDS, hidden=48, init_std=0.28, seed=202)

    t_start = time.time()
    best_val_score = -1e9
    history = []

    with Pool(2) as pool:
        # Evaluate iter 0 (baseline) on disjoint validation set (seed 55555, DR)
        def run_val():
            v_args = [
                (55555 + i, True, 65555 + i, 75555 + i,
                 gp.get_params(), pp.get_params(), True)
                for i in range(args.val_n)
            ]
            v_rows = pool.map(_rollout_ep, v_args)
            v_place = float(np.mean([r["placed"] for r in v_rows]))
            v_lift = float(np.mean([r["lifted"] for r in v_rows]))
            v_col = float(np.mean([r["collided"] for r in v_rows]))
            v_err = float(np.mean([r["err_cm"] for r in v_rows]))
            # Composite score: high place, low err, zero collision
            score = 100.0 * v_place + 20.0 * v_lift - 3.0 * v_err - 50.0 * v_col
            return {"lift": v_lift, "place": v_place, "col": v_col,
                    "err_cm": v_err, "score": score}

        val0 = run_val()
        best_val_score = val0["score"]
        save_checkpoint(args.out, gp, pp)
        print(f"[iter 0 VAL-DR n={args.val_n}] lift={val0['lift']*100:.1f}% "
              f"place={val0['place']*100:.1f}% col={val0['col']*100:.1f}% "
              f"err={val0['err_cm']:.2f}cm score={val0['score']:.1f}", flush=True)

        for it in range(1, args.iters + 1):
            t_it = time.time()
            # 75% DR, 25% STD on strictly disjoint training seeds (>= 30000)
            b_args = []
            for k in range(args.batch):
                dr_mode = (k % 4 != 0)
                lseed = 30000 + it * 200 + k
                dseed = 40000 + it * 200 + k
                eseed = 80000 + it * 200 + k
                b_args.append((lseed, dr_mode, dseed, eseed,
                               gp.get_params(), pp.get_params(), False))
            rows = pool.map(_rollout_ep, b_args)

            # Gather grasp & place transitions
            g_all = [s for r in rows for s in r["g_samples"]]
            p_all = [s for r in rows for s in r["p_samples"]]

            g_stat = gp.ppo_update(
                [s["obs"] for s in g_all],
                [s["u"] for s in g_all],
                [s["logp"] for s in g_all],
                [s["ret"] for s in g_all],
                [s["ret"] - s["val"] for s in g_all],
                epochs=5, lr_actor=1.2e-3, lr_critic=4e-3,
            )
            p_stat = pp.ppo_update(
                [s["obs"] for s in p_all],
                [s["u"] for s in p_all],
                [s["logp"] for s in p_all],
                [s["ret"] for s in p_all],
                [s["ret"] - s["val"] for s in p_all],
                epochs=5, lr_actor=1.2e-3, lr_critic=4e-3,
            )

            tr_lift = float(np.mean([r["lifted"] for r in rows]))
            tr_place = float(np.mean([r["placed"] for r in rows]))
            tr_col = float(np.mean([r["collided"] for r in rows]))
            tr_err = float(np.mean([r["err_cm"] for r in rows]))
            tr_rew = float(np.mean([r["ep_rew"] for r in rows]))

            rec = {
                "iter": it,
                "wall_s": round(time.time() - t_it, 1),
                "train_lift": tr_lift,
                "train_place": tr_place,
                "train_col": tr_col,
                "train_err_cm": tr_err,
                "train_rew": tr_rew,
                "grasp_ppo": g_stat,
                "place_ppo": p_stat,
            }

            # Validate every 2 iterations (and final iter)
            if it % 2 == 0 or it == args.iters:
                val = run_val()
                rec["val_dr"] = val
                improved = val["score"] >= best_val_score
                if improved:
                    best_val_score = val["score"]
                    save_checkpoint(args.out, gp, pp)
                print(f"[iter {it:2d}/{args.iters}] train: lift={tr_lift*100:.0f}% "
                      f"place={tr_place*100:.0f}% err={tr_err:.2f}cm rew={tr_rew:.2f} | "
                      f"VAL-DR: lift={val['lift']*100:.1f}% place={val['place']*100:.1f}% "
                      f"col={val['col']*100:.1f}% err={val['err_cm']:.2f}cm "
                      f"score={val['score']:.1f}{' *BEST*' if improved else ''} ({rec['wall_s']}s)",
                      flush=True)
            else:
                print(f"[iter {it:2d}/{args.iters}] train: lift={tr_lift*100:.0f}% "
                      f"place={tr_place*100:.0f}% col={tr_col*100:.0f}% "
                      f"err={tr_err:.2f}cm rew={tr_rew:.2f} "
                      f"g_kl={g_stat.get('kl_prior',0):.3f} p_kl={p_stat.get('kl_prior',0):.3f} "
                      f"({rec['wall_s']}s)", flush=True)

            history.append(rec)
            with open(args.log, "w") as f:
                json.dump({"total_wall_s": round(time.time() - t_start, 1),
                           "best_val_score": best_val_score,
                           "val0": val0,
                           "history": history}, f, indent=2)

    print(f"TRAINING DONE in {time.time() - t_start:.1f}s. Best val score={best_val_score:.1f}", flush=True)


if __name__ == "__main__":
    main()
