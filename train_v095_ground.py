"""笨笨 v0.95 地面抓取多阶段闭环 Actor-Critic PPO 训练（ground 专属）。

特性：
- 严格遵循多核协调：max_workers=2。
- 训练规格与全部评估种子完全隔离（训练 seed>=50000；std=31000，realistic=21000，
  held-out=81000/91000）。
- 每集产生 3-7 个闭环阶段决策（hover_refine / descend / close_lift / move_end
  含重试），用 GAE (gamma=0.98, lam=0.95) 计算优势，Actor-Critic PPO 更新，
  定期在验证集选优并保存最优权重到 policy_v095_ground.npz。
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
from closed_loop_v095_ground import (
    ClosedLoopGroundV09,
    ClosedLoopActorCriticPPO,
    GROUND_CL_OBS_DIM,
    GROUND_CL_ACT_DIM,
    GROUND_CL_BOUNDS,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def _policy_from(params):
    if params is None:
        return None
    p = ClosedLoopActorCriticPPO(
        obs_dim=GROUND_CL_OBS_DIM, act_dim=GROUND_CL_ACT_DIM,
        bounds=GROUND_CL_BOUNDS)
    return p.load(params)


def run_ground_v095_ep(arg):
    ep, spec, params, seed, deterministic = arg
    cb = ClosedLoopGroundV09(
        spec["target"], spec["obstacles"], dr=spec["dr"],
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
        traj = []
        for idx, item in enumerate(cb._rl_traj):
            sr = float(item["step_rew"])
            if idx == len(cb._rl_traj) - 1:
                sr += rew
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
            "success": bool(r["holding_true"] and r["end_err_true_m"] < 0.06),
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
    return (np.array(obs_l, dtype=float), np.array(u_l, dtype=float),
            np.array(logp_l, dtype=float), np.array(adv_l, dtype=float),
            np.array(ret_l, dtype=float), np.array(delta_l, dtype=float))


def train(iters=14, batch=32, val_n=24, seed0=50000):
    t_start = time.time()
    policy = ClosedLoopActorCriticPPO(
        obs_dim=GROUND_CL_OBS_DIM, act_dim=GROUND_CL_ACT_DIM,
        bounds=GROUND_CL_BOUNDS, hidden=64, sigma0=0.35, seed=2026)
    adam_state = None
    upd_rng = np.random.default_rng(202609)

    # 固定验证集（std+realistic 混合，与所有评估集种子隔离）
    val_specs = ground_specs(val_n, 69000)
    best_val_score = -1e9
    best_params = policy.params()
    log = {"skill": "ground_v095", "iters": [], "val": []}

    with Pool(2) as pool:
        # Iter -1: 零残差验证基线
        v0_rows = pool.map(run_ground_v095_ep, [
            (ep, s, None, 69000, True) for ep, s in enumerate(val_specs)])
        v0_rew = float(np.mean([r["reward"] for r in v0_rows]))
        v0_succ = float(np.mean([r["success"] for r in v0_rows]))
        v0_hold = float(np.mean([r["holding"] for r in v0_rows]))
        best_val_score = v0_rew + 0.5 * v0_succ
        print(f"[val init] zero-res rew={v0_rew:.3f} hold={v0_hold:.3f} succ={v0_succ:.3f}", flush=True)
        log["val"].append({"iter": -1, "rew": v0_rew, "hold": v0_hold, "succ": v0_succ})

        for it in range(iters):
            seed = seed0 + it * 1000
            specs = ground_specs(batch, seed)
            params = policy.params()
            rows = pool.map(run_ground_v095_ep, [
                (ep, s, params, seed, False) for ep, s in enumerate(specs)])

            obs, u, old_logp, adv, ret, deltas = compute_gae(rows)
            if it == 0:
                policy.update_obs_stats(obs, blend=1.0)
            else:
                policy.update_obs_stats(obs, blend=0.15)

            frac = 1.0 - it / max(iters, 1)
            lr_a = 2.5e-3 * (0.25 + 0.75 * frac)
            lr_c = 5.0e-3 * (0.25 + 0.75 * frac)
            info, adam_state = policy.update(
                obs, u, adv, ret, old_logp,
                lr_actor=lr_a, lr_critic=lr_c, epochs=6, minibatch=48,
                clip=0.2, beta_kl=0.025, ent_coef=0.004 * frac,
                sigma_prior=0.38, adam_state=adam_state, rng=upd_rng)

            rew_m = float(np.mean([r["reward"] for r in rows]))
            hold_m = float(np.mean([r["holding"] for r in rows]))
            succ_m = float(np.mean([r["success"] for r in rows]))
            err_m = float(np.mean([r["err_cm"] for r in rows]))
            col_m = float(np.mean([r["collision_steps"] for r in rows]))
            rec = {
                "iter": it, "n_transitions": int(len(obs)),
                "reward_mean": rew_m, "holding_rate": hold_m,
                "success_rate": succ_m, "err_cm_mean": err_m,
                "collision_steps_mean": col_m,
                "delta_abs_mean": [float(v) for v in np.mean(np.abs(deltas), axis=0)],
                **info,
            }
            log["iters"].append(rec)
            print(f"[it {it:02d}] n={len(obs):3d} rew={rew_m:.3f} hold={hold_m:.3f} "
                  f"succ={succ_m:.3f} err={err_m:.1f}cm col={col_m:.1f} "
                  f"vloss={info['v_loss']:.3f} kl={info['kl_to_prior']:.3f} "
                  f"std={info['std_mean']:.3f}", flush=True)

            # 每 3 轮及末轮做确定性验证选优
            if (it + 1) % 3 == 0 or it == iters - 1:
                v_params = policy.params()
                v_rows = pool.map(run_ground_v095_ep, [
                    (ep, s, v_params, 69000, True) for ep, s in enumerate(val_specs)])
                v_rew = float(np.mean([r["reward"] for r in v_rows]))
                v_succ = float(np.mean([r["success"] for r in v_rows]))
                v_hold = float(np.mean([r["holding"] for r in v_rows]))
                score = v_rew + 0.5 * v_succ
                log["val"].append({"iter": it, "rew": v_rew, "hold": v_hold, "succ": v_succ})
                print(f"  [val it {it:02d}] rew={v_rew:.3f} hold={v_hold:.3f} succ={v_succ:.3f} "
                      f"(best={best_val_score:.3f})", flush=True)
                if score >= best_val_score:
                    best_val_score = score
                    best_params = v_params
                    policy.save(os.path.join(HERE, "policy_v095_ground.npz"))

    # 确保最优权重落盘
    best_pol = _policy_from(best_params)
    best_pol.save(os.path.join(HERE, "policy_v095_ground.npz"))
    log["wall_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(HERE, "train_log_v095_ground.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"Training done in {log['wall_s']}s. Saved policy_v095_ground.npz", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--batch", type=int, default=28)
    ap.add_argument("--val_n", type=int, default=24)
    args = ap.parse_args()
    train(iters=args.iters, batch=args.batch, val_n=args.val_n)
