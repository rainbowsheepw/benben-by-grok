"""笨笨 v0.8 残差 RL 训练/评估（episodic KL-PPO，骨干冻结）。

用法（在 benben 目录，venv python）:
  python train_v08.py air    [--iters 12 --batch 64]
  python train_v08.py ground [--iters 12 --batch 48]
  BENBEN_SCENE=scene_v08.xml python train_v08.py irreg
  python train_v08.py eval_air|eval_ground|eval_chain
  BENBEN_SCENE=scene_v08.xml python train_v08.py eval_irreg

训练规格种子与评估种子不重叠（air 评估 seed8000 同
v0.7.9 协议；训练 seed>=20000）。奖励设计见各 reward_*
函数与 residual_rl_v08.py 头注（防 reward hacking）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = None


def _init_worker():
    global MODELS
    import skills_v07 as SK
    MODELS = SK.load_skill_models(
        os.path.join(HERE, "skill_models_v0.7.3_selected.pkl"))


# ------------------------------------------------------------ 规格
def air_specs(n, seed, dr_mix=True):
    import grasp_v07 as G
    import skills_v073 as SK3
    import layout_simple as L
    rng = np.random.default_rng(seed)
    dr_rng = np.random.default_rng(seed + 999)
    specs = []
    for ep in range(n):
        _, tgt, obs = L.simple_layout(rng)
        ac = G.sample_air_cube(rng)
        dr = SK3.sample_dr_v073(dr_rng) \
            if (dr_mix and ep % 2 == 1) else None
        specs.append((tgt, obs, ac, dr))
    return specs


def ground_specs(n, seed):
    import grasp_v07 as G
    import skills_v073 as SK3
    import layout_simple as L
    rng = np.random.default_rng(seed)
    specs = []
    for ep in range(n):
        cube_xy, tgt, obs = L.simple_layout(rng)
        realistic = ep % 2 == 1
        half, yaw = 0.018, 0.0
        if realistic:
            if ep % 6 == 5:
                th = rng.uniform(-0.7, 0.7)
                cube_xy = np.array([0.37 * np.cos(th),
                                    0.37 * np.sin(th)])
            half = float(rng.uniform(0.014, 0.022))
            yaw = float(rng.uniform(-np.pi, np.pi))
        specs.append({
            "cube_xy": cube_xy, "target": tgt, "obstacles": obs,
            "end_pose": G.sample_end_pose(rng),
            "dr": SK3.sample_dr_v073(rng) if realistic else None,
            "half": half, "yaw": yaw, "realistic": realistic})
    return specs


def irreg_specs(n, seed):
    import shape_perception_v0710 as SP
    rng = np.random.default_rng(seed)
    fams = ["bar", "L", "T", "dumbbell", "cube"]
    specs = []
    for ep in range(n):
        if ep % 3 == 2:  # 随机组合体：2-3 个矩形并集
            rects = []
            for _ in range(int(rng.integers(2, 4))):
                rects.append((float(rng.uniform(-0.02, 0.02)),
                              float(rng.uniform(-0.02, 0.02)),
                              float(rng.uniform(0.018, 0.055)),
                              float(rng.uniform(0.016, 0.040))))
            fam, height = "random_union", float(
                rng.uniform(0.020, 0.032))
        else:
            fam = fams[ep % len(fams)]
            rects0, height, _ = SP.FAMILIES[fam]
            scale = float(rng.uniform(0.85, 1.15))
            rects = [(cx * scale, cy * scale, sx * scale,
                      sy * scale) for cx, cy, sx, sy in rects0]
            height = height * scale
        r = rng.uniform(0.22, 0.34)
        th = rng.uniform(-0.7, 0.7)
        specs.append({
            "family": fam, "rects": rects, "height": float(height),
            "center": np.array([r * np.cos(th), r * np.sin(th)]),
            "yaw": float(rng.uniform(-np.pi, np.pi))})
    return specs


# ------------------------------------------------------------ 奖励
def reward_air(r):
    """持物/成功主项；座位 shaping 有界且仅持物时给分；
    手部接触/穿透/终点误差惩罚。"""
    holding = bool(r.get("holding"))
    seat = float(np.clip(r.get("seat_depth_cm") or 0, 0, 3))
    rew = 2.0 * holding + 1.0 * (r["status"] == "success")
    if holding:
        rew += 0.3 * seat / 3.0
    rew -= 0.3 * bool(r.get("hand_contact"))  # v1 用 1.5 过重: 策略避手牺牲持物(46/36%<50/40), v2 降权
    rew -= 0.005 * min(float(r.get("max_penetration_mm") or 0), 25)
    rew -= 0.5 * min(float(r["end_err_est_m"]) * 100, 20) / 20
    return float(rew)


def reward_ground(r, collision_steps):
    holding = bool(r.get("holding_true"))
    err_cm = float(r["end_err_true_m"]) * 100
    rew = 2.0 * holding + 1.0 * (holding and err_cm < 6)
    rew -= 0.5 * min(err_cm, 30) / 30
    rew -= 0.02 * min(collision_steps, 25)
    return float(rew)


def reward_irreg(r):
    rew = 2.0 * bool(r["holding"]) \
        + 0.3 * min(float(r["obj_z_cm"]), 18) / 18
    rew -= 0.02 * min(int(r["collision_steps"]), 25)
    return float(rew)


# ------------------------------------------------------------ rollout
def _policy_from(params, obs_dim, bounds):
    from residual_rl_v08 import ResidualPolicy
    p = ResidualPolicy(obs_dim, len(bounds), bounds)
    if params is not None:
        p.load(params)
    return p


def run_air_ep(arg):
    ep, spec, params, seed, deterministic, fixed = arg
    import grasp_v07 as G
    import skills_v08 as SK8
    tgt, obs, ac, dr = spec
    cb = SK8.CerebellumV08(MODELS, tgt, obs, dr=dr,
                           rng=np.random.default_rng(seed + ep))
    cb.residual_air_policy = _policy_from(
        params, SK8.AIR_OBS_DIM, SK8.AIR_BOUNDS) \
        if params is not None else None
    cb.residual_rng = np.random.default_rng(seed + 777000 + ep)
    cb.residual_deterministic = deterministic
    cb.residual_fixed = fixed
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(seed + ep))
        r = cb.grasp_air(
            end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
            air_cube=ac)
        info = cb._air_residual_info or {}
        return {"ep": ep, "dr": dr is not None,
                "holding": bool(r.get("holding")),
                "success": r["status"] == "success",
                "hand_contact": bool(r.get("hand_contact")),
                "pen_mm": float(r.get("max_penetration_mm") or 0),
                "seat_depth_cm": r.get("seat_depth_cm"),
                "err_cm": float(r["end_err_est_m"]) * 100,
                "reward": reward_air(r),
                "obs": None if info.get("obs") is None
                else info["obs"].tolist(),
                "u": None if info.get("u") is None
                else info["u"].tolist(),
                "logp": info.get("logp"),
                "delta": None if info.get("delta") is None
                else info["delta"].tolist()}
    finally:
        cb.close()


def run_ground_ep(arg):
    ep, spec, params, seed, deterministic, fixed = arg
    import mujoco
    import expert_grasp as E
    import skills_v08 as SK8
    from train_v073 import set_cube_half
    cb = SK8.CerebellumV08(MODELS, spec["target"],
                           spec["obstacles"], dr=spec["dr"],
                           rng=np.random.default_rng(seed + ep))
    cb.residual_ground_policy = _policy_from(
        params, SK8.GROUND_OBS_DIM, SK8.GROUND_BOUNDS) \
        if params is not None else None
    cb.residual_rng = np.random.default_rng(seed + 777000 + ep)
    cb.residual_deterministic = deterministic
    cb.residual_fixed = fixed
    try:
        cb.reset(spec["cube_xy"],
                 rng=np.random.default_rng(seed + ep))
        if spec["realistic"]:
            set_cube_half(spec["half"])
            E.DATA.qpos[6:9] = [spec["cube_xy"][0],
                                spec["cube_xy"][1], spec["half"]]
            yaw = spec["yaw"]
            E.DATA.qpos[9:13] = [np.cos(yaw / 2), 0, 0,
                                 np.sin(yaw / 2)]
            mujoco.mj_forward(E.MODEL, E.DATA)
        cb.search_observe()
        col0 = cb.collision_steps
        r = cb.grasp_ground(end_pose=spec["end_pose"])
        info = cb._ground_residual_info or {}
        return {"ep": ep, "realistic": spec["realistic"],
                "holding": bool(r.get("holding_true")),
                "success": bool(r.get("holding_true")
                                and r["end_err_true_m"] < 0.06),
                "err_cm": float(r["end_err_true_m"]) * 100,
                "collision_steps": int(cb.collision_steps - col0),
                "reward": reward_ground(
                    r, cb.collision_steps - col0),
                "obs": info["obs"].tolist(),
                "u": None if info.get("u") is None
                else info["u"].tolist(),
                "logp": info.get("logp"),
                "delta": info["delta"].tolist()}
    finally:
        cb.close()
        set_cube_half(0.018)


def _irreg_mask(spec, rng):
    """随机组合体/族足迹 -> 合成 mask（同 v0.7.10 管线：
    足迹点云三层投影 splat + 2% dropout + 椒盐噪声）。"""
    import shape_perception_v0710 as SP
    import wrist_stereo_v078 as ST8
    g = np.arange(-0.07, 0.0701, 0.0015)
    xx, yy = np.meshgrid(g, g)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    inside = np.zeros(len(pts), bool)
    for cx, cy, sx, sy in spec["rects"]:
        inside |= (np.abs(pts[:, 0] - cx) <= sx / 2) & \
                  (np.abs(pts[:, 1] - cy) <= sy / 2)
    local = pts[inside]
    xy = local @ SP._rot(spec["yaw"]).T + spec["center"]
    h = spec["height"]
    pts3 = np.vstack([np.column_stack(
        [xy, np.full(len(xy), z)])
        for z in (h, h * 0.55, 0.002)])
    (cam, Rc), _ = ST8.stereo_poses()
    pc = (pts3 - cam) @ Rc
    pc = pc[pc[:, 0] > 0.03]
    u = np.round(SP.RES / 2 + SP.F_PX * pc[:, 1] / pc[:, 0]).astype(int)
    v = np.round(SP.RES / 2 + SP.F_PX * pc[:, 2] / pc[:, 0]).astype(int)
    mask = np.zeros((SP.RES, SP.RES), bool)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = u + du, v + dv
            inb = (uu >= 0) & (uu < SP.RES) & (vv >= 0) & (vv < SP.RES)
            mask[vv[inb], uu[inb]] = True
    mask &= rng.random(mask.shape) >= 0.02
    return mask, cam, Rc


def run_irreg_ep(arg):
    ep, spec, params, seed, deterministic, fixed, candidate = arg
    import mujoco
    import expert_grasp as E
    import skills_v08 as SK8
    import shape_perception_v0710 as SP
    rng = np.random.default_rng(seed + ep)
    cb = SK8.CerebellumV08Irreg(
        MODELS, np.array([0.28, -0.16]), [], rng=rng)
    cb.residual_irreg_policy = _policy_from(
        params, SK8.IRREG_OBS_DIM, SK8.IRREG_BOUNDS) \
        if params is not None else None
    cb.residual_rng = np.random.default_rng(seed + 777000 + ep)
    cb.residual_deterministic = deterministic
    cb.residual_fixed = fixed
    try:
        cb.reset(spec["center"], rng=rng)
        SK8.set_irregular_mode(spec["rects"], spec["height"])
        E.DATA.qpos[6:9] = [spec["center"][0], spec["center"][1],
                            spec["height"] / 2]
        yaw = spec["yaw"]
        E.DATA.qpos[9:13] = [np.cos(yaw / 2), 0, 0,
                             np.sin(yaw / 2)]
        mujoco.mj_forward(E.MODEL, E.DATA)
        SP.set_scan_pose(spec["center"])
        cb.q_des = E.DATA.qpos[:6].copy()
        mask, cam, Rc = _irreg_mask(spec, rng)
        est = SP.estimate_shape(mask, cam, Rc)
        if est is None:
            return {"ep": ep, "family": spec["family"],
                    "holding": False, "reward": -0.5,
                    "collision_steps": 0, "obj_z_cm": 0.0,
                    "obs": None, "u": None, "logp": None,
                    "delta": None}
        r = cb.grasp_irregular(est, spec["height"],
                               use_candidate=candidate)
        info = cb._irreg_residual_info or {}
        return {"ep": ep, "family": spec["family"],
                "holding": bool(r["holding"]),
                "obj_z_cm": float(r["obj_z_cm"]),
                "collision_steps": int(r["collision_steps"]),
                "reward": reward_irreg(r),
                "obs": info["obs"].tolist(),
                "u": None if info.get("u") is None
                else info["u"].tolist(),
                "logp": info.get("logp"),
                "delta": info["delta"].tolist()}
    finally:
        cb.close()


# ------------------------------------------------------------ 训练
def train(skill, iters, batch, lr=3e-3, beta_kl=0.05):
    import skills_v08 as SK8
    from residual_rl_v08 import ResidualPolicy
    cfg = {"air": (SK8.AIR_OBS_DIM, SK8.AIR_BOUNDS, run_air_ep),
           "ground": (SK8.GROUND_OBS_DIM, SK8.GROUND_BOUNDS,
                      run_ground_ep),
           "irreg": (SK8.IRREG_OBS_DIM, SK8.IRREG_BOUNDS,
                     run_irreg_ep)}[skill]
    obs_dim, bounds, runner = cfg
    policy = ResidualPolicy(obs_dim, len(bounds), bounds, seed=8)
    # 观测归一化统计：先采一小批零残差 obs
    adam = None
    log = {"skill": skill, "iters": [], "batch": batch,
           "lr": lr, "beta_kl": beta_kl}
    t_start = time.time()
    total_eps = 0
    with Pool(2, initializer=_init_worker) as pool:
        for it in range(iters):
            seed = 20000 + it * 1000
            if skill == "air":
                specs = air_specs(batch, seed)
                args = [(ep, s, policy.params(), seed, False, None)
                        for ep, s in enumerate(specs)]
            elif skill == "ground":
                specs = ground_specs(batch, seed)
                args = [(ep, s, policy.params(), seed, False, None)
                        for ep, s in enumerate(specs)]
            else:
                specs = irreg_specs(batch, seed)
                args = [(ep, s, policy.params(), seed, False, None,
                         True) for ep, s in enumerate(specs)]
            rows = pool.map(runner, args)
            total_eps += len(rows)
            rows = [r for r in rows if r["obs"] is not None
                    and r["u"] is not None]
            obs = np.array([r["obs"] for r in rows])
            if it == 0:
                policy.set_obs_stats(obs)
            rew = np.array([r["reward"] for r in rows])
            adv = (rew - rew.mean()) / (rew.std() + 1e-6)
            info, adam = policy.update(
                obs, np.array([r["u"] for r in rows]), adv,
                np.array([r["logp"] for r in rows]),
                lr=lr, beta_kl=beta_kl, adam_state=adam)
            rec = {"iter": it, "reward_mean": float(rew.mean()),
                   "holding_rate": float(np.mean(
                       [r["holding"] for r in rows])),
                   "delta_abs_mean": np.mean(
                       np.abs([r["delta"] for r in rows]),
                       axis=0).tolist(),
                   **info}
            log["iters"].append(rec)
            print(skill, "iter", it, "rew", round(rew.mean(), 3),
                  "held", round(rec["holding_rate"], 3),
                  "kl", round(info["kl_to_prior"], 4),
                  "clip", round(info["clip_frac"], 3),
                  flush=True)
            np.savez(os.path.join(
                HERE, f"residual_policy_v08_{skill}.npz"),
                **policy.params())
            log["total_episodes"] = total_eps
            log["wall_s"] = round(time.time() - t_start, 1)
            json.dump(log, open(os.path.join(
                HERE, f"train_log_v08_{skill}.json"), "w"),
                ensure_ascii=False, indent=2)
    print("DONE", skill, "eps", total_eps, "wall",
          log["wall_s"], flush=True)
    return log


def load_policy(skill):
    import skills_v08 as SK8
    from residual_rl_v08 import ResidualPolicy
    cfg = {"air": (SK8.AIR_OBS_DIM, SK8.AIR_BOUNDS),
           "ground": (SK8.GROUND_OBS_DIM, SK8.GROUND_BOUNDS),
           "irreg": (SK8.IRREG_OBS_DIM, SK8.IRREG_BOUNDS)}[skill]
    p = ResidualPolicy(cfg[0], len(cfg[1]), cfg[1])
    d = np.load(os.path.join(
        HERE, f"residual_policy_v08_{skill}.npz"))
    return p.load({k: d[k] for k in d.files})


# ------------------------------------------------------------ 评估
def agg(rows, keys=("holding", "success")):
    out = {"n": len(rows)}
    for k in keys:
        if k in rows[0]:
            out[k + "_rate"] = float(np.mean([r[k] for r in rows]))
    out["reward_mean"] = float(np.mean([r["reward"] for r in rows]))
    return out


def eval_air(residual_only=False, tag="v08_air"):
    from scan_air_v076 import make_specs, SEED
    policy = load_policy("air")
    out = {}
    with Pool(2, initializer=_init_worker) as pool:
        for dr in (False, True):
            specs = make_specs(50, dr=dr)
            variants = ([("residual", policy.params(), None)]
                        if residual_only else [
                    ("zero", None, None),
                    ("residual", policy.params(), None),
                    ] + ([] if dr else [
                    ("fixed_max_dz", None,
                     {"grasp_air": [0, 0.012, 0, 0, 0]}),
                    ("fixed_min_dz", None,
                     {"grasp_air": [0, -0.012, 0, 0, 0]})]))
            for name, params, fixed in variants:
                use = specs[:25] if fixed else specs
                args = [(ep, s, params, SEED, True, fixed)
                        for ep, s in enumerate(use)]
                rows = pool.map(run_air_ep, args)
                a = agg(rows)
                a["hand_contact_rate"] = float(np.mean(
                    [r["hand_contact"] for r in rows]))
                a["pen_mm_mean"] = float(np.mean(
                    [r["pen_mm"] for r in rows]))
                held = [r for r in rows if r["holding"]]
                a["seat_depth_cm_held"] = float(np.mean(
                    [r["seat_depth_cm"] for r in held])) if held \
                    else None
                a["delta_abs_mean"] = np.mean(np.abs(
                    [r["delta"] or [0] * 5 for r in rows]),
                    axis=0).tolist()
                out[f"{name}_{'dr' if dr else 'std'}"] = a
                print("air", name, "dr" if dr else "std", a,
                      flush=True)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts", tag + ".json"), "w"),
        ensure_ascii=False, indent=2)
    return out


def eval_ground():
    policy = load_policy("ground")
    out = {}
    with Pool(2, initializer=_init_worker) as pool:
        # 随机结束位姿标准 n=50（seed31000）+ 现实 n=40
        # （seed21000 协议：make ground_specs 偶/奇混合，
        # 这里单独构造两组）
        specs_std = ground_specs(100, 31000)
        specs_std = [s for s in specs_std
                     if not s["realistic"]][:50]
        specs_real = ground_specs(80, 21000)
        specs_real = [s for s in specs_real
                      if s["realistic"]][:40]
        for name, specs, seed in [("std", specs_std, 31000),
                                  ("realistic", specs_real, 21000)]:
            for variant, params in [("zero", None),
                                    ("residual", policy.params())]:
                args = [(ep, s, params, seed, True, None)
                        for ep, s in enumerate(specs)]
                rows = pool.map(run_ground_ep, args)
                a = agg(rows)
                a["err_cm_mean"] = float(np.mean(
                    [r["err_cm"] for r in rows]))
                a["collision_steps_mean"] = float(np.mean(
                    [r["collision_steps"] for r in rows]))
                out[f"{variant}_{name}"] = a
                print("ground", variant, name, a, flush=True)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts", "v08_ground.json"), "w"),
        ensure_ascii=False, indent=2)
    return out


def eval_irreg():
    policy = load_policy("irreg")
    specs = irreg_specs(60, 41000)
    out = {}
    with Pool(2, initializer=_init_worker) as pool:
        for name, params, candidate in [
                ("centroid_baseline", None, False),
                ("candidate_zero", None, True),
                ("candidate_residual", policy.params(), True)]:
            args = [(ep, s, params, 41000, True, None, candidate)
                    for ep, s in enumerate(specs)]
            rows = pool.map(run_irreg_ep, args)
            a = agg(rows, keys=("holding",))
            a["collision_steps_mean"] = float(np.mean(
                [r["collision_steps"] for r in rows]))
            fams = {}
            for r in rows:
                fams.setdefault(r["family"], []).append(r["holding"])
            a["by_family"] = {k: {"n": len(v),
                                  "held_rate": float(np.mean(v))}
                              for k, v in fams.items()}
            out[name] = a
            print("irreg", name, a, flush=True)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts", "v08_irreg.json"), "w"),
        ensure_ascii=False, indent=2)
    return out


def eval_chain():
    """组合链 seed999/50 标准+DR，残差版 vs 零残差同脚本。"""
    import subprocess
    # 复用 eval_chain_v079 协议但换 CerebellumV08：这里直接
    # 内联同协议（search->grasp_ground->carry_ground_ground
    # ->home），残差只作用 grasp_ground。
    out = {}
    for variant in ("residual",):
        for dr in (False, True):
            rows = _chain_rows(variant, dr)
            out[f"{variant}_{'dr' if dr else 'std'}"] = {
                "n": 50,
                "lift_rate": float(np.mean(
                    [r["lifted"] for r in rows])),
                "place_rate": float(np.mean(
                    [r["placed"] for r in rows])),
                "collision_rate": float(np.mean(
                    [r["collided"] for r in rows])),
                "mean_place_err_cm": float(np.mean(
                    [r["place_err_cm"] for r in rows]))}
            print("chain", variant, dr, out[
                f"{variant}_{'dr' if dr else 'std'}"], flush=True)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts", "v08_chain.json"), "w"),
        ensure_ascii=False, indent=2)
    return out


def _chain_ep(arg):
    ep, layout, drspec, params = arg
    import expert_grasp as E
    import grasp_v07 as G
    import skills_v08 as SK8
    c, t, o = layout
    dr = drspec
    cb = SK8.CerebellumV08(MODELS, t, o, dr=dr,
                           rng=np.random.default_rng(
                               (6000 if dr else 5000) + ep))
    if params is not None:
        cb.residual_ground_policy = _policy_from(
            params, SK8.GROUND_OBS_DIM, SK8.GROUND_BOUNDS)
        cb.residual_deterministic = True
    try:
        cb.reset(c, rng=np.random.default_rng(
            (6000 if dr else 5000) + ep))
        cb.search_observe()
        end_pose = G.carry_ready_end_pose(cb._cube()[:2])
        placed, first = False, True
        while True:
            if first:
                g = cb.grasp_ground(end_pose=end_pose)
                first = False
            else:
                g = cb.retry(reason="regrasp", mode="ground",
                             end_pose=end_pose)
            grasp_ok = g["status"] == "success" or (
                g.get("holding")
                and (g.get("cube_z_est") or 0) > 0.08)
            if not grasp_ok:
                if cb.attempts >= 3:
                    break
                continue
            cc = cb.carry_ground_ground(
                np.array([t[0], t[1], 0.018]), 68.0)
            if cc["status"] == "success":
                placed = True
                break
            if cb.attempts >= 3:
                break
        cb.home()
        final = E.cube_pos()
        perr = float(np.linalg.norm(final[:2] - np.asarray(t)))
        return {"ep": ep, "lifted": bool(cb.lifted),
                "placed": bool(perr < 0.06 and final[2] < 0.05),
                "collided": bool(cb.collision_steps > 0),
                "place_err_cm": perr * 100}
    finally:
        cb.close()


def _chain_rows(variant, dr):
    import skills_v073 as SK3
    import layout_simple as L
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    dr_rng = np.random.default_rng(6000)
    drspecs = [SK3.sample_dr_v073(dr_rng) if dr else None
               for _ in range(50)]
    params = load_policy("ground").params() \
        if variant == "residual" else None
    args = [(ep, layouts[ep], drspecs[ep], params)
            for ep in range(50)]
    with Pool(2, initializer=_init_worker) as pool:
        return pool.map(_chain_ep, args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument("--residual-only", action="store_true")
    ap.add_argument("--tag", default="v08_air")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "eval_parts"), exist_ok=True)
    if a.mode in ("air", "ground", "irreg"):
        train(a.mode, a.iters, a.batch, lr=a.lr,
              beta_kl=a.beta_kl)
    elif a.mode == "eval_air":
        eval_air(a.residual_only, a.tag)
    elif a.mode == "eval_ground":
        eval_ground()
    elif a.mode == "eval_irreg":
        eval_irreg()
    elif a.mode == "eval_chain":
        eval_chain()
