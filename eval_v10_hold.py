"""笨笨 v1.0 hold（第三只手）评估：v0.9 零残差 vs v1.0 零残差闭环 vs v1.0 深度残差 RL。

（协议与 eval_v09_hold.py 完全一致，下文为原协议说明。）


协议与 eval_hold_v072.py / metrics_hold_v073.json 一致（运行时 scene_v073 深横纹垫）：
  6 种板尺寸 x n 集；spec rng seed = seed0 + i*100，reset rng seed+ep，递板者 seed+1000+ep；
  grasp_board_air 接板 -> hold 柔顺示教掰到随机角度 -> 锁定 300 步 + 板身焊接扰动力
  （法向 2-4N + 面内 1N + 力矩）-> 判据：
  grasp_ok = status success 且 板滑移 < 20mm 且 板高 > 0.08m
  hold_ok  = status success 且 hold 期间板相对滑移 < 10mm 且 末端板位误差 < 25mm
  full_ok  = grasp_ok 且 hold_ok
  benchmark seed0=12000（metrics_hold_v073 同 seed），held-out seed0=22000。
  DR：v0.7.3 DR 采样（伺服 kp 0.8-1.2、阻尼 0.7-1.4、关节偏置、回差、地面摩擦），
      垫摩擦 mu 1.2-2.2，板(FR4)摩擦 0.7-1.3；不改板尺寸/质量。DR rng seed0+si*100+5000+ep。
  v0.7.1 搜索模型权重缺失：三种方法共用 closed_loop_v09_hold.deterministic_search_observe。
用法：python eval_v10_hold.py [--n 8] [--policy policy_v10_hold.npz] [--out metrics_v10_hold.json]
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v073.xml"
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import mujoco

import expert_grasp as E
import skills_v072 as S2
import skills_v073 as SK3
import domain_randomization_v3 as DR3
import eval_hold_v072 as EV
import closed_loop_v09_hold as H
import closed_loop_v10_hold as H10

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [(100, 70, 1.6), (80, 60, 1.6), (50, 50, 1.6),
         (100, 70, 0.8), (100, 70, 2.4), (100, 70, 3.2)]
S2.CerebellumV072.search_observe = H.deterministic_search_observe

_NOM = None
COLLECT_DENSE = False


def _nominal():
    global _NOM
    if _NOM is None:
        m = E.MODEL
        _NOM = {"gainprm": m.actuator_gainprm.copy(), "biasprm": m.actuator_biasprm.copy(),
                "damping": m.dof_damping.copy(), "floor": m.geom_friction[0].copy(),
                "cube_fric": m.geom_friction[m.geom("cube_geom").id].copy()}
    return _NOM


def apply_board_dr(dr):
    nom, m = _nominal(), E.MODEL
    m.actuator_gainprm[:] = nom["gainprm"]
    m.actuator_biasprm[:] = nom["biasprm"]
    m.actuator_gainprm[:, 0] *= dr["kp_scale"]
    m.actuator_biasprm[:, 1] *= dr["kp_scale"]
    m.dof_damping[:] = nom["damping"] * dr["damping_scale"]
    m.geom_friction[0] = [dr["floor_friction"], 0.05, 0.001]
    SK3.set_pad_mu(dr.get("pad_mu", SK3.PAD_MU_NOMINAL))
    mujoco.mj_setConst(m, E.DATA)


def restore_board_dr():
    nom, m = _nominal(), E.MODEL
    m.actuator_gainprm[:] = nom["gainprm"]
    m.actuator_biasprm[:] = nom["biasprm"]
    m.dof_damping[:] = nom["damping"]
    m.geom_friction[0] = nom["floor"]
    SK3.set_pad_mu(SK3.PAD_MU_NOMINAL)
    mujoco.mj_setConst(m, E.DATA)


def sample_board_dr(rng):
    dr = SK3.sample_dr_v073(rng)
    dr["board_friction"] = float(rng.uniform(0.7, 1.3))
    return dr


def board_rot_gf():
    R_gf = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    R_b = E.DATA.xmat[E.MODEL.body("cube").id].reshape(3, 3)
    return R_gf.T @ R_b


def run_episode(method, size, seed0, si, ep, dr, policy_path=None, overrides=None, state=None):
    """state: dict carrying the sequential rng streams of eval_hold_v072 for this size."""
    if state is None:
        state = {"rng": np.random.default_rng(seed0 + si * 100)}
    rng = state["rng"]
    spec = S2.sample_board_spec(rng, size)
    spec15 = dict(spec, insertion_mm=15.0)
    drs = sample_board_dr(np.random.default_rng(seed0 + si * 100 + 5000 + ep)) if dr else None
    if method == "v073":
        cb = S2.CerebellumV072(None, np.array([0.30, 0.10]), [],
                               rng=np.random.default_rng(seed0 + si * 100 + ep))
    elif method in ("v10_zero", "v10_rl"):
        cb = H10.HoldV10(None, np.array([0.30, 0.10]), [],
                         rng=np.random.default_rng(seed0 + si * 100 + ep))
        if method == "v10_rl" and policy_path:
            cb.policy = H10.HoldActorCriticPPO.from_file(policy_path)
            cb.zero_residual = False
            cb.deterministic = True
        cb.collect_dense = COLLECT_DENSE
    else:
        cb = H.HoldV09(None, np.array([0.30, 0.10]), [],
                       rng=np.random.default_rng(seed0 + si * 100 + ep))
        if method == "v09_rl" and policy_path:
            cb.policy = H.HoldActorCriticPPOV09.from_file(policy_path)
            cb.zero_residual = False
            cb.deterministic = True
    if overrides:
        for k, v in overrides.items():
            setattr(cb, k, v)
    if drs is not None:
        cb.dr = drs
    rec = {"ep": ep, "dr": None if drs is None else {k: float(drs[k]) for k in ("kp_scale", "damping_scale", "pad_mu", "board_friction")}}
    try:
        if drs is not None:
            apply_board_dr(drs)
        cb.reset(spec["center"][:2], rng=np.random.default_rng(seed0 + si * 100 + ep))
        if drs is not None:
            gid = E.MODEL.geom("cube_geom").id
            E.MODEL.geom_friction[gid, 0] = drs["board_friction"]
        pres = S2.BoardPresenter(spec, rng=np.random.default_rng(seed0 + si * 100 + 1000 + ep))
        g = cb.grasp_board_air(spec, presenter=pres)
        gslip = float(np.linalg.norm(cb.board_local() - cb.board_expected_local(spec15)))
        grasp_ok = g["status"] == "success" and gslip < 0.02 and E.cube_pos()[2] > 0.08
        rec.update({"grasp_ok": bool(grasp_ok), "grasp_slip_mm": gslip * 1000,
                    "pitch_deg": spec["pitch_deg"], "grasp_status": g["status"]})
        if method != "v073":
            rec["retries"] = g.get("retries")
            rec["vision"] = g.get("vision")
        if grasp_ok:
            drag = EV.sample_drag(cb, spec, rng)
            R_gf = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            long_mm, short_mm, _ = size
            f_local = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1),
                                rng.choice([-1, 1]) * rng.uniform(2, 4)])
            force = R_gf @ f_local
            solder_local = np.array([short_mm / 2000 - 0.012, long_mm / 4000, 0.0])
            r_vec = R_gf @ (solder_local - cb.board_expected_local(spec))
            torque = np.cross(r_vec, force)
            rot0 = board_rot_gf()
            l0 = cb.board_local().copy()
            h = cb.hold(drag_to_q=drag, stiffness=0.7, hold_steps=300, disturb_force=force,
                        disturb_torque=torque, disturb_steps=40)
            rot1 = board_rot_gf()
            dR = rot0.T @ rot1
            ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
            hs = float(np.linalg.norm(cb.board_local() - l0))
            local_err = float(np.linalg.norm(cb.board_local() - cb.board_expected_local(spec15)))
            if not np.isfinite(hs):
                hs = 1e3
            hold_ok = h["status"] == "success" and hs < 0.01 and local_err < 0.025
            teach_err = float(np.max(np.abs(np.asarray(h["q_hold"][:5]) - drag[:5])))
            rec.update({"hold_ok": bool(hold_ok), "hold_slip_mm": hs * 1000,
                        "rot_slip_deg": ang if np.isfinite(ang) else 180.0,
                        "max_deviation_rad": h["max_deviation_rad"],
                        "recovery_err_rad": h["recovery_err_rad"],
                        "teach_target_err_rad": teach_err,
                        "disturb_force_n": float(np.linalg.norm(force))})
            if method != "v073":
                rec["slip_events"] = h.get("slip_events")
                rec["rl_actions"] = [x["u"] for x in cb.rl_log]
        else:
            rec["hold_ok"] = False
        rec["full_ok"] = bool(rec["grasp_ok"] and rec["hold_ok"])
        if method in ("v10_zero", "v10_rl"):
            rec["rl_actions"] = [x["u"] for x in cb.rl_log]
            rec["rl_phases"] = [x["phase"] for x in cb.rl_log]
            if COLLECT_DENSE:
                rec["_dense"] = cb.dense_log
                rec["_rl_log"] = cb.rl_log
    except Exception as ex:
        rec.update({"grasp_ok": rec.get("grasp_ok", False), "hold_ok": False,
                    "full_ok": False, "error": repr(ex)})
    finally:
        cb.close()
        S2.set_cube_mode()
        restore_board_dr()
    return rec


def summarize(eps):
    held = [e for e in eps if e.get("grasp_ok")]
    ok = [e for e in held if e.get("hold_ok")]
    def mean(key, rows):
        vals = [r[key] for r in rows if key in r and r[key] is not None]
        return float(np.mean(vals)) if vals else None
    return {"n": len(eps),
            "grasp_rate": float(np.mean([e.get("grasp_ok", False) for e in eps])),
            "hold_rate_given_grasp": float(np.mean([e["hold_ok"] for e in held])) if held else 0.0,
            "full_rate": float(np.mean([e["full_ok"] for e in eps])),
            "mean_hold_slip_mm_success": mean("hold_slip_mm", ok),
            "mean_hold_slip_mm_all_held": mean("hold_slip_mm", held),
            "mean_rot_slip_deg_success": mean("rot_slip_deg", ok),
            "mean_max_deviation_rad": mean("max_deviation_rad", held),
            "mean_recovery_err_rad": mean("recovery_err_rad", held),
            "mean_teach_target_err_rad": mean("teach_target_err_rad", held)}


def _job(arg):
    method, si, seed0, n, dr, policy = arg
    state = {"rng": np.random.default_rng(seed0 + si * 100)}
    eps = [run_episode(method, SIZES[si], seed0, si, ep, dr, policy, state=state) for ep in range(n)]
    return (method, si), eps


def evaluate(methods, seed0, n, dr, policy, pool):
    jobs = [(m, si, seed0, n, dr, policy) for m in methods for si in range(6)]
    res = {m: [None] * 6 for m in methods}
    for (m, si), eps in pool.imap_unordered(_job, jobs, chunksize=1):
        res[m][si] = eps
    out = {}
    for m in methods:
        sizes = []
        for si in range(6):
            eps = res[m][si]
            s = summarize(eps)
            s["size_mm"] = list(SIZES[si])
            s["episodes"] = eps
            sizes.append(s)
        allev = [e for s in sizes for e in s["episodes"]]
        agg = summarize(allev)
        agg["sizes"] = sizes
        out[m] = agg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--policy", default=os.path.join(HERE, "policy_v10_hold.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "metrics_v10_hold.json"))
    ap.add_argument("--methods", default="v09_zero,v10_zero,v10_rl")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    methods = a.methods.split(",")
    if "v10_rl" in methods and not os.path.exists(a.policy):
        methods.remove("v10_rl")
    workers = max(1, min(2, a.workers))
    result = {"scenario": "third_hand_pcb_thickness_clamp_v10",
              "scene": "scene_v073.xml",
              "protocol": __doc__,
              "stored_metrics_hold_v073_overall_full_rate": 0.8958333333333334,
              "conditions": {}}
    t0 = time.time()
    with Pool(workers) as pool:
        for split, seed0 in (("benchmark", 12000), ("heldout", 22000)):
            for dr in (False, True):
                key = f"{split}_{'dr' if dr else 'std'}"
                r = evaluate(methods, seed0, a.n, dr, a.policy, pool)
                result["conditions"][key] = {"seed0": seed0, "n_per_size": a.n, "dr": dr,
                                             "methods": r}
                print(key, {m: round(r[m]["full_rate"], 4) for m in r},
                      "elapsed", round(time.time() - t0), flush=True)
    with open(a.out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
