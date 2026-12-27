"""笨笨 v0.5 障碍接触量化 + 修复后复测。

用法（场景由 BENBEN_SCENE 决定，进程内模型只加载一次）：
  BENBEN_SCENE=scene_v05.xml python analyze_contacts_v05.py \
      --camera v1 --out contact_analysis_v05_baseline.json
  BENBEN_SCENE=scene_v05_fixed.xml python analyze_contacts_v05.py \
      --camera v1 --out contact_analysis_v05_fixed_collision.json
  BENBEN_SCENE=scene_v05_fixed.xml python analyze_contacts_v05.py \
      --camera v2 --out contact_analysis_v05_fixed_camera.json

协议与 metrics_v0.5.json 一致：seed=999、50 布局、每集 rng=5000+i、
安全滤波开启、v0.5 策略 bc_policy_v0.5.pkl。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import argparse
import json
import pickle
from collections import Counter, defaultdict

import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import train_v05 as T
from contact_metrics import ContactRecorder

HERE = os.path.dirname(os.path.abspath(__file__))


def run_policy_instrumented(policy, sx, sy, cube_xy, target, obstacles,
                            rng=None, vision_cls=None, max_steps=2000):
    q_des = V.reset_v05(cube_xy, target, obstacles, rng=rng)
    tracker = T.StageTrackerV05()
    vision = vision_cls(target, obstacles)
    rec = ContactRecorder()
    max_cube_z, lifted = 0.0, False
    cube_est = target_est = None
    obs_est = []
    for step in range(max_steps):
        if step % 2 == 0:
            cube_est, target_est, obs_est = vision.update(
                gripper_closed=E.DATA.qpos[5] < 0.2)
        stage, done = tracker.update(cube_est, target_est)
        if done:
            break
        rec.set_stage(T.STAGES[stage])
        o = T.make_obs(stage, tracker.attempts, cube_est, target_est,
                       obs_est, vision.cube_vel)
        dq = np.clip(sy.inverse_transform(
            policy.predict(sx.transform(o.reshape(1, -1))))[0], -0.07, 0.07)
        dq = T.safety_filter(dq, stage, obs_est)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18,
                        E.DATA.qpos[:6] + 0.18)
        E.DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(E.MODEL, E.DATA)
            rec.record_physics_step()
        rec.record_control_step_end()
        max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
        lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
    out = {"lifted": bool(lifted), "max_cube_z": max_cube_z,
           "place_err": place_err,
           "placed": bool(place_err < 0.06 and final[2] < 0.05),
           "attempts": tracker.attempts,
           "search_err": tracker.search_err,
           "hover_err": tracker.hover_err}
    out.update(rec.finish())
    return out


def aggregate(res):
    n = len(res)
    by_part = Counter()
    by_stage = Counter()
    by_part_stage = Counter()
    part_eps = Counter()
    stage_eps = Counter()
    for r in res:
        for k, v in r["duration_by_part_s"].items():
            by_part[k] += v
            part_eps[k] += 1
        for k, v in r["duration_by_stage_s"].items():
            by_stage[k] += v
            stage_eps[k] += 1
        for k, v in r["duration_by_part_stage_s"].items():
            by_part_stage[k] += v
    contact_res = [r for r in res if r["obstacle_contact"]]
    return {
        "n": n,
        "lift_rate": float(np.mean([r["lifted"] for r in res])),
        "place_rate": float(np.mean([r["placed"] for r in res])),
        "mean_place_err_m": float(np.mean([r["place_err"] for r in res])),
        "mean_search_err_m": float(np.nanmean(
            [r["search_err"] if r["search_err"] is not None else np.nan
             for r in res])),
        "mean_hover_err_m": float(np.nanmean(
            [r["hover_err"] if r["hover_err"] is not None else np.nan
             for r in res])),
        # 旧口径
        "legacy_collision_rate": float(np.mean(
            [r["legacy_collided"] for r in res])),
        "legacy_mean_collision_steps_20hz": float(np.mean(
            [r["legacy_collision_steps_20hz"] for r in res])),
        # 新口径
        "obstacle_contact_rate": float(np.mean(
            [r["obstacle_contact"] for r in res])),
        "mean_contact_duration_s": float(np.mean(
            [r["contact_duration_s"] for r in res])),
        "mean_contact_duration_s_contact_eps_only": float(np.mean(
            [r["contact_duration_s"] for r in contact_res]))
            if contact_res else 0.0,
        "total_contact_duration_s": float(sum(
            r["contact_duration_s"] for r in res)),
        "mean_n_events": float(np.mean([r["n_events"] for r in res])),
        "max_event_duration_s": float(max(
            r["max_event_duration_s"] for r in res)),
        "max_penetration_mm": float(max(
            r["max_penetration_mm"] for r in res)),
        "mean_of_ep_max_penetration_mm": float(np.mean(
            [r["max_penetration_mm"] for r in res])),
        "mean_normal_impulse_ns": float(np.mean(
            [r["normal_impulse_ns"] for r in res])),
        "max_normal_force_n": float(max(
            r["max_normal_force_n"] for r in res)),
        "duration_by_part_s_total": dict(by_part.most_common()),
        "episodes_by_part": dict(part_eps.most_common()),
        "duration_by_stage_s_total": dict(by_stage.most_common()),
        "episodes_by_stage": dict(stage_eps.most_common()),
        "duration_by_part_stage_s_total": dict(by_part_stage.most_common()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=["v1", "v2"], default="v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=999)
    args = ap.parse_args()

    if args.camera == "v1":
        from wrist_camera import VisionTracker
    else:
        from wrist_camera_v2 import VisionTrackerV2 as VisionTracker

    with open(os.path.join(HERE, "bc_policy_v0.5.pkl"), "rb") as f:
        ckpt = pickle.load(f)
    policy, sx, sy = ckpt["policy"], ckpt["scaler_x"], ckpt["scaler_y"]

    rng = np.random.default_rng(args.seed)
    layouts = [V.random_layout_v05(rng) for _ in range(args.n)]
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = run_policy_instrumented(
            policy, sx, sy, c, t, o,
            rng=np.random.default_rng(5000 + i), vision_cls=VisionTracker)
        r["episode"] = i
        r["n_obstacles"] = len(o)
        res.append(r)
        print(f"ep{i:02d} lift={r['lifted']} place={r['placed']} "
              f"legacy_steps={r['legacy_collision_steps_20hz']} "
              f"contact={r['contact_duration_s']:.2f}s "
              f"events={r['n_events']} "
              f"maxpen={r['max_penetration_mm']:.1f}mm "
              f"parts={ {k: round(v,2) for k,v in r['duration_by_part_s'].items()} }",
              flush=True)

    agg = aggregate(res)
    report = {
        "scene": os.environ.get("BENBEN_SCENE"),
        "camera": args.camera,
        "protocol": f"seed={args.seed}, n={args.n}, rng=5000+i, "
                    "safety_filter=on, policy=bc_policy_v0.5.pkl",
        "aggregate": agg,
        "episodes": res,
    }
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print("written", args.out)


if __name__ == "__main__":
    main()
