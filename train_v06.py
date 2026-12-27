"""笨笨 v0.6：修复后场景 DAgger 微调（简单可解避障场景）。

用户补充要求：避障场景不能生成无法避开的布局；先简单训练，
避障能力适中，优先恢复搬运>=54%、接触率低位。
- 训练布局：layout_simple 简单可解生成（走廊净空/间距/高度约束），
  课程式难度逐轮提升（障碍1-2个高<=10cm -> 2-3个高<=12cm）。
- 评估布局：专家验证可解才保留（记录剔除比例），简单场景指标
  为主指标；另报旧难场景（v0.5 布局分布）作参考对照。
- 起点：已采集专家示范 203 集（专家成功=可解）+ BC 策略。
运行：python train_v06.py（场景固定 scene_v05_fixed + 相机v2）
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v05_fixed.xml"
import json
import pickle
import time
import numpy as np

import train_v05 as T
import env_v05 as V
import layout_simple as L
import domain_randomization as DR
import expert_grasp as E
import mujoco
from collections import deque
from wrist_camera_v2 import VisionTrackerV2

T.VisionTracker = VisionTrackerV2
HERE = os.path.dirname(os.path.abspath(__file__))
_orig_layout = V.random_layout_v05


def score(s):
    return s["place_rate"] - 0.5 * max(0.0, s["collision_rate"] - 0.15) \
        - 0.3 * max(0.0, 0.90 - s["lift_rate"])


def evaluate_layouts(policy, sx, sy, layouts, use_safety=True):
    return [T.run_policy(policy, sx, sy, c, t, o,
                         rng=np.random.default_rng(5000 + i),
                         use_safety=use_safety)
            for i, (c, t, o) in enumerate(layouts)]


def save_best(policy, sx, sy, metrics):
    with open(os.path.join(HERE, "bc_policy_v0.6.pkl"), "wb") as f:
        pickle.dump({"policy": policy, "scaler_x": sx, "scaler_y": sy,
                     "expert_params": T.EXPERT_PARAMS,
                     "scene": "scene_v05_fixed.xml",
                     "camera": "wrist_camera_v2"}, f)
    with open(os.path.join(HERE, "metrics_v0.6.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def run_policy_dr(policy, sx, sy, cube_xy, target, obstacles, rng=None,
                  record=None, use_safety=True, max_steps=2000, dr=None):
    """策略闭环 + 域随机化（物理/控制延迟噪声回差/视觉扰动）。"""
    rng = rng or np.random.default_rng()
    if dr is None:
        dr = DR.sample_dr(rng)
    DR.apply_physics(dr)
    try:
        q_des = V.reset_v05(cube_xy, target, obstacles, rng=rng)
        tracker = T.StageTrackerV05()
        vision = DR.VisionTrackerDR(target, obstacles, dr=dr)
        max_cube_z, lifted, collision_steps = 0.0, False, 0
        cube_est = target_est = None
        obs_est = []
        delay_buf = deque([np.zeros(6)] * dr["delay"])
        backlash_state = np.zeros(6)
        prev_sign = np.zeros(6)
        for step in range(max_steps):
            if step % 2 == 0:
                cube_est, target_est, obs_est = vision.update(
                    gripper_closed=E.DATA.qpos[5] < 0.2)
            stage, done = tracker.update(cube_est, target_est)
            if done:
                break
            o = T.make_obs(stage, tracker.attempts, cube_est, target_est,
                           obs_est, vision.cube_vel)
            dq = np.clip(sy.inverse_transform(
                policy.predict(sx.transform(o.reshape(1, -1))))[0], -0.07, 0.07)
            if use_safety:
                dq = T.safety_filter(dq, stage, obs_est)
            if record is not None:
                record(step, stage, dq, tracker, vision, o)
            dq = dq + rng.normal(0, 0.002, 6)
            delay_buf.append(dq)
            dq_exec = delay_buf.popleft()
            sign = np.sign(dq_exec)
            changed = (sign != 0) & (prev_sign != 0) & (sign != prev_sign)
            backlash_state = np.where(changed, -sign * dr["backlash"] / 2,
                                      backlash_state)
            prev_sign = np.where(sign != 0, sign, prev_sign)
            q_des = np.clip(q_des + dq_exec, E.Q_MIN, E.Q_MAX)
            q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18,
                            E.DATA.qpos[:6] + 0.18)
            E.DATA.ctrl[:6] = q_des + dr["joint_bias"] + backlash_state
            for _ in range(E.STEPS_PER_CTRL):
                mujoco.mj_step(E.MODEL, E.DATA)
            collision_steps += V.count_collisions() > 0
            max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
            lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
        final = E.cube_pos()
        place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
        return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
                "place_err": place_err,
                "placed": bool(place_err < 0.06 and final[2] < 0.05),
                "attempts": tracker.attempts,
                "search_err": tracker.search_err,
                "hover_err": tracker.hover_err,
                "collision_steps": int(collision_steps),
                "collided": bool(collision_steps > 0)}
    finally:
        DR.restore_physics()


def dagger_collect_dr(policy, sx, sy, n=70, seed=640):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ep in range(n):
        cube_xy, target, obstacles = L.simple_layout(rng)

        def record(step, stage, dq, tracker, vision, o):
            if step % 2 == 0:
                X.append(o)
                Y.append(T.expert_label(target, obstacles, tracker))

        run_policy_dr(policy, sx, sy, cube_xy, target, obstacles,
                      rng=np.random.default_rng(9000 + ep), record=record)
        if (ep + 1) % 30 == 0:
            print(f"DAgger(DR) 采集 {ep+1}/{n}, 累计样本 {len(X)}", flush=True)
    return np.array(X), np.array(Y)


def evaluate_dr(policy, sx, sy, layouts, seed=4242):
    rng = np.random.default_rng(seed)
    return [run_policy_dr(policy, sx, sy, c, t, o,
                          rng=np.random.default_rng(6000 + i),
                          dr=DR.sample_dr(rng))
            for i, (c, t, o) in enumerate(layouts)]


def main():
    t0 = time.time()
    with open(os.path.join(HERE, "metrics_v0.6.json")) as f:
        metrics = json.load(f)
    metrics["scene_difficulty"] = (
        "简单可解：障碍1-3个、高5-12cm、距方块/目标>=15cm、"
        "间距>=12cm、不封搬运走廊(距线段>=7.5cm)；评估布局经"
        "专家验证可解才保留。旧难场景: 障碍2-4个、高6-17cm、"
        "55%压路径附近、距方块/目标>=12.5cm")

    print("生成专家验证可解评估布局（简单场景）...", flush=True)
    layouts999, att999 = L.verified_layouts(
        999, 50, level=3, expert_params=T.EXPERT_PARAMS)
    layouts2027, att2027 = L.verified_layouts(
        2027, 50, level=3, expert_params=T.EXPERT_PARAMS)
    metrics["eval_layout_verification"] = {
        "seed999": {"kept": len(layouts999), "attempts": att999,
                    "rejected_rate": 1 - len(layouts999) / att999},
        "seed2027": {"kept": len(layouts2027), "attempts": att2027,
                     "rejected_rate": 1 - len(layouts2027) / att2027}}
    print(f"可解布局: seed999 {len(layouts999)}/{att999}, "
          f"seed2027 {len(layouts2027)}/{att2027}", flush=True)
    np.savez(os.path.join(HERE, "eval_layouts_v06_simple.npz"),
             layouts999=np.array([(c, t, [(o['xy'], o['h'], o['r'], o['type'])
                                           for o in obs])
                                   for c, t, obs in layouts999], dtype=object),
             layouts2027=np.array([(c, t, [(o['xy'], o['h'], o['r'], o['type'])
                                            for o in obs])
                                    for c, t, obs in layouts2027], dtype=object))

    d = np.load(os.path.join(HERE, "bc_dataset_v0.6_expert.npz"))
    X, Y = d["X"], d["Y"]
    with open(os.path.join(HERE, "bc_policy_v0.6.pkl"), "rb") as f:
        ckpt = pickle.load(f)
    cur_policy, cur_sx, cur_sy = ckpt["policy"], ckpt["scaler_x"], ckpt["scaler_y"]

    s_bc = T.summary(evaluate_layouts(cur_policy, cur_sx, cur_sy, layouts999))
    metrics["bc_simple_verified"] = s_bc
    print(f"BC 简单可解场景: {s_bc}", flush=True)
    best = ("bc", cur_policy, cur_sx, cur_sy, s_bc)
    metrics["best_stage"] = "bc"
    save_best(best[1], best[2], best[3], metrics)

    # DAgger 采集改用简单可解布局（课程式）
    V.random_layout_v05 = lambda rng, n_obstacles=None: \
        L.simple_layout(rng, n_obstacles=n_obstacles)
    for rnd in range(1, 6):
        L.set_level(min(rnd, 3))
        print(f"DAgger 第 {rnd} 轮（简单场景难度{ min(rnd,3) }）采集...",
              flush=True)
        Xd, Yd = dagger_collect_dr(cur_policy, cur_sx, cur_sy,
                                   n=70, seed=640 + rnd)
        X = np.vstack([X, Xd]); Y = np.vstack([Y, Yd])
        np.savez(os.path.join(HERE, "bc_dataset_v0.6_dagger.npz"), X=X, Y=Y)
        pol, nsx, nsy = T.train(X, Y)
        s = T.summary(evaluate_layouts(pol, nsx, nsy, layouts999))
        metrics[f"dagger{rnd}_simple_verified"] = s
        metrics["dataset_size"] = int(X.shape[0])
        print(f"DAgger 第 {rnd} 轮后(简单可解): {s} score={score(s):.3f}",
              flush=True)
        cur_policy, cur_sx, cur_sy = pol, nsx, nsy
        if score(s) >= score(best[4]):
            best = (f"dagger{rnd}", pol, nsx, nsy, s)
            metrics["best_stage"] = best[0]
        save_best(best[1], best[2], best[3], metrics)
        if s["place_rate"] >= 0.58 and s["collision_rate"] <= 0.15 \
                and s["lift_rate"] >= 0.90 and rnd >= 2:
            print("达到目标，提前停止", flush=True)
            break

    V.random_layout_v05 = _orig_layout
    print("泛化（简单可解 seed2027）+ 旧难场景参考评估...", flush=True)
    metrics["generalization_simple_seed2027"] = T.summary(
        evaluate_layouts(best[1], best[2], best[3], layouts2027))
    metrics["legacy_hard_scene_seed999"] = T.summary(
        T.evaluate(best[1], best[2], best[3], seed=999))
    metrics["domain_randomization_ranges"] = DR.DR_RANGES
    metrics["dr_perturbed_simple_seed999"] = T.summary(
        evaluate_dr(best[1], best[2], best[3], layouts999))
    metrics["ablation_no_safety_simple"] = T.summary(
        evaluate_layouts(best[1], best[2], best[3], layouts999,
                         use_safety=False))
    metrics["train_minutes"] = (time.time() - t0) / 60
    save_best(best[1], best[2], best[3], metrics)
    print("最终指标:", json.dumps(metrics, ensure_ascii=False, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
