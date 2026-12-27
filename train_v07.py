"""笨笨 v0.7 小脑技能化训练：一个模型一个技能（9 技能箱）。

学习技能（MLP）：
- search_observe / carry_avoid / place_ground：v0.6.1 数据集按
  阶段切分 BC + 技能链 DAgger。
- grasp_ground / grasp_air / place_air：专家示范（随机结束位姿/
  空中交接场景）BC + 闭环 DAgger。观测 51 维（含结束位姿）。
轨迹技能（home / self_check）：确定性轨迹，单独评估。
评估：组合链 seed999/50 标准+DR、各技能单独成功率、home 随机
初始姿态、self_check 正常误报 + 故障注入检出。
运行：python train_v07.py
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v05_fixed.xml"
import json
import pickle
import time
from types import SimpleNamespace

import numpy as np
import mujoco
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E
import env_v05 as V
import train_v05 as T
import layout_simple as L
import domain_randomization_v3 as DR3
import grasp_v07 as G
import skills_v07 as SK
from finalize_v06 import load_layouts
from wrist_camera_v3 import VisionTrackerV3

T.VisionTracker = VisionTrackerV3
HERE = os.path.dirname(os.path.abspath(__file__))
HIDDEN = {"search_observe": (128, 128), "grasp_ground": (192, 192),
          "grasp_air": (160, 160), "carry_avoid": (192, 192),
          "place_ground": (192, 192), "place_air": (160, 160)}
SPLIT_STAGES = {"search_observe": ["search"], "carry_avoid": ["carry"],
                "place_ground": ["place", "open", "retreat"]}


def train_skill(skill, X, Y):
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    policy = MLPRegressor(hidden_layer_sizes=HIDDEN[skill],
                          activation="relu", solver="adam",
                          learning_rate_init=1e-3, max_iter=140,
                          random_state=0, early_stopping=True,
                          batch_size=256)
    policy.fit(Xs, Ys)
    return {"policy": policy, "scaler_x": sx, "scaler_y": sy,
            "n_samples": int(len(X)), "hidden": HIDDEN[skill],
            "obs_dim": int(X.shape[1])}


def split_by_skill(X, Y):
    idx = X[:, -9:].argmax(1)
    return {skill: (X[np.isin(idx, [T.STAGES.index(s) for s in stages])],
                    Y[np.isin(idx, [T.STAGES.index(s) for s in stages])])
            for skill, stages in SPLIT_STAGES.items()}


# ---------------------------------------------------------- 专家示范
def _vision(target, obstacles, dr):
    return DR3.VisionTrackerDR(target, obstacles, dr=dr) if dr \
        else VisionTrackerV3(target, obstacles)


def collect_ground(n_attempts=240, seed=1000):
    rng = np.random.default_rng(seed)
    X, Y, kept = [], [], 0
    for ep in range(n_attempts):
        cube_xy, target, obstacles = L.simple_layout(rng)
        end_pose = G.sample_end_pose(rng)
        dr = DR3.sample_dr(rng) if ep % 2 else None
        if dr:
            DR3.apply_physics(dr)
        try:
            q_des = V.reset_v05(cube_xy, target, obstacles,
                                rng=np.random.default_rng(seed + ep))
            vision = _vision(target, obstacles, dr)
            ex = G.ExpertGraspGround(obstacles, end_pose)
            ep_X, ep_Y = [], []
            ce = te = None
            oe = []
            for step in range(800):
                dq, name, done = ex.step()
                if step % 2 == 0:
                    ce, te, oe = vision.update(
                        gripper_closed=E.DATA.qpos[5] < 0.2)
                    ep_X.append(G.make_obs_grasp(
                        name, 1, ce, te, oe, vision.cube_vel, end_pose))
                    ep_Y.append(dq.copy())
                q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
                q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18,
                                E.DATA.qpos[:6] + 0.18)
                E.DATA.ctrl[:6] = q_des
                for _ in range(E.STEPS_PER_CTRL):
                    mujoco.mj_step(E.MODEL, E.DATA)
                if done:
                    break
            cube = E.cube_pos()
            if np.linalg.norm(cube - end_pose["pos"]) < 0.06 \
                    and cube[2] > 0.055:
                X.extend(ep_X); Y.extend(ep_Y); kept += 1
        finally:
            if dr:
                DR3.restore_physics()
        if (ep + 1) % 60 == 0:
            print(f"grasp_ground 示范 {ep+1}/{n_attempts} 保留 {kept}",
                  flush=True)
    print(f"grasp_ground 专家成功 {kept}/{n_attempts}, 样本 {len(X)}",
          flush=True)
    return np.array(X), np.array(Y), kept


def collect_air(n_attempts=320, seed=2000):
    rng = np.random.default_rng(seed)
    X, Y, kept = [], [], 0
    target = np.array([0.30, 0.10])
    for ep in range(n_attempts):
        ac = G.sample_air_cube(rng)
        end_pose = G.sample_end_pose(rng)
        dr = DR3.sample_dr(rng) if ep % 2 else None
        if dr:
            DR3.apply_physics(dr)
        try:
            q_des = V.reset_v05(ac["pos"][:2], target, [],
                                rng=np.random.default_rng(seed + ep))
            hold = G.AirHold(ac)
            vision = _vision(target, [], dr)
            ex = G.ExpertGraspAir(end_pose)
            ep_X, ep_Y = [], []
            ce = te = None
            oe = []
            for step in range(800):
                hold.apply()
                dq, name, done = ex.step()
                if name == "move_end":
                    hold.release()
                if step % 2 == 0:
                    ce, te, oe = vision.update(
                        gripper_closed=E.DATA.qpos[5] < 0.2)
                    ep_X.append(G.make_obs_grasp(
                        name, 1, ce, te, oe, vision.cube_vel, end_pose))
                    ep_Y.append(dq.copy())
                q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
                q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18,
                                E.DATA.qpos[:6] + 0.18)
                E.DATA.ctrl[:6] = q_des
                for _ in range(E.STEPS_PER_CTRL):
                    hold.apply(dt=E.MODEL.opt.timestep)
                    mujoco.mj_step(E.MODEL, E.DATA)
                if done:
                    break
            cube = E.cube_pos()
            if np.linalg.norm(cube - end_pose["pos"]) < 0.06 \
                    and cube[2] > 0.055:
                X.extend(ep_X); Y.extend(ep_Y); kept += 1
        finally:
            if dr:
                DR3.restore_physics()
        if (ep + 1) % 80 == 0:
            print(f"grasp_air 示范 {ep+1}/{n_attempts} 保留 {kept}",
                  flush=True)
    print(f"grasp_air 专家成功 {kept}/{n_attempts}, 样本 {len(X)}",
          flush=True)
    return np.array(X), np.array(Y), kept


def setup_holding(cb, cube_pos, rng):
    """把方块置于夹爪中（place_air 起始状态）：IK 到位+闭合后释放。"""
    cb.reset(cube_pos[:2], rng=rng)
    hold_spec = {"pos": np.asarray(cube_pos, float),
                 "quat": np.array([1.0, 0, 0, 0]), "sway_amp": 0.0,
                 "sway_freq": 1.0, "sway_phase": np.zeros(3)}
    hold = G.AirHold(hold_spec)
    goal = E.grasp_tip(np.asarray(cube_pos, float))
    for t in range(110):
        hold.apply()
        dq = E.ik_dq(goal, E.GRASP_PITCH, gain_p=0.5, max_dq=0.05)
        dq[5] = np.clip(0.30 - E.DATA.qpos[5], -0.03, 0.03) if t > 50 \
            else np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
        cb._execute(dq, "setup_hold")
    hold.release()
    cb._vision_update()
    return cb


def expert_place_air_dq(stage, pose, t_stage):
    cube, tip = E.cube_pos(), E.tip_pos()
    gq = E.DATA.qpos[5]
    dq = np.zeros(6)
    goal = E.grasp_tip(np.asarray(pose["pos"], float),
                       np.radians(pose["pitch_deg"]))
    if stage in ("move_end", "hold"):
        dq = E.ik_dq(goal, np.radians(pose["pitch_deg"]),
                     gain_p=0.45, max_dq=0.035)
        dq[5] = -0.03 if gq > E.GRIP_CLOSE else 0.0
    elif stage == "open":
        dq[5] = 0.07 if gq < E.GRIP_OPEN else 0.0
    elif stage == "retreat":
        radial = tip[:2] / max(np.linalg.norm(tip[:2]), 1e-6)
        goal = tip + np.array([-radial[0] * 0.06, -radial[1] * 0.06, 0.05])
        dq = E.ik_dq(goal, np.radians(pose["pitch_deg"]),
                     gain_p=0.45, max_dq=0.04)
        dq[5] = np.clip(E.GRIP_OPEN - gq, -0.08, 0.08)
    return dq


def collect_place_air(models_dummy, n_attempts=180, seed=3000):
    """用专家控制器跑 place_air 流程采集（借 Cerebellum 执行层）。"""
    rng = np.random.default_rng(seed)
    X, Y, kept = [], [], 0
    target = np.array([0.30, 0.10])
    for ep in range(n_attempts):
        pose = G.sample_end_pose(rng)
        cube_pos = np.array([rng.uniform(0.22, 0.32),
                             rng.uniform(-0.12, 0.12), 0.17])
        dr = DR3.sample_dr(rng) if ep % 2 else None
        cb = SK.Cerebellum(models_dummy, target, [], dr=dr,
                           rng=np.random.default_rng(seed + ep))
        try:
            setup_holding(cb, cube_pos, np.random.default_rng(seed + ep))
            vision = cb.vision
            ep_X, ep_Y = [], []
            # move_end -> hold(60) -> 取走 -> open -> retreat
            plan = [("move_end", 170), ("hold", 60), ("open", 26),
                    ("retreat", 64)]
            take_hold = None
            arrival_err = None
            for stage, budget in plan:
                for t in range(budget):
                    if stage == "open" and take_hold is None:
                        spec = {"pos": E.cube_pos().copy(),
                                "quat": E.DATA.qpos[9:13].copy(),
                                "sway_amp": 0.0, "sway_freq": 1.0,
                                "sway_phase": np.zeros(3)}
                        take_hold = G.AirHold(spec)
                        cb.air_hold = take_hold
                    if take_hold is not None and stage in ("open",
                                                           "retreat"):
                        take_hold.spec["pos"] = take_hold.spec["pos"] \
                            + np.array([0.0012, 0, 0.0006])
                    if cb.step_count % 2 == 0:
                        cb._vision_update()
                        ep_X.append(G.make_obs_grasp(
                            stage, 1, cb.cube_est, cb.target_est,
                            cb.obs_est, vision.cube_vel, pose))
                        ep_Y.append(expert_place_air_dq(stage, pose, t))
                    dq = expert_place_air_dq(stage, pose, t)
                    cb._execute(dq, stage)
                    if stage == "move_end":
                        goal = E.grasp_tip(
                            np.asarray(pose["pos"], float),
                            np.radians(pose["pitch_deg"]))
                        if np.linalg.norm(goal - E.tip_pos()) < 0.02 \
                                and t > 12:
                            break
                if stage == "move_end":
                    arrival_err = float(np.linalg.norm(
                        E.cube_pos() - np.asarray(pose["pos"])))
            if take_hold is not None:
                take_hold.release()
                cb.air_hold = None
            if arrival_err is not None and arrival_err < 0.06:
                X.extend(ep_X); Y.extend(ep_Y); kept += 1
        finally:
            cb.close()
        if (ep + 1) % 60 == 0:
            print(f"place_air 示范 {ep+1}/{n_attempts} 保留 {kept}",
                  flush=True)
    print(f"place_air 专家成功 {kept}/{n_attempts}, 样本 {len(X)}",
          flush=True)
    return np.array(X), np.array(Y), kept


# ---------------------------------------------------------- DAgger
def dagger_grasp(models, mode, n=60, seed=4000):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    target = np.array([0.30, 0.10])
    for ep in range(n):
        end_pose = G.sample_end_pose(rng)
        if mode == "ground":
            cube_xy, tgt, obstacles = L.simple_layout(rng)
            ac = None
        else:
            ac = G.sample_air_cube(rng)
            cube_xy, tgt, obstacles = ac["pos"][:2], target, []
        ex = G.ExpertGraspGround(obstacles, end_pose) if mode == "ground" \
            else G.ExpertGraspAir(end_pose)

        def record(step, stage_name, dq, cb, vision, o):
            if step % 2 == 0 and o is not None and len(o) == 51:
                ex.stage = ex.STAGES.index(stage_name) \
                    if stage_name in ex.STAGES else ex.stage
                ex.t_stage = cb.t_stage
                if mode == "ground":
                    ex.grasp_point = E.cube_pos()
                label, _, _ = ex.step()
                X.append(o); Y.append(label)

        cb = SK.Cerebellum(models, tgt, obstacles,
                           dr=DR3.sample_dr(rng), record=record,
                           rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            if mode == "ground":
                cb.grasp_ground(end_pose=end_pose)
            else:
                cb.grasp_air(end_pose=end_pose, air_cube=ac)
        finally:
            cb.close()
    return np.array(X), np.array(Y)


def dagger_place_air(models, n=50, seed=5000):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    target = np.array([0.30, 0.10])
    for ep in range(n):
        pose = G.sample_end_pose(rng)
        cube_pos = np.array([rng.uniform(0.22, 0.32),
                             rng.uniform(-0.12, 0.12), 0.17])

        def record(step, stage_name, dq, cb, vision, o):
            if step % 2 == 0 and o is not None and len(o) == 51:
                X.append(o)
                Y.append(expert_place_air_dq(stage_name, pose, cb.t_stage))

        cb = SK.Cerebellum(models, target, [], dr=DR3.sample_dr(rng),
                           record=record,
                           rng=np.random.default_rng(seed + ep))
        try:
            setup_holding(cb, cube_pos, np.random.default_rng(seed + ep))
            cb.place_air(pose)
        finally:
            cb.close()
    return np.array(X), np.array(Y)


def dagger_chain(models, n=50, seed=6000):
    """技能链 DAgger，只收 search/carry/place_ground 阶段样本。"""
    rng = np.random.default_rng(seed)
    data = {s: ([], []) for s in SPLIT_STAGES}
    for ep in range(n):
        cube_xy, target, obstacles = L.simple_layout(rng)

        def record(step, stage_name, dq, cb, vision, o):
            skill = SK.STAGE_SKILL.get(stage_name)
            if step % 2 == 0 and skill in SPLIT_STAGES and o is not None:
                shim = SimpleNamespace(
                    stage=T.STAGES.index(
                        G.ONEHOT_STAGE.get(stage_name, stage_name)),
                    t_stage=cb.t_stage, attempts=cb.attempts, low_steps=0)
                data[skill][0].append(o)
                data[skill][1].append(
                    T.expert_label(target, obstacles, shim))

        SK.run_episode(models, cube_xy, target, obstacles,
                       rng=np.random.default_rng(seed + ep),
                       dr=DR3.sample_dr(rng), record=record)
    return {s: (np.array(x), np.array(y)) for s, (x, y) in data.items()}


# ---------------------------------------------------------- 评估
def skill_stats(res):
    stats = {}
    for skill in SK.MODEL_SKILLS + ["retry", "home"]:
        calls = [c for r in res for c in r["skill_calls"]
                 if c["skill"] == skill]
        if calls:
            stats[skill] = {
                "calls": len(calls),
                "success_rate": float(np.mean(
                    [c["status"] == "success" for c in calls])),
                "mean_steps": float(np.mean([c["steps"] for c in calls]))}
    return stats


def eval_chain(models, layouts, dr_seed=None):
    if dr_seed is None:
        res = [SK.run_episode(models, c, t, o,
                              rng=np.random.default_rng(5000 + i),
                              finish_home=False)
               for i, (c, t, o) in enumerate(layouts)]
    else:
        rng = np.random.default_rng(dr_seed)
        res = [SK.run_episode(models, c, t, o,
                              rng=np.random.default_rng(6000 + i),
                              dr=DR3.sample_dr(rng), finish_home=False)
               for i, (c, t, o) in enumerate(layouts)]
    return res


def eval_grasp(models, mode, n=50, seed=7000):
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out = []
    for ep in range(n):
        end_pose = G.sample_end_pose(rng)
        if mode == "ground":
            cube_xy, tgt, obstacles = L.simple_layout(rng)
            ac = None
        else:
            ac = G.sample_air_cube(rng)
            cube_xy, tgt, obstacles = ac["pos"][:2], target, []
        cb = SK.Cerebellum(models, tgt, obstacles,
                           rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            r = cb.grasp_ground(end_pose=end_pose) if mode == "ground" \
                else cb.grasp_air(end_pose=end_pose, air_cube=ac)
            cube = E.cube_pos()
            out.append({
                "skill_success": r["status"] == "success",
                "truth_end_err": float(np.linalg.norm(
                    cube - np.asarray(end_pose["pos"]))),
                "held": bool(cube[2] > 0.055),
                "pitch_err": abs(G.pitch_of_gripper()
                                 - end_pose["pitch_deg"]),
                "collision_steps": cb.collision_steps,
                "steps": r["steps"]})
        finally:
            cb.close()
    return {"n": n,
            "success_rate_truth": float(np.mean(
                [o["truth_end_err"] < 0.06 and o["held"] for o in out])),
            "skill_reported_success": float(np.mean(
                [o["skill_success"] for o in out])),
            "held_rate": float(np.mean([o["held"] for o in out])),
            "mean_end_err_cm": float(np.mean(
                [o["truth_end_err"] for o in out]) * 100),
            "mean_pitch_err_deg": float(np.mean(
                [o["pitch_err"] for o in out])),
            "collision_rate": float(np.mean(
                [o["collision_steps"] > 0 for o in out]))}


def eval_place_air(models, n=30, seed=8000):
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out = []
    for ep in range(n):
        pose = G.sample_end_pose(rng)
        cube_pos = np.array([rng.uniform(0.22, 0.32),
                             rng.uniform(-0.12, 0.12), 0.17])
        cb = SK.Cerebellum(models, target, [],
                           rng=np.random.default_rng(seed + ep))
        try:
            setup_holding(cb, cube_pos, np.random.default_rng(seed + ep))
            r = cb.place_air(pose)
            out.append(r)
        finally:
            cb.close()
    return {"n": n,
            "success_rate": float(np.mean(
                [r["status"] == "success" for r in out])),
            "mean_arrival_err_cm": float(np.mean(
                [r["arrival_err_est_m"] for r in out]) * 100),
            "mean_hold_std_mm": float(np.mean(
                [r["hold_std_m"] for r in out]) * 1000),
            "taken_rate": float(np.mean([r["taken"] for r in out]))}


def eval_home(models, n=30, seed=9000):
    rng = np.random.default_rng(seed)
    out = []
    for ep in range(n):
        cube_xy, target, obstacles = L.simple_layout(rng)
        cb = SK.Cerebellum(models, target, obstacles,
                           rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            q_rand = np.array([rng.uniform(-1.2, 1.2),
                               rng.uniform(-0.9, 0.9),
                               rng.uniform(-0.6, 1.4),
                               rng.uniform(-0.8, 1.4),
                               rng.uniform(0.2, 2.8), E.GRIP_OPEN])
            E.DATA.qpos[:6] = q_rand
            cb.q_des = q_rand.copy()
            mujoco.mj_forward(E.MODEL, E.DATA)
            r = cb.home()
            out.append(r)
        finally:
            cb.close()
    return {"n": n,
            "success_rate": float(np.mean(
                [r["status"] == "success" for r in out])),
            "mean_joint_err_rad": float(np.mean(
                [r["joint_err_rad"] for r in out])),
            "mean_steps": float(np.mean([r["steps"] for r in out])),
            "collision_rate": float(np.mean(
                [r["collision_steps"] > 0 for r in out]))}


def eval_self_check(models):
    target = np.array([0.30, 0.10])
    results = {}
    # 正常（误报率）
    normal = []
    for ep in range(3):
        cb = SK.Cerebellum(models, target, [],
                           rng=np.random.default_rng(100 + ep))
        try:
            cb.reset(np.array([0.28, 0.08]),
                     rng=np.random.default_rng(100 + ep))
            normal.append(cb.self_check())
        finally:
            cb.close()
    results["normal"] = {
        "runs": len(normal),
        "false_alarm_rate": float(np.mean(
            [len(r["fails"]) > 0 for r in normal])),
        "report": normal[0]["report"], "steps": normal[0]["steps"]}
    # 故障注入
    faults = {"elbow_limit": {2: ("limit", -0.2, 0.85)},
              "wrist_roll_bias": {4: ("bias", 0.30)},
              "shoulder_limit": {1: ("limit", -0.55, 0.15)}}
    joint_of = {"elbow_limit": "elbow", "wrist_roll_bias": "wrist_roll",
                "shoulder_limit": "shoulder"}
    for name, fault in faults.items():
        cb = SK.Cerebellum(models, target, [], fault=fault,
                           rng=np.random.default_rng(200))
        try:
            cb.reset(np.array([0.28, 0.08]),
                     rng=np.random.default_rng(200))
            r = cb.self_check()
            j = joint_of[name]
            results[name] = {
                "detected": r["report"][j]["status"] in ("warn", "fail"),
                "joint_status": r["report"][j]["status"],
                "joint_detail": r["report"][j], "fails": r["fails"]}
        finally:
            cb.close()
    return results


def eval_hold(models, n=20, seed=10000):
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out, out_dist = [], []
    for ep in range(n):
        cb = SK.Cerebellum(models, target, [],
                           rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(np.array([0.28, 0.08]),
                     rng=np.random.default_rng(seed + ep))
            drag_q = np.array([rng.uniform(-0.9, 0.9),
                               rng.uniform(-0.7, 0.5),
                               rng.uniform(-0.3, 1.3),
                               rng.uniform(-0.5, 1.3),
                               rng.uniform(0.4, 2.6), E.GRIP_OPEN])
            out.append(cb.hold(drag_to_q=drag_q, stiffness=0.6,
                               hold_steps=100))
            out_dist.append(cb.hold(
                stiffness=0.6, hold_steps=120,
                disturb_force=np.array([8.0, 4.0, -4.0])))
        finally:
            cb.close()
    return {"n": n,
            "success_rate": float(np.mean(
                [r["status"] == "success" for r in out])),
            "mean_drift_rad": float(np.mean(
                [r["drift_rad"] for r in out])),
            "disturb_recovery_rate": float(np.mean(
                [r["status"] == "success" for r in out_dist])),
            "mean_max_deviation_rad": float(np.mean(
                [r["max_deviation_rad"] for r in out_dist])),
            "mean_recovery_err_rad": float(np.mean(
                [r["recovery_err_rad"] for r in out_dist]))}


def score(std, dr):
    return std["place_rate"] + dr["place_rate"] \
        - 0.5 * max(0.0, std["collision_rate"] - 0.15) \
        - 0.5 * max(0.0, dr["collision_rate"] - 0.15)


def save(models, metrics):
    with open(os.path.join(HERE, "skill_models_v0.7.pkl"), "wb") as f:
        pickle.dump({"skills": models, "version": "v0.7",
                     "scene": "scene_v05_fixed.xml",
                     "camera": "wrist_camera_v3",
                     "specs": SK.SKILL_SPECS}, f)
    with open(os.path.join(HERE, "metrics_v0.7.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def main():
    t0 = time.time()
    layouts999 = load_layouts("layouts999")
    metrics = {"version": "v0.7", "task": "cerebellum_skill_split_9",
               "scene": "scene_v05_fixed.xml", "camera": "wrist_camera_v3",
               "eval_n": 50, "eval_seed": 999,
               "baseline_v061_single_model": {
                   "standard": {"lift_rate": 0.98, "place_rate": 0.72,
                                "collision_rate": 0.04},
                   "dr": {"lift_rate": 0.98, "place_rate": 0.60,
                          "collision_rate": 0.02}},
               "skill_specs": SK.SKILL_SPECS}

    # ---- 数据
    d = np.load(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"))
    datasets = split_by_skill(d["X"], d["Y"])
    if os.path.exists(os.path.join(HERE, "bc_dataset_v0.7_grasp.npz")):
        dg = np.load(os.path.join(HERE, "bc_dataset_v0.7_grasp.npz"))
        Xg, Yg, Xa, Ya = dg["Xg"], dg["Yg"], dg["Xa"], dg["Ya"]
        kept_g, kept_a = 181, 35
        print(f"复用抓取数据集 ground {len(Xg)} air {len(Xa)}", flush=True)
    else:
        Xg, Yg, kept_g = collect_ground()
        Xa, Ya, kept_a = collect_air()
    datasets["grasp_ground"] = (Xg, Yg)
    datasets["grasp_air"] = (Xa, Ya)
    metrics["expert_demo"] = {"grasp_ground_kept": kept_g,
                              "grasp_air_kept": kept_a}
    np.savez(os.path.join(HERE, "bc_dataset_v0.7_grasp.npz"),
             Xg=Xg, Yg=Yg, Xa=Xa, Ya=Ya)

    def train_all(tag):
        models = {}
        for skill in SK.MODEL_SKILLS:
            if skill not in datasets:
                continue
            X, Y = datasets[skill]
            ts = time.time()
            models[skill] = train_skill(skill, X, Y)
            print(f"[{tag}] {skill}: {len(X)} 样本 obs{X.shape[1]} "
                  f"({time.time()-ts:.0f}s)", flush=True)
        return models

    # place_air 示范需要 models 占位（执行层不用模型）
    if os.path.exists(os.path.join(HERE, "bc_dataset_v0.7_place_air.npz")):
        dp = np.load(os.path.join(HERE, "bc_dataset_v0.7_place_air.npz"))
        Xp, Yp, kept_p = dp["X"], dp["Y"], 144
        print(f"复用 place_air 数据集 {len(Xp)}", flush=True)
    else:
        Xp, Yp, kept_p = collect_place_air({})
    datasets["place_air"] = (Xp, Yp)
    metrics["expert_demo"]["place_air_kept"] = kept_p
    np.savez(os.path.join(HERE, "bc_dataset_v0.7_place_air.npz"),
             X=Xp, Y=Yp)

    def eval_all(models, tag):
        std_res = eval_chain(models, layouts999)
        dr_res = eval_chain(models, layouts999, dr_seed=4242)
        std, dr = T.summary(std_res), T.summary(dr_res)
        print(f"[{tag}] chain std={std}\n[{tag}] chain dr={dr}",
              flush=True)
        metrics[tag] = {"standard_simple_seed999": std,
                        "dr_perturbed_simple_seed999": dr,
                        "skill_stats_standard": skill_stats(std_res),
                        "skill_stats_dr": skill_stats(dr_res),
                        "score": score(std, dr)}
        return std, dr

    if os.environ.get("REUSE_BC") and os.path.exists(
            os.path.join(HERE, "skill_models_v0.7.pkl")):
        models = SK.load_skill_models()
        print("复用 BC 模型", flush=True)
    else:
        models = train_all("bc")
        save(models, metrics)
    std, dr = eval_all(models, "bc")
    best = (score(std, dr), models, "bc")
    save(models, metrics)

    # ---- DAgger 两轮（抓取/空中放置每轮，链技能第一轮）
    for rnd in range(1, 2):
        print(f"v0.7 DAgger 第 {rnd} 轮...", flush=True)
        for mode, skill in [("ground", "grasp_ground"),
                            ("air", "grasp_air")]:
            Xd, Yd = dagger_grasp(models, mode, n=60, seed=4000 + rnd)
            X, Y = datasets[skill]
            datasets[skill] = (np.vstack([X, Xd]), np.vstack([Y, Yd]))
            print(f"  {skill} +{len(Xd)} 样本", flush=True)
        Xd, Yd = dagger_place_air(models, n=50, seed=5000 + rnd)
        X, Y = datasets["place_air"]
        datasets["place_air"] = (np.vstack([X, Xd]), np.vstack([Y, Yd]))
        print(f"  place_air +{len(Xd)} 样本", flush=True)
        if False:
            chain_data = dagger_chain(models, n=50, seed=6000)
            for skill, (Xd, Yd) in chain_data.items():
                if len(Xd):
                    X, Y = datasets[skill]
                    datasets[skill] = (np.vstack([X, Xd]),
                                       np.vstack([Y, Yd]))
                    print(f"  {skill} +{len(Xd)} 样本", flush=True)
        np.savez(os.path.join(HERE, "bc_dataset_v0.7_dagger.npz"),
                 **{f"{s}_X": datasets[s][0] for s in datasets},
                 **{f"{s}_Y": datasets[s][1] for s in datasets})
        for skill in ("grasp_ground", "grasp_air", "place_air"):
            X, Y = datasets[skill]
            ts = time.time()
            models[skill] = train_skill(skill, X, Y)
            print(f"[dagger{rnd}] {skill}: {len(X)} 样本 "
                  f"({time.time()-ts:.0f}s)", flush=True)
        save(models, metrics)
        std, dr = eval_all(models, f"dagger{rnd}")
        if score(std, dr) > best[0]:
            best = (score(std, dr), models, f"dagger{rnd}")
        save(best[1], metrics)
        print(f"第 {rnd} 轮 score={score(std, dr):.3f} "
              f"best={best[0]:.3f} ({best[2]})", flush=True)

    models = best[1]
    metrics["best"] = best[2]
    # ---- 各技能单独评估
    print("各技能单独评估...", flush=True)
    metrics["grasp_ground_eval"] = eval_grasp(models, "ground")
    print("grasp_ground", metrics["grasp_ground_eval"], flush=True)
    metrics["grasp_air_eval"] = eval_grasp(models, "air")
    print("grasp_air", metrics["grasp_air_eval"], flush=True)
    metrics["place_air_eval"] = eval_place_air(models)
    print("place_air", metrics["place_air_eval"], flush=True)
    metrics["home_eval"] = eval_home(models)
    print("home", metrics["home_eval"], flush=True)
    metrics["hold_eval"] = eval_hold(models)
    print("hold", metrics["hold_eval"], flush=True)
    metrics["self_check_eval"] = eval_self_check(models)
    print("self_check", json.dumps(metrics["self_check_eval"],
                                   ensure_ascii=False), flush=True)
    metrics["train_minutes"] = (time.time() - t0) / 60
    save(models, metrics)
    print(f"done {(time.time()-t0)/60:.1f}min best={best[2]}", flush=True)


if __name__ == "__main__":
    main()
