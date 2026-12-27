"""grasp_air 专项修复：专家示范课程化（结束位姿半数近距）+
保留夹住样本 + DAgger 两轮。专家本身 DR 下成功率低，
故扩大示范量并以 held 为保留标准学接近/闭合。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import time
import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import skills_v07 as SK
import domain_randomization_v3 as DR3
from train_grasp_v2 import train_big, save_models
from fix_skills_v07 import eval_grasp_search, dagger_grasp_search
from train_v07 import _vision

HERE = os.path.dirname(os.path.abspath(__file__))


def collect_air_v2(n_attempts=600, seed=31000):
    rng = np.random.default_rng(seed)
    X, Y, kept, strict = [], [], 0, 0
    target = np.array([0.30, 0.10])
    for ep in range(n_attempts):
        ac = G.sample_air_cube(rng)
        if ep % 2 == 0:  # 近距结束位姿（课程）
            end_pose = {"pos": ac["pos"] + np.array(
                [rng.normal(0, 0.03), rng.normal(0, 0.03),
                 rng.uniform(0.02, 0.08)]),
                "pitch_deg": float(rng.uniform(45, 70))}
        else:
            end_pose = G.sample_end_pose(rng)
        dr = DR3.sample_dr(rng) if ep % 3 else None
        if dr:
            DR3.apply_physics(dr)
        try:
            q_des = V.reset_v05(ac["pos"][:2], target, [],
                                rng=np.random.default_rng(seed + ep))
            # 先到观测位（与技能链一致）
            for t in range(45):
                dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH,
                             gain_p=0.5, max_dq=0.05)
                dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5],
                                -0.08, 0.08)
                q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
                q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18,
                                E.DATA.qpos[:6] + 0.18)
                E.DATA.ctrl[:6] = q_des
                hold0 = G.AirHold(ac)
                for _ in range(E.STEPS_PER_CTRL):
                    hold0.apply(dt=E.MODEL.opt.timestep)
                    mujoco.mj_step(E.MODEL, E.DATA)
            hold = G.AirHold(ac)
            vision = _vision(target, [], dr)
            vision.plane_fusion = False
            ex = G.ExpertGraspAir(end_pose)
            ep_X, ep_Y = [], []
            for step in range(800):
                hold.apply()
                dq, name, done = ex.step()
                if name == "move_end":
                    hold.release()
                    dq[5] = -0.025 if E.DATA.qpos[5] > E.GRIP_CLOSE \
                        else 0.0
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
            if cube[2] > 0.055:
                X.extend(ep_X)
                Y.extend(ep_Y)
                kept += 1
                if np.linalg.norm(cube - end_pose["pos"]) < 0.06:
                    strict += 1
        finally:
            if dr:
                DR3.restore_physics()
        if (ep + 1) % 100 == 0:
            print(f"air 示范 {ep+1}/{n_attempts} held保留 {kept} "
                  f"严格成功 {strict}", flush=True)
    print(f"air 专家 held {kept}/{n_attempts} strict {strict} "
          f"样本 {len(X)}", flush=True)
    return np.array(X), np.array(Y)


def main():
    models = SK.load_skill_models()
    X, Y = collect_air_v2()
    f = np.load(os.path.join(HERE, "bc_dataset_v0.7_fix.npz"))
    X = np.vstack([X, f["grasp_air_X"]])
    Y = np.vstack([Y, f["grasp_air_Y"]])
    np.savez_compressed(os.path.join(HERE, "bc_dataset_v0.7_air_v3.npz"),
                        X=X, Y=Y)
    log = {}
    for rnd in range(3):
        t0 = time.time()
        models["grasp_air"] = train_big(X, Y, hidden=(256, 256),
                                        max_iter=320)
        print(f"[air rnd{rnd}] 训练 {len(X)} 样本 "
              f"{time.time()-t0:.0f}s", flush=True)
        save_models(models)
        log[f"rnd{rnd}"] = eval_grasp_search(models, "air")
        print(f"air rnd{rnd}", json.dumps(log[f"rnd{rnd}"]), flush=True)
        if rnd < 2:
            Xd, Yd = dagger_grasp_search(models, "air", n=70,
                                         seed=22000 + rnd * 1000)
            X = np.vstack([X, Xd, Xd])
            Y = np.vstack([Y, Yd, Yd])
            print(f"[air dagger{rnd+1}] +{len(Xd)}x2 -> {len(X)}",
                  flush=True)
    with open(os.path.join(HERE, "train_air_v2_log.json"), "w") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(log))


if __name__ == "__main__":
    main()
