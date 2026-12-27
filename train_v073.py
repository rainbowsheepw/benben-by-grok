"""笨笨 v0.7.3 失败态 DAgger 补采 + 重训（RL 暂不上）。

分布（全部在 scene_v073 横纹垫 + 腕部视觉 v4 下采集）：
- grasp_ground：随机结束位姿 60 集 + 现实场景 60 集
  （杂物/尺寸 28-44mm/随机 yaw/靠边，DR 一半），当前模型
  闭环跑，专家 ExpertGraspGround 同步阶段出纠错标签。
- 组合链累积误差：80 集完整链（一半 DR 含垫 mu 随机化），
  search/carry/place 专家标签（train_v071.expert_label），
  grasp 阶段标签并入 grasp_ground。
- grasp_air：60 集随机结束位姿，专家 ExpertGraspAir 标签。
聚合：原数据集 + 新 DAgger x3（grasp）/x2（链技能）重训
(320,320)。模型 skill_models_v0.7.3.pkl，旧文件不删。
运行时只用腕部视觉+本体感知，专家标签可用真值。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import pickle
import time

import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v072 as SK2
import skills_v073 as SK3
import layout_simple as L
from train_grasp_v2 import train_big
from train_v071 import expert_label

HERE = os.path.dirname(os.path.abspath(__file__))


def set_cube_half(half):
    SK2._set_geom_size(E.MODEL.geom("cube_geom").id,
                       np.full(3, half))
    mujoco.mj_setConst(E.MODEL, E.DATA)


def collect_grasp_ground(models, n_std=60, n_real=60, seed=41000):
    rng = np.random.default_rng(seed)
    X, Y, stats = [], [], {"eps": 0, "held": 0}
    for ep in range(n_std + n_real):
        real = ep >= n_std
        cube_xy, target, obstacles = L.simple_layout(rng)
        half = 0.018
        yaw = 0.0
        if real:
            if ep % 3 == 0:
                th = rng.uniform(-0.7, 0.7)
                cube_xy = np.array([0.37 * np.cos(th),
                                    0.37 * np.sin(th)])
            half = float(rng.uniform(0.014, 0.022))
            yaw = float(rng.uniform(-np.pi, np.pi))
            # 杂物：额外 1-2 个障碍（不压方块/目标）
            for _ in range(int(rng.integers(1, 3))):
                xy = cube_xy + rng.normal(0, 0.13, 2)
                if np.linalg.norm(xy - cube_xy) > 0.11 \
                        and np.linalg.norm(xy - target) > 0.11 \
                        and 0.15 < np.linalg.norm(xy) < 0.42:
                    obstacles = obstacles + [{
                        "xy": xy, "h": float(rng.uniform(0.04, 0.12)),
                        "r": float(rng.uniform(0.025, 0.05)),
                        "type": "box"}]
        end_pose = G.sample_end_pose(rng)
        dr = SK3.sample_dr_v073(rng) if ep % 2 else None
        ex = G.ExpertGraspGround(obstacles, end_pose)

        def record(step, stage, dq, cb, vision, obs):
            if step % 2 == 0 and obs is not None and len(obs) == 51:
                if stage in ex.STAGES:
                    ex.stage = ex.STAGES.index(stage)
                ex.t_stage = cb.t_stage
                ex.grasp_point = E.cube_pos()
                label, _, _ = ex.step()
                X.append(np.asarray(obs, float))
                Y.append(label)

        cb = SK3.CerebellumV073(
            models, target, obstacles, dr=dr, record=record,
            rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            if real:
                set_cube_half(half)
                E.DATA.qpos[6:9] = [cube_xy[0], cube_xy[1], half]
                E.DATA.qpos[9:13] = [np.cos(yaw / 2), 0, 0,
                                     np.sin(yaw / 2)]
                mujoco.mj_forward(E.MODEL, E.DATA)
            cb.search_observe()
            cb.grasp_ground(end_pose=end_pose)
            stats["eps"] += 1
            stats["held"] += bool(E.cube_pos()[2] > 0.055)
        finally:
            cb.close()
            set_cube_half(0.018)
        if (ep + 1) % 30 == 0:
            print(f"grasp_ground dagger {ep+1} samples={len(X)} "
                  f"held={stats['held']}/{stats['eps']}", flush=True)
    return np.array(X), np.array(Y), stats


def collect_grasp_air(models, n=60, seed=42000):
    rng = np.random.default_rng(seed)
    X, Y, stats = [], [], {"eps": 0, "held": 0}
    target = np.array([0.30, 0.10])
    for ep in range(n):
        end_pose = G.sample_end_pose(rng)
        ac = G.sample_air_cube(rng)
        dr = SK3.sample_dr_v073(rng) if ep % 2 else None
        ex = G.ExpertGraspAir(end_pose)

        def record(step, stage, dq, cb, vision, obs):
            if step % 2 == 0 and obs is not None and len(obs) == 51:
                if stage in ex.STAGES:
                    ex.stage = ex.STAGES.index(stage)
                ex.t_stage = cb.t_stage
                label, _, _ = ex.step()
                X.append(np.asarray(obs, float))
                Y.append(label)

        cb = SK3.CerebellumV073(
            models, target, [], dr=dr, record=record,
            rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(seed + ep))
            cb.grasp_air(end_pose=end_pose, air_cube=ac)
            stats["eps"] += 1
            stats["held"] += bool(E.cube_pos()[2] > 0.055)
        finally:
            cb.close()
        if (ep + 1) % 30 == 0:
            print(f"grasp_air dagger {ep+1} samples={len(X)} "
                  f"held={stats['held']}/{stats['eps']}", flush=True)
    return np.array(X), np.array(Y), stats


def collect_chain(models, n=80, seed=43000):
    rng = np.random.default_rng(seed)
    data = {s: ([], []) for s in
            ["search_observe", "carry_avoid", "place_ground",
             "grasp_ground"]}
    stats = {"eps": 0, "lifted": 0, "placed": 0}
    stage_skill = {"search": "search_observe", "carry": "carry_avoid",
                   "place": "place_ground", "open": "place_ground",
                   "retreat": "place_ground"}
    for ep in range(n):
        cube_xy, target, obstacles = L.simple_layout(rng)
        dr = SK3.sample_dr_v073(rng) if ep % 2 else None
        seg = {"stage": None, "t": 0, "carry_from": None}
        end_pose = G.carry_ready_end_pose(cube_xy)
        ex_g = G.ExpertGraspGround(obstacles, end_pose)

        def record(step, stage, dq, cb, vision, obs):
            if obs is None or step % 2 != 0:
                return
            if stage in stage_skill and len(obs) == 47:
                if stage != seg["stage"]:
                    seg["stage"], seg["t"] = stage, 0
                    if stage == "carry":
                        seg["carry_from"] = E.tip_pos()
                seg["t"] += 1
                label = expert_label(target, obstacles, stage,
                                     seg["t"], seg["carry_from"],
                                     cb.attempts)
                skill = stage_skill[stage]
                data[skill][0].append(np.asarray(obs, float))
                data[skill][1].append(label)
            elif stage in ex_g.STAGES and len(obs) == 51:
                ex_g.stage = ex_g.STAGES.index(stage)
                ex_g.t_stage = cb.t_stage
                ex_g.grasp_point = E.cube_pos()
                label, _, _ = ex_g.step()
                data["grasp_ground"][0].append(
                    np.asarray(obs, float))
                data["grasp_ground"][1].append(label)

        r = SK3.run_episode_v073(
            models, cube_xy, target, obstacles,
            rng=np.random.default_rng(seed + ep), dr=dr,
            record=record, finish_home=False)
        stats["eps"] += 1
        stats["lifted"] += bool(r["lifted"])
        stats["placed"] += bool(r["placed"])
        if (ep + 1) % 20 == 0:
            print(f"chain dagger {ep+1} "
                  + " ".join(f"{s}={len(v[0])}"
                             for s, v in data.items())
                  + f" lift={stats['lifted']} "
                    f"placed={stats['placed']}", flush=True)
    out = {s: (np.array(v[0]), np.array(v[1]))
           for s, v in data.items()}
    return out, stats


def main():
    t0 = time.time()
    models = SK.load_skill_models("skill_models_v0.7.1.pkl")
    Xg, Yg, sg = collect_grasp_ground(models)
    Xa, Ya, sa = collect_grasp_air(models)
    chain, sc = collect_chain(models)
    np.savez(os.path.join(HERE, "bc_dataset_v0.7.3_dagger.npz"),
             grasp_ground_X=Xg, grasp_ground_Y=Yg,
             grasp_air_X=Xa, grasp_air_Y=Ya,
             **{f"chain_{s}_X": v[0] for s, v in chain.items()},
             **{f"chain_{s}_Y": v[1] for s, v in chain.items()})
    log = {"collect": {"grasp_ground": sg, "grasp_air": sa,
                       "chain": sc},
           "samples": {"grasp_ground": len(Xg), "grasp_air": len(Xa),
                       **{f"chain_{s}": len(v[0])
                          for s, v in chain.items()}}}
    print("collect done", json.dumps(log), flush=True)

    def save(tag):
        with open(os.path.join(HERE, "skill_models_v0.7.3.pkl"),
                  "wb") as f:
            pickle.dump({"skills": models, "version": "v0.7.3",
                         "scene": "scene_v073.xml",
                         "camera": "wrist_camera_v4",
                         "specs": SK2.SKILL_SPECS_V072,
                         "runtime": "skills_v073.CerebellumV073",
                         "stage": tag}, f)

    # grasp_ground: fix 数据集 + 新 DAgger(独立+链) x3
    d = np.load(os.path.join(HERE, "bc_dataset_v0.7_fix.npz"))
    Xnew = np.vstack([Xg, chain["grasp_ground"][0]])
    Ynew = np.vstack([Yg, chain["grasp_ground"][1]])
    Xa_ = np.vstack([d["grasp_ground_X"]] + [Xnew] * 3)
    Ya_ = np.vstack([d["grasp_ground_Y"]] + [Ynew] * 3)
    models["grasp_ground"] = train_big(Xa_, Ya_, hidden=(320, 320),
                                       max_iter=220)
    log["grasp_ground_train"] = len(Xa_)
    save("grasp_ground")
    print("grasp_ground trained", len(Xa_), flush=True)

    # grasp_air: air_v3 + 新 x3
    d = np.load(os.path.join(HERE, "bc_dataset_v0.7_air_v3.npz"))
    Xa_ = np.vstack([d["X"]] + [Xa] * 3)
    Ya_ = np.vstack([d["Y"]] + [Ya] * 3)
    models["grasp_air"] = train_big(Xa_, Ya_, hidden=(320, 320),
                                    max_iter=220)
    log["grasp_air_train"] = len(Xa_)
    save("grasp_air")
    print("grasp_air trained", len(Xa_), flush=True)

    # search/carry/place: v0.6.1 阶段切分 + v0.7.1 dagger + 链 x2
    d = np.load(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"))
    X, Y = d["X"], d["Y"]
    stage = X[:, 38:47].argmax(1)
    base = {"search_observe": stage == 0,
            "carry_avoid": stage == 5,
            "place_ground": np.isin(stage, [6, 7, 8])}
    d71 = np.load(os.path.join(HERE, "bc_dataset_v0.7.1_dagger.npz"))
    for skill in ("search_observe", "carry_avoid", "place_ground"):
        Xc, Yc = chain[skill]
        parts_X = [X[base[skill]], d71[f"{skill}_X"], Xc, Xc]
        parts_Y = [Y[base[skill]], d71[f"{skill}_Y"], Yc, Yc]
        Xa_ = np.vstack(parts_X)
        Ya_ = np.vstack(parts_Y)
        models[skill] = train_big(Xa_, Ya_, hidden=(320, 320),
                                  max_iter=220)
        log[f"{skill}_train"] = len(Xa_)
        save(skill)
        print(skill, "trained", len(Xa_), flush=True)

    log["total_s"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "train_v073_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(log, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
