"""v0.7 弱技能修复：grasp_ground/grasp_air/place_air。

诊断：BC 首版模型小(192/160)+140 iter 欠拟合，grasp 从 search
观测位出发（训练从 reset 位出发）分布偏移，组合链抓取全失败；
place_air 到达误差 ~7cm。修复：更大模型(256)+更长训练、
DAgger 闭环聚合（从 search 位出发、DR 开启）、多轮评估择优。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import time
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E
import env_v05 as V
import layout_simple as L
import grasp_v07 as G
import skills_v07 as SK
import domain_randomization_v3 as DR3
import train_v07 as TR

HERE = os.path.dirname(os.path.abspath(__file__))


def train_big(skill, X, Y):
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    pol = MLPRegressor(hidden_layer_sizes=(256, 256), activation="relu",
                       solver="adam", learning_rate_init=1e-3,
                       max_iter=350, random_state=0,
                       early_stopping=True, batch_size=256)
    pol.fit(Xs, Ys)
    return {"policy": pol, "scaler_x": sx, "scaler_y": sy,
            "n_samples": int(len(X)), "hidden": (256, 256),
            "obs_dim": int(X.shape[1])}


def eval_grasp_search(models, mode, n=30, seed=7100):
    """真实链路：先 search_observe 再抓取。"""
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
            cb.search_observe(air=(mode == "air"))
            r = cb.grasp_ground(end_pose=end_pose) if mode == "ground" \
                else cb.grasp_air(end_pose=end_pose, air_cube=ac)
            cube = E.cube_pos()
            out.append({
                "ok": bool(np.linalg.norm(cube - end_pose["pos"]) < 0.06
                           and cube[2] > 0.055),
                "held": bool(cube[2] > 0.055),
                "err": float(np.linalg.norm(cube - end_pose["pos"]))})
        finally:
            cb.close()
    return {"n": n, "success": float(np.mean([o["ok"] for o in out])),
            "held": float(np.mean([o["held"] for o in out])),
            "mean_err_cm": float(np.mean([o["err"] for o in out]) * 100)}


def eval_place_air(models, n=30, seed=7200):
    rng = np.random.default_rng(seed)
    out = []
    for ep in range(n):
        pose = G.sample_end_pose(rng)
        cube_pos = np.array([rng.uniform(0.22, 0.32),
                             rng.uniform(-0.12, 0.12), 0.17])
        cb = SK.Cerebellum(models, np.array([0.30, 0.10]), [],
                           rng=np.random.default_rng(seed + ep))
        try:
            TR.setup_holding(cb, cube_pos,
                             np.random.default_rng(seed + ep))
            r = cb.place_air(pose, takeaway_after=60)
            out.append(r)
        finally:
            cb.close()
    return {"n": n,
            "success": float(np.mean([r["status"] == "success"
                                      for r in out])),
            "mean_arrival_cm": float(np.mean(
                [r["arrival_err_est_m"] for r in out]) * 100),
            "mean_hold_std_mm": float(np.mean(
                [r["hold_std_m"] for r in out]) * 1000)}


def dagger_grasp_search(models, mode, n=70, seed=8000):
    """闭环 DAgger：search 后抓取，专家标签聚合。"""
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
        ex = G.ExpertGraspGround(obstacles, end_pose) \
            if mode == "ground" else G.ExpertGraspAir(end_pose)

        def record(step, stage_name, dq, cb, vision, o):
            if step % 2 == 0 and o is not None and len(o) == 51:
                ex.stage = ex.STAGES.index(stage_name) \
                    if stage_name in ex.STAGES else ex.stage
                ex.t_stage = cb.t_stage
                if mode == "ground":
                    ex.grasp_point = E.cube_pos()
                label, _, _ = ex.step()
                X.append(o)
                Y.append(label)

        cb = SK.Cerebellum(models, tgt, obstacles,
                           dr=DR3.sample_dr(rng), record=record,
                           rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(cube_xy, rng=np.random.default_rng(seed + ep))
            cb.search_observe(air=(mode == "air"))
            if mode == "ground":
                cb.grasp_ground(end_pose=end_pose)
            else:
                cb.grasp_air(end_pose=end_pose, air_cube=ac)
        finally:
            cb.close()
    return np.array(X), np.array(Y)


def save_models(models):
    import pickle
    with open(os.path.join(HERE, "skill_models_v0.7.pkl"), "wb") as f:
        pickle.dump({"skills": models, "version": "v0.7",
                     "scene": "scene_v05_fixed.xml",
                     "camera": "wrist_camera_v3",
                     "specs": SK.SKILL_SPECS}, f)


def main():
    models = SK.load_skill_models()
    dg = np.load(os.path.join(HERE, "bc_dataset_v0.7_grasp.npz"))
    dp = np.load(os.path.join(HERE, "bc_dataset_v0.7_place_air.npz"))
    datasets = {"grasp_ground": (dg["Xg"], dg["Yg"]),
                "grasp_air": (dg["Xa"], dg["Ya"]),
                "place_air": (dp["X"], dp["Y"])}
    log = {}
    for skill in datasets:
        X, Y = datasets[skill]
        t0 = time.time()
        models[skill] = train_big(skill, X, Y)
        print(f"[big-bc] {skill} {len(X)} 样本 {time.time()-t0:.0f}s",
              flush=True)
    save_models(models)
    log["big_bc"] = {
        "grasp_ground": eval_grasp_search(models, "ground"),
        "grasp_air": eval_grasp_search(models, "air"),
        "place_air": eval_place_air(models)}
    print("big_bc", json.dumps(log["big_bc"]), flush=True)

    for rnd in range(1, 4):
        for skill, mode in (("grasp_ground", "ground"),
                            ("grasp_air", "air")):
            Xd, Yd = dagger_grasp_search(models, mode, n=70,
                                         seed=8000 + rnd * 1000)
            X, Y = datasets[skill]
            datasets[skill] = (np.vstack([X, Xd]), np.vstack([Y, Yd]))
            t0 = time.time()
            models[skill] = train_big(skill, *datasets[skill])
            print(f"[dagger{rnd}] {skill} +{len(Xd)} -> "
                  f"{len(datasets[skill][0])} {time.time()-t0:.0f}s",
                  flush=True)
        Xd, Yd = TR.dagger_place_air(models, n=60, seed=9000 + rnd * 100)
        X, Y = datasets["place_air"]
        datasets["place_air"] = (np.vstack([X, Xd]), np.vstack([Y, Yd]))
        models["place_air"] = train_big("place_air",
                                        *datasets["place_air"])
        print(f"[dagger{rnd}] place_air +{len(Xd)}", flush=True)
        save_models(models)
        log[f"dagger{rnd}"] = {
            "grasp_ground": eval_grasp_search(models, "ground"),
            "grasp_air": eval_grasp_search(models, "air"),
            "place_air": eval_place_air(models)}
        print(f"dagger{rnd}", json.dumps(log[f"dagger{rnd}"]), flush=True)
        np.savez_compressed(
            os.path.join(HERE, "bc_dataset_v0.7_fix.npz"),
            **{f"{k}_X": v[0] for k, v in datasets.items()},
            **{f"{k}_Y": v[1] for k, v in datasets.items()})
    with open(os.path.join(HERE, "fix_skills_v07_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(log, ensure_ascii=False))


if __name__ == "__main__":
    main()
