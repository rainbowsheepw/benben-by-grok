"""v0.7 抓取技能 v2 数据增强。

诊断：grasp_ground 专家示范仅 26k、hover 阶段样本占比低，
从 search 位出发分布偏移，BC 0%、DAgger1 后 13%。
v0.6.1 数据集 237k 含 hover/descend/close/lift 全阶段成功轨迹，
将其切分并补结束位姿特征（组合链默认 carry-ready 位姿：
方块上方 0.17m、pitch68°，由观测中 cube/tip 推导）作为
grasp_ground 主数据，再混入随机结束位姿专家示范学 move_end。
place_air 同理混入 carry 阶段数据（目标区上方交接位姿近似）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import pickle
import time
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import skills_v07 as SK
from fix_skills_v07 import eval_grasp_search, eval_place_air, \
    dagger_grasp_search
import train_v07 as TR

HERE = os.path.dirname(os.path.abspath(__file__))


def train_big(X, Y, hidden=(320, 320), max_iter=300):
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    pol = MLPRegressor(hidden_layer_sizes=hidden, activation="relu",
                       solver="adam", learning_rate_init=1e-3,
                       max_iter=max_iter, random_state=0,
                       early_stopping=True, batch_size=256)
    pol.fit(Xs, Ys)
    return {"policy": pol, "scaler_x": sx, "scaler_y": sy,
            "n_samples": int(len(X)), "hidden": hidden,
            "obs_dim": int(X.shape[1])}


def save_models(models):
    with open(os.path.join(HERE, "skill_models_v0.7.pkl"), "wb") as f:
        pickle.dump({"skills": models, "version": "v0.7",
                     "scene": "scene_v05_fixed.xml",
                     "camera": "wrist_camera_v3",
                     "specs": SK.SKILL_SPECS}, f)


def augment_end_feat(X, mode):
    tip = X[:, 6:9]
    if mode == "grasp":
        cube = X[:, 9:12]
        end = np.column_stack([cube[:, 0] - tip[:, 0],
                               cube[:, 1] - tip[:, 1],
                               0.17 - tip[:, 2],
                               np.full(len(X), np.radians(68))])
    else:  # place_air: 目标区上方
        tgt = X[:, 12:14]
        end = np.column_stack([tgt[:, 0] - tip[:, 0],
                               tgt[:, 1] - tip[:, 1],
                               0.17 - tip[:, 2],
                               np.full(len(X), np.radians(68))])
    return np.hstack([X, end])


def main():
    models = SK.load_skill_models()
    d = np.load(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"))
    X, Y = d["X"], d["Y"]
    stage = X[:, 38:47].argmax(1)
    print("v0.6.1 数据", X.shape, "stage counts",
          np.bincount(stage, minlength=9), flush=True)
    # grasp_ground: hover1 descend2 close3 lift4
    m = np.isin(stage, [1, 2, 3, 4])
    Xg_aug, Yg_aug = augment_end_feat(X[m], "grasp"), Y[m]
    fix_path = os.path.join(HERE, "bc_dataset_v0.7_fix.npz")
    if os.path.exists(fix_path):
        f = np.load(fix_path)
        Xg_r, Yg_r = f["grasp_ground_X"], f["grasp_ground_Y"]
        Xa_r, Ya_r = f["grasp_air_X"], f["grasp_air_Y"]
        Xp_r, Yp_r = f["place_air_X"], f["place_air_Y"]
    else:
        dg = np.load(os.path.join(HERE, "bc_dataset_v0.7_grasp.npz"))
        dp = np.load(os.path.join(HERE, "bc_dataset_v0.7_place_air.npz"))
        Xg_r, Yg_r, Xa_r, Ya_r = dg["Xg"], dg["Yg"], dg["Xa"], dg["Ya"]
        Xp_r, Yp_r = dp["X"], dp["Y"]
    Xg = np.vstack([Xg_aug, Xg_r, Xg_r])
    Yg = np.vstack([Yg_aug, Yg_r, Yg_r])
    print(f"grasp_ground 训练集 {len(Xg)} (aug {len(Xg_aug)} + "
          f"随机结束位姿 {len(Xg_r)}x2)", flush=True)
    t0 = time.time()
    models["grasp_ground"] = train_big(Xg, Yg)
    print(f"grasp_ground 训练 {time.time()-t0:.0f}s", flush=True)
    # place_air: carry5 增强 + 随机交接 x3
    m2 = stage == 5
    Xp_aug, Yp_aug = augment_end_feat(X[m2], "place"), Y[m2]
    Xp = np.vstack([Xp_aug, Xp_r, Xp_r, Xp_r])
    Yp = np.vstack([Yp_aug, Yp_r, Yp_r, Yp_r])
    print(f"place_air 训练集 {len(Xp)}", flush=True)
    t0 = time.time()
    models["place_air"] = train_big(Xp, Yp, hidden=(256, 256))
    print(f"place_air 训练 {time.time()-t0:.0f}s", flush=True)
    save_models(models)
    log = {"v2_aug": {
        "grasp_ground": eval_grasp_search(models, "ground"),
        "place_air": eval_place_air(models)}}
    print("v2_aug", json.dumps(log["v2_aug"]), flush=True)
    # DAgger 两轮 grasp_ground + place_air
    datasets = {"grasp_ground": (Xg, Yg), "place_air": (Xp, Yp)}
    for rnd in range(1, 3):
        Xd, Yd = dagger_grasp_search(models, "ground", n=70,
                                     seed=11000 + rnd * 1000)
        X0, Y0 = datasets["grasp_ground"]
        datasets["grasp_ground"] = (np.vstack([X0, Xd, Xd]),
                                    np.vstack([Y0, Yd, Yd]))
        models["grasp_ground"] = train_big(*datasets["grasp_ground"])
        print(f"[v2 dagger{rnd}] grasp_ground +{len(Xd)}x2", flush=True)
        Xd, Yd = TR.dagger_place_air(models, n=60, seed=12000 + rnd * 100)
        X0, Y0 = datasets["place_air"]
        datasets["place_air"] = (np.vstack([X0, Xd, Xd]),
                                 np.vstack([Y0, Yd, Yd]))
        models["place_air"] = train_big(*datasets["place_air"],
                                        hidden=(256, 256))
        print(f"[v2 dagger{rnd}] place_air +{len(Xd)}x2", flush=True)
        save_models(models)
        log[f"v2_dagger{rnd}"] = {
            "grasp_ground": eval_grasp_search(models, "ground"),
            "place_air": eval_place_air(models)}
        print(f"v2_dagger{rnd}", json.dumps(log[f"v2_dagger{rnd}"]),
              flush=True)
    with open(os.path.join(HERE, "train_grasp_v2_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(log, ensure_ascii=False))


if __name__ == "__main__":
    main()
