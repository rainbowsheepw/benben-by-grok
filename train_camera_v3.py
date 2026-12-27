"""相机 v3 DAgger 微调：v0.6 策略在 v3 观测下 DR 档搬运 54%->50%，
1-2 轮 DAgger（v3 视觉 + 域随机化采集）恢复，产出 bc_policy_v0.6.1.pkl。
聚合原 v0.6 数据集（观测为位置估计，v2/v3 分布基本一致）+ v3 新采集。
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v05_fixed.xml"
import json
import pickle
import numpy as np
import train_v05 as T
import train_v06 as M
import env_v05 as V
import layout_simple as L
import domain_randomization_v3 as DR3
from wrist_camera_v3 import VisionTrackerV3
from finalize_v06 import load_layouts

T.VisionTracker = VisionTrackerV3
M.DR = DR3
HERE = os.path.dirname(os.path.abspath(__file__))


def score(std, dr):
    return std["place_rate"] + dr["place_rate"] \
        - 0.5 * max(0.0, std["collision_rate"] - 0.15) \
        - 0.5 * max(0.0, dr["collision_rate"] - 0.15)


def evaluate(policy, sx, sy, layouts):
    std = T.summary(M.evaluate_layouts(policy, sx, sy, layouts))
    dr = T.summary(M.evaluate_dr(policy, sx, sy, layouts))
    print(f"std={std}\ndr={dr}", flush=True)
    return std, dr


def main():
    layouts999 = load_layouts("layouts999")
    with open(os.path.join(HERE, "metrics_camera_v3.json")) as f:
        metrics = json.load(f)
    base = metrics["v06_policy_on_v3"]
    best_score = score(base["standard_simple_seed999"],
                       base["dr_perturbed_simple_seed999"])
    print(f"基线 v0.6@v3 score={best_score:.3f}", flush=True)

    d = np.load(os.path.join(HERE, "bc_dataset_v0.6_dagger.npz"))
    X, Y = d["X"], d["Y"]
    with open(os.path.join(HERE, "bc_policy_v0.6.pkl"), "rb") as f:
        ckpt = pickle.load(f)
    cur = (ckpt["policy"], ckpt["scaler_x"], ckpt["scaler_y"])
    V.random_layout_v05 = lambda rng, n_obstacles=None: \
        L.simple_layout(rng, n_obstacles=n_obstacles)

    for rnd in range(1, 3):
        L.set_level(min(rnd + 1, 3))
        print(f"v3 DAgger 第 {rnd} 轮采集...", flush=True)
        Xd, Yd = M.dagger_collect_dr(cur[0], cur[1], cur[2],
                                     n=70, seed=740 + rnd)
        X = np.vstack([X, Xd]); Y = np.vstack([Y, Yd])
        np.savez(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"),
                 X=X, Y=Y)
        pol, nsx, nsy = T.train(X, Y)
        std, dr = evaluate(pol, nsx, nsy, layouts999)
        s = score(std, dr)
        metrics[f"dagger{rnd}_v3"] = {
            "standard_simple_seed999": std,
            "dr_perturbed_simple_seed999": dr, "score": s,
            "dataset_size": int(len(X))}
        print(f"第 {rnd} 轮 score={s:.3f} (best {best_score:.3f})",
              flush=True)
        if s > best_score:
            best_score = s
            cur = (pol, nsx, nsy)
            with open(os.path.join(HERE, "bc_policy_v0.6.1.pkl"), "wb") as f:
                pickle.dump({"policy": pol, "scaler_x": nsx,
                             "scaler_y": nsy,
                             "expert_params": T.EXPERT_PARAMS,
                             "scene": "scene_v05_fixed.xml",
                             "camera": "wrist_camera_v3",
                             "base": "bc_policy_v0.6.pkl + v3 DAgger"},
                            f)
            metrics["best"] = f"dagger{rnd}_v3 -> bc_policy_v0.6.1.pkl"
            print("已保存 bc_policy_v0.6.1.pkl", flush=True)
        if std["place_rate"] >= 0.54 and dr["place_rate"] >= 0.54:
            print("双档搬运均 >=54%，停止", flush=True)
            break
    with open(os.path.join(HERE, "metrics_camera_v3.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("done", flush=True)


if __name__ == "__main__":
    main()
