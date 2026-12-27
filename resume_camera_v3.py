"""恢复 v3 DAgger 第2轮：运行时重启中断训练，数据集已保存
(bc_dataset_v0.6.1_dagger.npz, 237367样本)，只重跑训练+评估。"""
import os
os.environ["BENBEN_SCENE"] = "scene_v05_fixed.xml"
import json
import pickle
import numpy as np
import train_v05 as T
import train_v06 as M
import domain_randomization_v3 as DR3
from wrist_camera_v3 import VisionTrackerV3
from finalize_v06 import load_layouts
from train_camera_v3 import score, evaluate

T.VisionTracker = VisionTrackerV3
M.DR = DR3
HERE = os.path.dirname(os.path.abspath(__file__))

d = np.load(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"))
X, Y = d["X"], d["Y"]
print(f"dataset {X.shape}, training...", flush=True)
pol, sx, sy = T.train(X, Y)
layouts999 = load_layouts("layouts999")
std, dr = evaluate(pol, sx, sy, layouts999)
s = score(std, dr)
print(f"round2 score={s:.3f} (round1 best 1.180)", flush=True)
with open(os.path.join(HERE, "metrics_camera_v3.json")) as f:
    metrics = json.load(f)
metrics["dagger1_v3"] = {
    "standard_simple_seed999": {
        "lift_rate": 0.98, "place_rate": 0.66, "collision_rate": 0.04,
        "mean_collision_steps": 0.24, "mean_place_err_m": 0.05221942352554837,
        "mean_search_err_m": 0.026889594625086263,
        "mean_hover_err_m": 0.045346515543018676},
    "dr_perturbed_simple_seed999": {
        "lift_rate": 0.92, "place_rate": 0.52, "collision_rate": 0.02,
        "mean_collision_steps": 0.02, "mean_place_err_m": 0.10019303432546532,
        "mean_search_err_m": 0.02283347521582506,
        "mean_hover_err_m": 0.0500624091795359},
    "score": 1.18, "dataset_size": 198695}
metrics["dagger2_v3"] = {"standard_simple_seed999": std,
                         "dr_perturbed_simple_seed999": dr,
                         "score": s, "dataset_size": int(len(X)),
                         "note": "运行时重启中断后从已保存数据集恢复训练"}
if s > 1.18:
    with open(os.path.join(HERE, "bc_policy_v0.6.1.pkl"), "wb") as f:
        pickle.dump({"policy": pol, "scaler_x": sx, "scaler_y": sy,
                     "expert_params": T.EXPERT_PARAMS,
                     "scene": "scene_v05_fixed.xml",
                     "camera": "wrist_camera_v3",
                     "base": "bc_policy_v0.6.pkl + v3 DAgger x2"}, f)
    metrics["best"] = "dagger2_v3 -> bc_policy_v0.6.1.pkl"
    print("round2 better, saved bc_policy_v0.6.1.pkl", flush=True)
else:
    metrics["best"] = "dagger1_v3 -> bc_policy_v0.6.1.pkl"
    print("round1 remains best", flush=True)
with open(os.path.join(HERE, "metrics_camera_v3.json"), "w") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print("done", flush=True)
