"""v0.6 最终评估：泛化/旧难场景/域随机化扰动/接触分解。"""
import os
os.environ["BENBEN_SCENE"] = "scene_v05_fixed.xml"
import json
import pickle
import numpy as np
import train_v05 as T
import train_v06 as M
import analyze_contacts_v05 as A
import domain_randomization as DR
from wrist_camera_v2 import VisionTrackerV2

T.VisionTracker = VisionTrackerV2
HERE = os.path.dirname(os.path.abspath(__file__))


def load_layouts(key):
    d = np.load(os.path.join(HERE, "eval_layouts_v06_simple.npz"),
                allow_pickle=True)
    out = []
    for c, t, obs in d[key]:
        out.append((np.asarray(c), np.asarray(t),
                    [{"xy": np.asarray(xy), "h": h, "r": r, "type": ty}
                     for xy, h, r, ty in obs]))
    return out


def main():
    with open(os.path.join(HERE, "bc_policy_v0.6.pkl"), "rb") as f:
        ckpt = pickle.load(f)
    policy, sx, sy = ckpt["policy"], ckpt["scaler_x"], ckpt["scaler_y"]
    with open(os.path.join(HERE, "metrics_v0.6.json")) as f:
        metrics = json.load(f)
    layouts999 = load_layouts("layouts999")
    layouts2027 = load_layouts("layouts2027")

    print("泛化 simple seed2027...", flush=True)
    metrics["generalization_simple_seed2027"] = T.summary(
        M.evaluate_layouts(policy, sx, sy, layouts2027))
    print(metrics["generalization_simple_seed2027"], flush=True)

    print("域随机化扰动 simple seed999...", flush=True)
    metrics["domain_randomization_ranges"] = DR.DR_RANGES
    metrics["dr_perturbed_simple_seed999"] = T.summary(
        M.evaluate_dr(policy, sx, sy, layouts999))
    print(metrics["dr_perturbed_simple_seed999"], flush=True)

    print("旧难场景 seed999 参考...", flush=True)
    metrics["legacy_hard_scene_seed999"] = T.summary(
        T.evaluate(policy, sx, sy, seed=999))
    print(metrics["legacy_hard_scene_seed999"], flush=True)

    print("无安全滤波消融 simple...", flush=True)
    metrics["ablation_no_safety_simple"] = T.summary(
        M.evaluate_layouts(policy, sx, sy, layouts999, use_safety=False))
    print(metrics["ablation_no_safety_simple"], flush=True)

    print("接触分解（新口径逐物理步）simple seed999...", flush=True)
    res = []
    for i, (c, t, o) in enumerate(layouts999):
        r = A.run_policy_instrumented(
            policy, sx, sy, c, t, o,
            rng=np.random.default_rng(5000 + i), vision_cls=VisionTrackerV2)
        r["episode"] = i
        res.append(r)
    agg = A.aggregate(res)
    metrics["contact_analysis_simple_seed999"] = agg
    with open(os.path.join(HERE, "contact_analysis_v06.json"), "w") as f:
        json.dump({"scene": "scene_v05_fixed.xml", "camera": "v2",
                   "protocol": "simple verified layouts seed999 n=50, "
                               "policy=bc_policy_v0.6.pkl",
                   "aggregate": agg, "episodes": res}, f,
                  ensure_ascii=False, indent=2)
    print(json.dumps(agg, ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(HERE, "metrics_v0.6.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("metrics_v0.6.json updated", flush=True)


if __name__ == "__main__":
    main()
