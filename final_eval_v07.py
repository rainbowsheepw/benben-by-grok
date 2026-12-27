"""v0.7 最终评估汇总：组合链/各技能/home/self_check/hold/现实场景。
结果写 metrics_v0.7.json。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np

import skills_v07 as SK
import layout_simple as L
import domain_randomization_v3 as DR3
from eval_chain_v07 import run as chain_run
from fix_skills_v07 import eval_grasp_search, eval_place_air
import train_v07 as TR
import eval_realistic_v07 as ER

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    models = SK.load_skill_models()
    metrics = {"version": "v0.7", "task": "cerebellum_skill_split",
               "scene": "scene_v05_fixed.xml",
               "camera": "wrist_camera_v3",
               "baseline_v061_single_model": {
                   "standard": {"lift_rate": 0.98, "place_rate": 0.72,
                                "collision_rate": 0.04},
                   "dr": {"lift_rate": 0.98, "place_rate": 0.60,
                          "collision_rate": 0.02}},
               "skill_specs": SK.SKILL_SPECS}
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    metrics["chain_standard_seed999"] = chain_run(models, layouts)
    print("chain std", json.dumps(
        metrics["chain_standard_seed999"]), flush=True)
    metrics["chain_dr"] = chain_run(models, layouts, dr=True)
    print("chain dr", json.dumps(metrics["chain_dr"]), flush=True)
    metrics["per_skill"] = {
        "grasp_ground_random_end": eval_grasp_search(models, "ground",
                                                     n=50),
        "grasp_air_random_end": eval_grasp_search(models, "air", n=50),
        "place_air": eval_place_air(models, n=50),
        "home": TR.eval_home(models),
        "self_check": TR.eval_self_check(models),
        "hold": TR.eval_hold(models),
    }
    print("per_skill", json.dumps(metrics["per_skill"],
                                   ensure_ascii=False), flush=True)
    metrics["realistic_eval"] = {
        "grasp_ground": ER.eval_grasp_ground_real(models),
        "grasp_air": ER.eval_grasp_air_real(models),
        "chain_carry_place": ER.eval_chain_real(models),
        "place_air": ER.eval_place_air_real(models),
    }
    print("realistic", json.dumps(metrics["realistic_eval"]),
          flush=True)
    with open(os.path.join(HERE, "metrics_v0.7.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
