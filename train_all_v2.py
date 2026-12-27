"""v0.7 其余技能大模型重训：search/carry/place_ground 由
v0.6.1 数据集按阶段切分，grasp_air 用 DAgger 聚合数据。
首版小模型(192/140iter) carry 恒滑脱失败，故统一 256-320。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import time
import numpy as np

import skills_v07 as SK
from train_grasp_v2 import train_big, save_models
from fix_skills_v07 import eval_grasp_search

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT = {"search_observe": [0], "carry_avoid": [5],
         "place_ground": [6, 7, 8]}


def main():
    models = SK.load_skill_models()
    d = np.load(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"))
    X, Y = d["X"], d["Y"]
    stage = X[:, 38:47].argmax(1)
    for skill, stages in SPLIT.items():
        m = np.isin(stage, stages)
        t0 = time.time()
        hidden = (192, 192) if skill == "search_observe" else (320, 320)
        models[skill] = train_big(X[m], Y[m], hidden=hidden,
                                  max_iter=280)
        print(f"{skill} {m.sum()} 样本 {time.time()-t0:.0f}s", flush=True)
        save_models(models)
    f = np.load(os.path.join(HERE, "bc_dataset_v0.7_fix.npz"))
    Xa, Ya = f["grasp_air_X"], f["grasp_air_Y"]
    t0 = time.time()
    models["grasp_air"] = train_big(Xa, Ya, hidden=(256, 256),
                                    max_iter=320)
    print(f"grasp_air {len(Xa)} 样本 {time.time()-t0:.0f}s", flush=True)
    save_models(models)
    print("grasp_air eval", json.dumps(
        eval_grasp_search(models, "air")), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
