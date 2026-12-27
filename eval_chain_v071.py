"""v0.7.1 组合链评估：与 eval_chain_v07 同协议（seed999 50 布局
标准档 + DR 档，rng 5000+i / 6000+i，DR 采样 rng6000 顺序相同），
运行时 skills_v071。用法: eval_chain_v071.py [model_path] [n] [tag]
n<50 时只跑标准档前 n 集（快速验证）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import sys
import numpy as np

import skills_v07 as SK
import skills_v071 as SK1
import layout_simple as L
import domain_randomization_v3 as DR3

HERE = os.path.dirname(os.path.abspath(__file__))


def run(models, layouts, dr=False, seed=999):
    rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = SK1.run_episode_v071(
            models, c, t, o,
            rng=np.random.default_rng((6000 if dr else 5000) + i),
            dr=DR3.sample_dr(rng) if dr else None,
            finish_home=True)
        res.append(r)
        print(i, r["lifted"], r["placed"], r["attempts"],
              round(r["place_err"] * 100, 1), r["collided"],
              [(x["skill"], x["status"]) for x in r["skill_calls"]],
              flush=True)
    stats = {}
    for skill in SK.MODEL_SKILLS + ["retry", "home"]:
        calls = [x for r in res for x in r["skill_calls"]
                 if x["skill"] == skill]
        if calls:
            stats[skill] = {
                "calls": len(calls),
                "success": int(sum(x["status"] == "success"
                                   for x in calls)),
                "success_rate": float(np.mean(
                    [x["status"] == "success" for x in calls]))}
    return {"n": len(res),
            "lift_rate": float(np.mean([r["lifted"] for r in res])),
            "place_rate": float(np.mean([r["placed"] for r in res])),
            "collision_rate": float(np.mean([r["collided"] for r in res])),
            "mean_place_err_cm": float(np.mean(
                [r["place_err"] for r in res]) * 100),
            "skill_stats": stats}


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    tag = sys.argv[3] if len(sys.argv) > 3 else "v071"
    models = SK.load_skill_models(model_path)
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 999
    rng = np.random.default_rng(seed)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    out_seed = seed
    out = {"model": model_path or "skill_models_v0.7.pkl", "seed": seed}
    out["standard_seed999"] = run(models, layouts[:n], dr=False)
    print("standard", json.dumps(out["standard_seed999"]), flush=True)
    if n >= 50:
        out["dr"] = run(models, layouts, dr=True)
        print("dr", json.dumps(out["dr"]), flush=True)
    with open(os.path.join(HERE, f"chain_eval_{tag}.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
