"""v0.7 组合链评估：seed999 简单可解 50 + DR 50。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np

import skills_v07 as SK
import layout_simple as L
import domain_randomization_v3 as DR3

HERE = os.path.dirname(os.path.abspath(__file__))


def run(models, layouts, dr=False):
    rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = SK.run_episode(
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
        calls = [c for r in res for c in r["skill_calls"]
                 if c["skill"] == skill]
        if calls:
            stats[skill] = {
                "calls": len(calls),
                "success_rate": float(np.mean(
                    [c["status"] == "success" for c in calls]))}
    return {"n": len(res),
            "lift_rate": float(np.mean([r["lifted"] for r in res])),
            "place_rate": float(np.mean([r["placed"] for r in res])),
            "collision_rate": float(np.mean(
                [r["collided"] for r in res])),
            "mean_place_err_cm": float(np.mean(
                [r["place_err"] for r in res]) * 100),
            "skill_stats": stats}


def main():
    models = SK.load_skill_models()
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    out = {}
    out["standard_seed999"] = run(models, layouts, dr=False)
    print("standard", json.dumps(out["standard_seed999"]), flush=True)
    out["dr"] = run(models, layouts, dr=True)
    print("dr", json.dumps(out["dr"]), flush=True)
    with open(os.path.join(HERE, "chain_eval_v07.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
