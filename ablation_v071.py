"""v0.7.1 消融：20 集标准链（seed999 前20，与诊断同布局/同 rng）。
配置：early_exit only / grip servo only / both / both+scheduler。
基线 v0.7 见 diag_chain_v071.json（lift90 place70 carry0/15）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np

import skills_v07 as SK
import skills_v071 as SK1
import layout_simple as L

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = [
    ("early_only", dict(grip_mode="ramp", carry_early_exit=True,
                        scheduler_holding_proceed=False)),
    ("servo_only", dict(grip_mode="servo", carry_early_exit=False,
                        scheduler_holding_proceed=False)),
    ("both", dict(grip_mode="servo", carry_early_exit=True,
                  scheduler_holding_proceed=False)),
    ("both_scheduler", dict(grip_mode="servo", carry_early_exit=True,
                            scheduler_holding_proceed=True)),
]


def run(models, layouts, cfg):
    res = []
    for i, (c, t, o) in enumerate(layouts):
        r = SK1.run_episode_v071(
            models, c, t, o, rng=np.random.default_rng(5000 + i), **cfg)
        res.append(r)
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
    models = SK.load_skill_models()
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)][:20]
    out = {}
    for name, cfg in CONFIGS:
        out[name] = run(models, layouts, cfg)
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
    with open(os.path.join(HERE, "ablation_v071.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
