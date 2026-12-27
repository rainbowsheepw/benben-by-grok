"""v0.7.9 组合链评估/诊断：seed999/50 标准+DR。

用法: python eval_chain_v079.py <v075|v078|v079> <std|dr>
协议同 eval_v078 eval_chain。逐集记录 lift/place/接触/误差/
尝试次数，写 eval_parts/v079_chain_<variant>_<mode>.json。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import sys
import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3
import skills_v075 as SK5
import skills_v078 as SK8
import skills_v079 as SK9
import layout_simple as L

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
CLASSES = {"v075": SK5.CerebellumV075, "v078": SK8.CerebellumV078,
           "v079": SK9.CerebellumV079}


def run(variant, dr):
    cls = CLASSES[variant]
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)]
    dr_rng = np.random.default_rng(6000)
    res = []
    for i, (c, t, o) in enumerate(layouts):
        cb = cls(models, t, o,
                 dr=SK3.sample_dr_v073(dr_rng) if dr else None,
                 rng=np.random.default_rng((6000 if dr else 5000) + i))
        try:
            cb.reset(c, rng=np.random.default_rng(
                (6000 if dr else 5000) + i))
            cb.search_observe()
            end_pose = G.carry_ready_end_pose(cb._cube()[:2])
            placed = False
            first = True
            while True:
                if first:
                    g = cb.grasp_ground(end_pose=end_pose)
                    first = False
                else:
                    g = cb.retry(reason="regrasp", mode="ground",
                                 end_pose=end_pose)
                grasp_ok = g["status"] == "success" or (
                    g.get("holding")
                    and (g.get("cube_z_est") or 0) > 0.08)
                if not grasp_ok:
                    if cb.attempts >= 3:
                        break
                    continue
                cc = cb.carry_ground_ground(
                    np.array([t[0], t[1], 0.018]), 68.0)
                if cc["status"] == "success":
                    placed = True
                    break
                if cb.attempts >= 3:
                    break
            cb.home()
            final = E.cube_pos()
            perr = float(np.linalg.norm(final[:2] - np.asarray(t)))
            res.append({"ep": i, "lifted": bool(cb.lifted),
                        "placed": bool(perr < 0.06
                                       and final[2] < 0.05),
                        "scheduler_placed": bool(placed),
                        "collided": bool(cb.collision_steps > 0),
                        "collision_steps": int(cb.collision_steps),
                        "attempts": int(cb.attempts),
                        "place_err_cm": perr * 100,
                        "final_z_cm": float(final[2] * 100)})
            print(variant, "dr" if dr else "std", i,
                  res[-1]["lifted"], res[-1]["placed"],
                  round(perr * 100, 1), flush=True)
        finally:
            cb.close()
    out = {"variant": variant, "dr": dr, "n": 50,
           "lift_rate": float(np.mean([r["lifted"] for r in res])),
           "place_rate": float(np.mean([r["placed"] for r in res])),
           "collision_rate": float(np.mean(
               [r["collided"] for r in res])),
           "mean_place_err_cm": float(np.mean(
               [r["place_err_cm"] for r in res])),
           "rows": res}
    os.makedirs(os.path.join(HERE, "eval_parts"), exist_ok=True)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts",
        f"v079_chain_{variant}_{'dr' if dr else 'std'}.json"), "w"),
        ensure_ascii=False, indent=2)
    print("RESULT", variant, "dr" if dr else "std",
          out["lift_rate"], out["place_rate"],
          out["collision_rate"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] == "dr")
