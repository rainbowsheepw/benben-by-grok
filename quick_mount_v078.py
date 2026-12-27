"""v0.7.8 候选挂载 grasp_air 快速对比（n=20 配对种子 seed8000）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np

import grasp_v07 as G
import skills_v07 as SK
import skills_v078 as SK8
from scan_air_v076 import make_specs, SEED

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
CANDS = {
    "A_c-10_-5_t28_b3": ([-0.10, -0.05, 0], 28, 0.03),
    "B_c-10_-8_t34_b3": ([-0.10, -0.08, 0], 34, 0.03),
    "C_c-9_-8_t40_b3": ([-0.09, -0.08, 0], 40, 0.03),
    "D_c-10_-7_t34_b3": ([-0.10, -0.07, 0], 34, 0.03),
    "E_c-10_-8_t34_b3.5": ([-0.10, -0.08, 0], 34, 0.035),
}
specs = make_specs(20, dr=False)
out = {}
for name, (center, tilt, b) in CANDS.items():
    cls = type("V", (SK8.CerebellumV078,),
               {"STEREO_CENTER": np.array(center),
                "STEREO_TILT_DEG": tilt, "STEREO_BASELINE": b})
    rows = []
    for ep, (tgt, obs, ac, _) in enumerate(specs):
        cb = cls(models, tgt, obs,
                 rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            rows.append({
                "success": r["status"] == "success",
                "holding": bool(r.get("holding")),
                "stereo_ok": cb.vision.stereo_ok,
                "stereo_fail": cb.vision.stereo_fail,
                "gate": dict(cb.vision.gate_counts)})
        finally:
            cb.close()
    gate_tot = {}
    for r in rows:
        for k, v in r["gate"].items():
            gate_tot[k] = gate_tot.get(k, 0) + v
    out[name] = {
        "n": 20,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "held_rate": float(np.mean([r["holding"] for r in rows])),
        "stereo_ok_mean": float(np.mean(
            [r["stereo_ok"] for r in rows])),
        "stereo_fail_mean": float(np.mean(
            [r["stereo_fail"] for r in rows])),
        "gate_totals": gate_tot}
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open("quick_mount_v078.json", "w"),
          ensure_ascii=False, indent=2)
