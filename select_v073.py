"""v0.7.3 模型逐技能选优：v0.7.1 模型在 v073 运行时基线 vs
v0.7.3 DAgger 模型（组合链/随机结束位姿/现实场景）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np
import skills_v07 as SK
import layout_simple as L
from eval_v073 import chain, eval_grasp, eval_realistic

m71 = SK.load_skill_models("skill_models_v0.7.1.pkl")
m73 = SK.load_skill_models("skill_models_v0.7.3.pkl")
rng = np.random.default_rng(999)
layouts = [L.simple_layout(rng) for _ in range(50)]
out = {}
out["chain_std_v071models_v073runtime"] = chain(m71, layouts)
print("chain_std_v071", json.dumps(
    out["chain_std_v071models_v073runtime"]), flush=True)
out["chain_dr_v071models_v073runtime"] = chain(m71, layouts, dr=True)
print("chain_dr_v071", json.dumps(
    out["chain_dr_v071models_v073runtime"]), flush=True)
for name, m in (("v071", m71), ("v073", m73)):
    out[f"grasp_ground_{name}"] = eval_grasp(m, "ground")
    print(f"grasp_ground_{name}", out[f"grasp_ground_{name}"],
          flush=True)
    out[f"grasp_air_{name}"] = eval_grasp(m, "air")
    print(f"grasp_air_{name}", out[f"grasp_air_{name}"], flush=True)
    out[f"realistic_{name}"] = eval_realistic(m)
    print(f"realistic_{name}", out[f"realistic_{name}"], flush=True)
with open("select_v073.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("DONE")
