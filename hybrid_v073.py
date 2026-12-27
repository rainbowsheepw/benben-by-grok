"""v0.7.3 混合选优 + 横纹垫摩擦 A/B。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np
import skills_v07 as SK
import skills_v073 as SK3
import layout_simple as L
from eval_v073 import chain

m71 = SK.load_skill_models("skill_models_v0.7.1.pkl")
m73 = SK.load_skill_models("skill_models_v0.7.3.pkl")
rng = np.random.default_rng(999)
layouts = [L.simple_layout(rng) for _ in range(50)]
out = {}

hybrid = dict(m71)
hybrid["grasp_ground"] = m73["grasp_ground"]
out["chain_std_hybrid_grasp73"] = chain(hybrid, layouts)
print("hybrid_grasp73", json.dumps(
    out["chain_std_hybrid_grasp73"]), flush=True)

hybrid2 = dict(m71)
hybrid2["search_observe"] = m73["search_observe"]
hybrid2["place_ground"] = m73["place_ground"]
out["chain20_hybrid_search_place73"] = chain(hybrid2, layouts[:20])
print("hybrid_search_place73", json.dumps(
    out["chain20_hybrid_search_place73"]), flush=True)

# 横纹垫 A/B：mu=1.2（光滑垫等效）vs 1.7（横纹名义），同20集
SK3.PAD_MU_NOMINAL = 1.2
out["chain20_pad_mu12"] = chain(m71, layouts[:20])
print("pad_mu12", json.dumps(out["chain20_pad_mu12"]), flush=True)
SK3.PAD_MU_NOMINAL = 1.7
out["chain20_pad_mu17"] = chain(m71, layouts[:20])
print("pad_mu17", json.dumps(out["chain20_pad_mu17"]), flush=True)

with open("hybrid_v073.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("DONE")
