import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import json, skills_v07 as SK
from fix_skills_v07 import eval_grasp_search, eval_place_air
models=SK.load_skill_models()
print("grasp_ground",json.dumps(eval_grasp_search(models,"ground")),flush=True)
print("grasp_air",json.dumps(eval_grasp_search(models,"air")),flush=True)
print("place_air",json.dumps(eval_place_air(models)),flush=True)
