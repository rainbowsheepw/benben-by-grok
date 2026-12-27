import os, json
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import skills_v07 as SK
from fix_skills_v07 import eval_grasp_search
models=SK.load_skill_models()
print("grasp_air",json.dumps(eval_grasp_search(models,"air")),flush=True)
