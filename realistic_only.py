import os, json
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import skills_v07 as SK, eval_realistic_v07 as ER
models=SK.load_skill_models()
out={}
out["grasp_ground"]=ER.eval_grasp_ground_real(models); print("gg",json.dumps(out["grasp_ground"]),flush=True)
out["grasp_air"]=ER.eval_grasp_air_real(models); print("ga",json.dumps(out["grasp_air"]),flush=True)
out["chain_carry_place"]=ER.eval_chain_real(models); print("chain",json.dumps(out["chain_carry_place"]),flush=True)
out["place_air"]=ER.eval_place_air_real(models); print("pa",json.dumps(out["place_air"]),flush=True)
json.dump(out,open("realistic_eval_v07.json","w"),ensure_ascii=False,indent=2)
print("DONE")
