import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import json, time, numpy as np, skills_v07 as SK
from train_grasp_v2 import train_big, save_models
from fix_skills_v07 import eval_grasp_search, dagger_grasp_search
models=SK.load_skill_models()
print("before",json.dumps(eval_grasp_search(models,"air")),flush=True)
d=np.load("bc_dataset_v0.7_air_v3.npz"); f=np.load("bc_dataset_v0.7_fix.npz")
X=np.vstack([d["X"],f["grasp_air_X"]]); Y=np.vstack([d["Y"],f["grasp_air_Y"]])
for rnd in range(1,4):
    Xd,Yd=dagger_grasp_search(models,"air",n=70,seed=41000+rnd*1000)
    X=np.vstack([X,Xd,Xd]); Y=np.vstack([Y,Yd,Yd])
    t0=time.time(); models["grasp_air"]=train_big(X,Y,hidden=(256,256),max_iter=320)
    print(f"dagger{rnd} train {len(X)} {time.time()-t0:.0f}s",flush=True)
    save_models(models)
    print(f"air dagger{rnd}",json.dumps(eval_grasp_search(models,"air")),flush=True)
print("DONE")
