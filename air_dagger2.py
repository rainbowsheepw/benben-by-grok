import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import json, time, numpy as np, skills_v07 as SK
from train_grasp_v2 import train_big, save_models
from fix_skills_v07 import eval_grasp_search, dagger_grasp_search
models=SK.load_skill_models()
d=np.load("bc_dataset_v0.7_air_v3.npz"); X,Y=d["X"],d["Y"]
for rnd in range(1,4):
    Xd,Yd=dagger_grasp_search(models,"air",n=80,seed=51000+rnd*1000)
    X=np.vstack([X,Xd,Xd]); Y=np.vstack([Y,Yd,Yd])
    t0=time.time(); models["grasp_air"]=train_big(X,Y,hidden=(256,256),max_iter=320)
    print(f"dagger{rnd} train {len(X)} {time.time()-t0:.0f}s",flush=True)
    save_models(models)
    print(f"air dagger{rnd}",json.dumps(eval_grasp_search(models,"air")),flush=True)
    np.savez_compressed("bc_dataset_v0.7_air_dagger.npz",X=X,Y=Y)
print("DONE")
