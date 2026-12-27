import os, sys, json
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
from multiprocessing import Pool
import numpy as np
from train_v08 import ground_specs
from train_v09_ground import run_ground_v09_ep
from closed_loop_v09_ground import ClosedLoopActorCriticPPO
suites = {
  "dev_std": ([s for s in ground_specs(120, 69000) if not s["realistic"]][:50], 69000),
  "dev_realistic": ([s for s in ground_specs(120, 69000) if s["realistic"]][:50], 69000),
}
params = ClosedLoopActorCriticPPO.from_file("policy_v09_ground.npz").params()
with Pool(2) as pool:
    for name,(specs,seed) in suites.items():
        for v,p in [("zero",None),("rl",params)]:
            rows = pool.map(run_ground_v09_ep, [(ep,s,p,seed,True) for ep,s in enumerate(specs)])
            print(v, name, "succ", np.mean([r["success"] for r in rows]), "hold", np.mean([r["holding"] for r in rows]), "fails", [r["ep"] for r in rows if not r["success"]], flush=True)
