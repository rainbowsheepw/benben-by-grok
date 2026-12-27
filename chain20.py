import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import numpy as np, skills_v07 as SK, layout_simple as L
import domain_randomization_v3 as DR3
models=SK.load_skill_models()
rng=np.random.default_rng(999); layouts=[L.simple_layout(rng) for _ in range(50)]
for dr in (False,True):
    rng2=np.random.default_rng(6000); res=[]
    for i,(c,t,o) in enumerate(layouts[:20]):
        r=SK.run_episode(models,c,t,o,rng=np.random.default_rng((6000 if dr else 5000)+i),
                         dr=DR3.sample_dr(rng2) if dr else None,finish_home=False)
        res.append(r)
    print("DR" if dr else "STD","lift",np.mean([r["lifted"] for r in res]),
          "place",np.mean([r["placed"] for r in res]),
          "coll",np.mean([r["collided"] for r in res]),
          "carry_ok",np.mean([c["status"]=="success" for r in res for c in r["skill_calls"] if c["skill"]=="carry_avoid"]),
          flush=True)
