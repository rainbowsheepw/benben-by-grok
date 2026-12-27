import os,sys
os.environ["BENBEN_SCENE"]="scene_v073.xml"
import numpy as np, json
import grasp_v07 as G, skills_v07 as SK, skills_v078 as SK8
from scan_air_v076 import make_specs, SEED
name=sys.argv[1]; center=[float(x) for x in sys.argv[2].split(",")]; tilt=float(sys.argv[3]); b=float(sys.argv[4])
models=SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
specs=make_specs(50,dr=False)
cls=type("V",(SK8.CerebellumV078,),{"STEREO_CENTER":np.array(center),"STEREO_TILT_DEG":tilt,"STEREO_BASELINE":b})
rows=[]
for ep,(tgt,obs,ac,_) in enumerate(specs):
    cb=cls(models,tgt,obs,rng=np.random.default_rng(SEED+ep))
    try:
        cb.reset(ac["pos"][:2],rng=np.random.default_rng(SEED+ep))
        r=cb.grasp_air(end_pose=G.carry_ready_end_pose(ac["pos"][:2]),air_cube=ac)
        rows.append({"success":r["status"]=="success","holding":bool(r.get("holding")),
                     "hand_contact":bool(r.get("hand_contact")),
                     "stereo_ok":cb.vision.stereo_ok,"stereo_fail":cb.vision.stereo_fail,
                     "gate":dict(cb.vision.gate_counts)})
        print(name,ep,rows[-1]["holding"],flush=True)
    finally: cb.close()
out={"n":50,"success_rate":float(np.mean([r["success"] for r in rows])),
     "held_rate":float(np.mean([r["holding"] for r in rows])),
     "hand_contact_rate":float(np.mean([r["hand_contact"] for r in rows])),
     "stereo_ok_mean":float(np.mean([r["stereo_ok"] for r in rows])),
     "stereo_fail_mean":float(np.mean([r["stereo_fail"] for r in rows]))}
print(name,json.dumps(out),flush=True)
json.dump(out,open(f"mount_{name}.json","w"))
