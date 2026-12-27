import os, sys, json
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v074 as SK4

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
VARIANTS = {
    "base": {},
    "squeeze": dict(AIR_CLOSE_RATE=0.03, AIR_CLOSE_STEPS=100,
                    AIR_GRIP_HOLD=0.03),
    "seat": dict(AIR_SEAT_SERVO=True),
    "deep1": dict(AIR_DEEP=0.01),
    "seat_squeeze": dict(AIR_SEAT_SERVO=True, AIR_CLOSE_RATE=0.03,
                         AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
    "deep_squeeze": dict(AIR_DEEP=0.01, AIR_CLOSE_RATE=0.03,
                         AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
    "seatz0": dict(AIR_SEAT_Z=0.0, AIR_CLOSE_RATE=0.03,
                   AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
    "seatz1": dict(AIR_SEAT_Z=0.01, AIR_CLOSE_RATE=0.03,
                   AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
    "seatz3": dict(AIR_SEAT_Z=0.03, AIR_CLOSE_RATE=0.03,
                   AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
    "seatzneg": dict(AIR_SEAT_Z=-0.01, AIR_CLOSE_RATE=0.03,
                   AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
    "seatz0_settle": dict(AIR_SEAT_Z=0.0, AIR_SETTLE=25,
                   AIR_CLOSE_RATE=0.03, AIR_CLOSE_STEPS=100,
                   AIR_GRIP_HOLD=0.03),
    "settle": dict(AIR_SETTLE=25, AIR_CLOSE_RATE=0.03,
                   AIR_CLOSE_STEPS=100, AIR_GRIP_HOLD=0.03),
}
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
for name in sys.argv[1].split(","):
    for k, v in VARIANTS[name].items():
        setattr(SK4.CerebellumV074, k, v)
    rng = np.random.default_rng(7000)
    out = []
    for ep in range(n):
        end_pose = G.sample_end_pose(rng)
        ac = G.sample_air_cube(rng)
        cb = SK4.CerebellumV074(models, np.array([0.30, 0.10]), [],
                                rng=np.random.default_rng(7000 + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(7000 + ep))
            cb.grasp_air(end_pose=end_pose, air_cube=ac)
            cube = E.cube_pos()
            out.append((np.linalg.norm(cube - end_pose["pos"]) < 0.06
                        and cube[2] > 0.055, cube[2] > 0.055,
                        np.linalg.norm(cube - end_pose["pos"]) * 100))
        finally:
            cb.close()
    print(name, "succ %.2f held %.2f err %.1f" %
          (np.mean([o[0] for o in out]), np.mean([o[1] for o in out]),
           np.mean([o[2] for o in out])), flush=True)
    for k in VARIANTS[name]:
        setattr(SK4.CerebellumV074, k,
                dict(AIR_CLOSE_RATE=0.018, AIR_CLOSE_STEPS=75,
                     AIR_SEAT_SERVO=False, AIR_DEEP=0.0,
                     AIR_GRIP_HOLD=0.02, AIR_SEAT_Z=None, AIR_SETTLE=0)[k])
