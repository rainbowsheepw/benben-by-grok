import os, sys
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v074 as SK4
import layout_simple as L

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10

rng = np.random.default_rng(7000)
out = []
for ep in range(n):
    end_pose = G.sample_end_pose(rng)
    cube_xy, tgt, obstacles = L.simple_layout(rng)
    cb = SK4.CerebellumV074(models, tgt, obstacles,
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(cube_xy, rng=np.random.default_rng(7000 + ep))
        cb.search_observe()
        r = cb.grasp_ground(end_pose=end_pose)
        cube = E.cube_pos()
        out.append((np.linalg.norm(cube - end_pose["pos"]) < 0.06
                    and cube[2] > 0.055, cube[2] > 0.055,
                    np.linalg.norm(cube - end_pose["pos"]) * 100,
                    cb.collision_steps > 0))
        print("ground", ep, r["status"], out[-1])
    finally:
        cb.close()
print("ground succ %.2f held %.2f err %.1f coll %.2f" %
      (np.mean([o[0] for o in out]), np.mean([o[1] for o in out]),
       np.mean([o[2] for o in out]), np.mean([o[3] for o in out])))

rng = np.random.default_rng(7000)
out = []
for ep in range(n):
    end_pose = G.sample_end_pose(rng)
    ac = G.sample_air_cube(rng)
    cb = SK4.CerebellumV074(models, np.array([0.30, 0.10]), [],
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(7000 + ep))
        r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
        cube = E.cube_pos()
        out.append((np.linalg.norm(cube - end_pose["pos"]) < 0.06
                    and cube[2] > 0.055, cube[2] > 0.055,
                    np.linalg.norm(cube - end_pose["pos"]) * 100,
                    r.get("air_retries")))
        print("air", ep, r["status"], out[-1])
    finally:
        cb.close()
print("air succ %.2f held %.2f err %.1f retries %s" %
      (np.mean([o[0] for o in out]), np.mean([o[1] for o in out]),
       np.mean([o[2] for o in out]), [o[3] for o in out]))

rng = np.random.default_rng(999)
layouts = [L.simple_layout(rng) for _ in range(50)]
res = []
for i, (c, t, o) in enumerate(layouts[:n]):
    r = SK4.run_episode_v074(models, c, t, o,
                             rng=np.random.default_rng(5000 + i))
    res.append(r)
    print("chain", i, r["lifted"], r["placed"], r["collided"],
          round(r["place_err"] * 100, 1),
          [(x["skill"], x["status"]) for x in r["skill_calls"]])
print("chain lift %.2f place %.2f coll %.2f err %.1f" %
      (np.mean([r["lifted"] for r in res]),
       np.mean([r["placed"] for r in res]),
       np.mean([r["collided"] for r in res]),
       np.mean([r["place_err"] for r in res]) * 100))
