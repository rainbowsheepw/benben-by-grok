"""v0.7.3 快速回归：组合链20 + grasp_air20 + hold夹板子集。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3
import layout_simple as L

models = SK.load_skill_models("skill_models_v0.7.1.pkl")
_rng = np.random.default_rng(999)
layouts = [L.simple_layout(_rng) for _ in range(50)][:20]
res = [SK3.run_episode_v073(models, c, t, o,
                            rng=np.random.default_rng(5000 + i),
                            finish_home=False)
       for i, (c, t, o) in enumerate(layouts)]
print("chain20 grooved+v4 lift", np.mean([r["lifted"] for r in res]),
      "place", np.mean([r["placed"] for r in res]),
      "contact", np.mean([r["collided"] for r in res]),
      "err_cm", round(np.mean([r["place_err"] for r in res]) * 100, 1),
      flush=True)

# grasp_air 随机结束位姿 n=20（同 train_v07 eval_grasp 协议 seed7000 前20）
rng = np.random.default_rng(7000)
target = np.array([0.30, 0.10])
out = []
for ep in range(20):
    # 与 eval_grasp ground/air 交替 rng 消耗不同，这里独立采样
    end_pose = G.sample_end_pose(rng)
    ac = G.sample_air_cube(rng)
    cb = SK3.CerebellumV073(models, target, [],
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(7000 + ep))
        r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
        cube = E.cube_pos()
        out.append((np.linalg.norm(cube - end_pose["pos"]) < 0.06
                    and cube[2] > 0.055, cube[2] > 0.055))
    finally:
        cb.close()
print("grasp_air20 success", np.mean([o[0] for o in out]),
      "held", np.mean([o[1] for o in out]), flush=True)
