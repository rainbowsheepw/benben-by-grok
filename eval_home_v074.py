"""home 观察位验证：覆盖率 + 视觉实际检出 + home 后 search 成功率。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V
import skills_v07 as SK
import skills_v074 as SK4
import layout_simple as L
from search_home_v074 import score_q
from wrist_camera_v4 import VisionTrackerV4

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
out = {"home_zero": score_q(E.HOME.copy()),
       "home_v074": score_q(SK4.HOME_Q074.copy())}
print(json.dumps(out, ensure_ascii=False, indent=1))

# 视觉实际检出（50 布局，静止于 home 位）
rng = np.random.default_rng(999)
layouts = [L.simple_layout(rng) for _ in range(50)]
for name, q in (("zero", E.HOME.copy()), ("v074", SK4.HOME_Q074.copy())):
    cv = tv = ov = on = 0
    cerr = []
    for c, t, obs in layouts:
        V.reset_v05(c, t, obs, rng=np.random.default_rng(3))
        E.DATA.qpos[:6] = q
        mujoco.mj_forward(E.MODEL, E.DATA)
        vis = VisionTrackerV4(t, obs)
        ce, te, oe = vis.update()
        cv += ce is not None
        if ce is not None:
            cerr.append(np.linalg.norm(ce[:2] - c) * 100)
        tv += te is not None
        ov += min(len(oe), len(obs))
        on += len(obs)
    out[f"vision_{name}"] = dict(
        cube_detect=cv / 50, target_detect=tv / 50,
        obstacle_detect=ov / max(on, 1),
        cube_xy_err_cm=float(np.mean(cerr)) if cerr else None)
    print(name, out[f"vision_{name}"])

# home() 后 search_observe 成功率（20 布局）
res = []
for i, (c, t, o) in enumerate(layouts[:20]):
    cb = SK4.CerebellumV074(models, t, o,
                            rng=np.random.default_rng(5000 + i))
    try:
        cb.reset(c, rng=np.random.default_rng(5000 + i))
        h = cb.home()
        s = cb.search_observe()
        res.append((h["status"], h["collision_steps"], s["status"],
                    s["search_err_m"]))
        print(i, res[-1])
    finally:
        cb.close()
out["home_then_search"] = dict(
    n=len(res),
    home_success=float(np.mean([r[0] == "success" for r in res])),
    home_collision_eps=float(np.mean([r[1] > 0 for r in res])),
    search_success=float(np.mean([r[2] == "success" for r in res])),
    search_err_cm=float(np.mean([r[3] for r in res]) * 100))
print(out["home_then_search"])
with open("home_eval_v074.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
