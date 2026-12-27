"""v0.3 失败分析：v0.2 策略与专家在同一评估协议（seed=999, 50布局）下的失败分布。"""
import json, os, pickle
import numpy as np
import mujoco
import expert_grasp as E
from train_bc_v02 import obs, StageTracker

HERE = os.path.dirname(os.path.abspath(__file__))

def run_instrumented(controller, cube_xy, target, rng):
    """controller: 'expert' 或 (policy,sx,sy)。返回阶段级诊断。"""
    q_des = E.reset_episode(cube_xy, rng=rng, q_noise=0.05)
    if controller == "expert":
        actor = E.Expert(target); tracker = None
    else:
        actor = None; tracker = StageTracker(target)
    max_z = 0.0; lifted_at = None; drop_stage = None; prev_z = E.cube_pos()[2]
    stage_hist = []
    for step in range(700):
        if controller == "expert":
            dq, stage, done = actor.step()
            if done: break
        else:
            stage, done = tracker.update()
            if done: break
            policy, sx, sy = controller
            o = sx.transform(obs(target, stage).reshape(1, -1))
            dq = np.clip(sy.inverse_transform(policy.predict(o))[0], -0.07, 0.07)
        stage_hist.append(E.Expert.STAGES[stage])
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18, E.DATA.qpos[:6] + 0.18)
        E.DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(E.MODEL, E.DATA)
        z = float(E.cube_pos()[2]); max_z = max(max_z, z)
        if lifted_at is None and z > 0.068:
            lifted_at = (step, E.Expert.STAGES[stage])
        # 滑脱：曾抬起、当前阶段在 lift/carry/place 且方块跌回桌面附近
        if lifted_at and drop_stage is None and z < 0.035 and \
                E.Expert.STAGES[stage] in ("lift", "carry", "place"):
            drop_stage = E.Expert.STAGES[stage]
        prev_z = z
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
    return {"cube_xy": cube_xy.tolist(), "target": target.tolist(),
            "carry_dist": float(np.linalg.norm(np.asarray(target)-cube_xy)),
            "cube_r": float(np.linalg.norm(cube_xy)),
            "lifted": lifted_at is not None, "lift_stage": lifted_at[1] if lifted_at else None,
            "max_z": max_z, "drop_stage": drop_stage,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final.tolist()}

def summarize(name, res):
    n=len(res); lift=np.mean([r["lifted"] for r in res]); place=np.mean([r["placed"] for r in res])
    from collections import Counter
    drops=Counter(r["drop_stage"] for r in res if r["drop_stage"])
    lifted_not_placed=[r for r in res if r["lifted"] and not r["placed"]]
    print(f"\n== {name} == n={n} 抓取 {lift:.0%} 搬运 {place:.0%}")
    print("滑脱阶段分布:", dict(drops), " 抬起但未放置:", len(lifted_not_placed),
          " 其中无滑脱记录(放置偏差等):", sum(1 for r in lifted_not_placed if not r["drop_stage"]))
    for label, subset in [("成功搬运",[r for r in res if r["placed"]]),
                          ("抬起后失败",lifted_not_placed),
                          ("未抬起",[r for r in res if not r["lifted"]])]:
        if subset:
            print(f" {label}: n={len(subset)} 搬运距离均值 {np.mean([r['carry_dist'] for r in subset]):.3f}m "
                  f"方块半径均值 {np.mean([r['cube_r'] for r in subset]):.3f}m "
                  f"|cube_y|均值 {np.mean([abs(r['cube_xy'][1]) for r in subset]):.3f} "
                  f"max_z均值 {np.mean([r['max_z'] for r in subset]):.3f}")
    return {"lift_rate":float(lift),"place_rate":float(place),
            "drop_stages":dict(drops),"n":n}

def main():
    with open(os.path.join(HERE,"bc_policy_v0.2.pkl"),"rb") as f: b=pickle.load(f)
    out={}
    for name, ctrl in [("v0.2 policy",(b["policy"],b["scaler_x"],b["scaler_y"])),
                       ("expert","expert")]:
        rng=np.random.default_rng(999); res=[]
        for i in range(50):
            cube_xy,target=E.random_layout(rng)
            res.append(run_instrumented(ctrl,cube_xy,target,rng))
        out[name]={"summary":summarize(name,res),"episodes":res}
    with open(os.path.join(HERE,"failure_analysis_v03.json"),"w") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    print("\n已保存 failure_analysis_v03.json")

if __name__=="__main__":
    main()
