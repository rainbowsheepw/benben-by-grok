"""v0.7.1 DAgger：carry_avoid / place_ground（+search_observe 数据）
在组合链真实分布上采集专家标签微调。

分布：v0.7.1 执行层（skills_v071）跑完整组合链，布局为简单可解
随机布局（seed 31000 起，与评估 seed999 不重叠），一半集开启
域随机化。运行时策略只用腕部视觉估计+本体感知；专家标签可用
真值（DAgger 标准做法，ExpertV05 按当前阶段/段内步数出标签）。
聚合：v0.6.1 数据集对应阶段样本 + DAgger 样本 x2，重训
(320,320) 与 train_all_v2 相同规格。模型存 skill_models_v0.7.1.pkl，
不覆盖 v0.7。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import pickle
import time
import numpy as np

import expert_grasp as E
import env_v05 as V
import train_v05 as T
import skills_v07 as SK
import skills_v071 as SK1
import layout_simple as L
import domain_randomization_v3 as DR3
from train_grasp_v2 import train_big

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_IDX = {"search": 0, "carry": 5, "place": 6, "open": 7,
             "retreat": 8}
COLLECT_SKILLS = {"search": "search_observe", "carry": "carry_avoid",
                  "place": "place_ground", "open": "place_ground",
                  "retreat": "place_ground"}


def expert_label(target, obstacles, stage_name, t_stage, carry_from,
                 attempts):
    ex = V.ExpertV05(target, obstacles, avoid=True,
                     params=T.EXPERT_PARAMS)
    ex.stage = STAGE_IDX[stage_name]
    ex.t_stage = t_stage
    ex.attempts = attempts
    ex.grasp_point = E.cube_pos()
    ex.carry_from = carry_from if carry_from is not None else E.tip_pos()
    dq, _, _ = ex.step()
    return dq


def collect(models, n_eps=90, seed=31000):
    rng = np.random.default_rng(seed)
    data = {s: ([], []) for s in
            ["search_observe", "carry_avoid", "place_ground"]}
    stats = {"eps": 0, "lifted": 0, "placed": 0}
    for ep in range(n_eps):
        cube_xy, target, obstacles = L.simple_layout(rng)
        dr = DR3.sample_dr(rng) if ep % 2 == 1 else None
        seg = {"stage": None, "t": 0, "carry_from": None}

        def record(step, stage, dq, cb, vision, obs):
            if stage not in COLLECT_SKILLS or obs is None:
                seg["stage"] = stage
                return
            if stage != seg["stage"]:
                seg["stage"], seg["t"] = stage, 0
                if stage == "carry":
                    seg["carry_from"] = E.tip_pos()
            seg["t"] += 1
            if step % 2 != 0:
                return
            label = expert_label(target, obstacles, stage, seg["t"],
                                 seg["carry_from"], cb.attempts)
            skill = COLLECT_SKILLS[stage]
            data[skill][0].append(np.asarray(obs, dtype=float))
            data[skill][1].append(label)

        r = SK1.run_episode_v071(
            models, cube_xy, target, obstacles,
            rng=np.random.default_rng(seed + 500 + ep), dr=dr,
            record=record)
        stats["eps"] += 1
        stats["lifted"] += bool(r["lifted"])
        stats["placed"] += bool(r["placed"])
        if (ep + 1) % 15 == 0:
            print(f"collect {ep + 1}/{n_eps} "
                  + " ".join(f"{s}={len(v[0])}" for s, v in data.items())
                  + f" lift={stats['lifted']} placed={stats['placed']}",
                  flush=True)
    out = {s: (np.array(v[0]), np.array(v[1])) for s, v in data.items()}
    return out, stats


def main():
    t_start = time.time()
    models = SK.load_skill_models()
    data, stats = collect(models, n_eps=90)
    print("collect stats", stats,
          {s: len(v[0]) for s, v in data.items()}, flush=True)
    np.savez(os.path.join(HERE, "bc_dataset_v0.7.1_dagger.npz"),
             **{f"{s}_X": v[0] for s, v in data.items()},
             **{f"{s}_Y": v[1] for s, v in data.items()})

    d = np.load(os.path.join(HERE, "bc_dataset_v0.6.1_dagger.npz"))
    X, Y = d["X"], d["Y"]
    stage = X[:, 38:47].argmax(1)
    base = {"search_observe": stage == 0,
            "carry_avoid": stage == 5,
            "place_ground": np.isin(stage, [6, 7, 8])}
    log = {"collect": stats,
           "dagger_samples": {s: int(len(v[0]))
                              for s, v in data.items()}}
    for skill in ["carry_avoid", "place_ground", "search_observe"]:
        m = base[skill]
        Xd, Yd = data[skill]
        Xa = np.vstack([X[m], Xd, Xd])
        Ya = np.vstack([Y[m], Yd, Yd])
        hidden = (192, 192) if skill == "search_observe" else (320, 320)
        t0 = time.time()
        models[skill] = train_big(Xa, Ya, hidden=hidden, max_iter=280)
        dt = time.time() - t0
        log[skill] = {"base_samples": int(m.sum()),
                      "dagger_samples": int(len(Xd)),
                      "train_samples": int(len(Xa)),
                      "train_s": round(dt, 1)}
        print(skill, log[skill], flush=True)
        with open(os.path.join(HERE, "skill_models_v0.7.1.pkl"),
                  "wb") as f:
            pickle.dump({"skills": models, "version": "v0.7.1",
                         "scene": "scene_v05_fixed.xml",
                         "camera": "wrist_camera_v3",
                         "specs": SK.SKILL_SPECS,
                         "runtime": "skills_v071.CerebellumV071"}, f)
    log["total_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(HERE, "train_v071_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print("DONE", json.dumps(log, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
