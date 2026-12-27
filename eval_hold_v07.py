"""hold 第三只手场景评估：夹薄板（电路板）-> 掰到角度 -> 锁定焊接。

流程：grasp_air 夹住递来的薄板 -> hold 柔顺示教拖到随机角度 ->
锁定保持 15s（300步）+ 焊接扰动力 -> 测姿态漂移/工件滑移/恢复。
薄板建模：运行时改 cube geom 尺寸为 100x70x8mm 板、质量 40g。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
from train_v07 import setup_holding

HERE = os.path.dirname(os.path.abspath(__file__))


def set_plate(on=True):
    gid = E.MODEL.geom("cube_geom").id
    if on:
        E.MODEL.geom_size[gid] = [0.05, 0.035, 0.004]
    else:
        E.MODEL.geom_size[gid] = [0.018, 0.018, 0.018]


def cube_local():
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    return R.T @ (E.cube_pos() - E.tip_pos())


def main(n=20, seed=11000):
    models = SK.load_skill_models()
    rng = np.random.default_rng(seed)
    target = np.array([0.30, 0.10])
    out = []
    set_plate(True)
    try:
        for ep in range(n):
            ac = G.sample_air_cube(rng)
            end_pose = {"pos": np.array([0.26, 0.0, 0.20]),
                        "pitch_deg": 55.0}
            cb = SK.Cerebellum(models, target, [],
                               rng=np.random.default_rng(seed + ep))
            try:
                cb.reset(ac["pos"][:2],
                         rng=np.random.default_rng(seed + ep))
                cb.search_observe()
                g = cb.grasp_air(end_pose=end_pose, air_cube=ac)
                grasped = g["status"] == "success" \
                    and E.cube_pos()[2] > 0.055
                if not grasped:
                    # 兜底：直接置于夹爪中，单独评估 hold 本身
                    setup_holding(cb, np.array([0.27, 0.0, 0.19]),
                                  np.random.default_rng(seed + ep))
                drag_q = np.array([rng.uniform(-0.7, 0.7),
                                   rng.uniform(-0.6, 0.4),
                                   rng.uniform(0.0, 1.2),
                                   rng.uniform(-0.3, 1.2),
                                   rng.uniform(0.6, 2.4),
                                   E.DATA.qpos[5]])
                local0 = cube_local()
                r = cb.hold(drag_to_q=drag_q, stiffness=0.7,
                            hold_steps=300,
                            disturb_force=np.array([3.0, 1.5, -2.0]),
                            disturb_steps=40)
                slip = float(np.linalg.norm(cube_local() - local0))
                out.append({"grasped_air": bool(grasped),
                            "hold_status": r["status"],
                            "drift_rad": r["drift_rad"],
                            "max_deviation_rad": r["max_deviation_rad"],
                            "recovery_err_rad": r["recovery_err_rad"],
                            "plate_slip_m": slip,
                            "plate_held": bool(E.cube_pos()[2] > 0.05)})
            finally:
                cb.close()
    finally:
        set_plate(False)
    res = {"scenario": "third_hand_plate_welding",
           "plate_mm": [100, 70, 8], "n": n,
           "grasp_air_plate_rate": float(np.mean(
               [o["grasped_air"] for o in out])),
           "hold_success_rate": float(np.mean(
               [o["hold_status"] == "success" for o in out])),
           "plate_held_rate": float(np.mean(
               [o["plate_held"] for o in out])),
           "mean_max_deviation_rad": float(np.mean(
               [o["max_deviation_rad"] for o in out])),
           "mean_recovery_err_rad": float(np.mean(
               [o["recovery_err_rad"] for o in out])),
           "mean_plate_slip_mm": float(np.mean(
               [o["plate_slip_m"] for o in out]) * 1000),
           "hold_steps": 300}
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    # 合并进 metrics_v0.7.json
    path = os.path.join(HERE, "metrics_v0.7.json")
    if os.path.exists(path):
        with open(path) as f:
            m = json.load(f)
        m["hold_third_hand_eval"] = res
        with open(path, "w") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    return res


if __name__ == "__main__":
    main()
