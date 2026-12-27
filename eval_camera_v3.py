"""相机 v3 根治验证：刚性/手性、定位误差 v2 vs v3、v0.6 策略闭环复测。

协议与 v0.6 一致：简单可解布局 seed999/50（eval_layouts_v06_simple.npz）
标准档 + 域随机化扰动档。掉点则由 train_camera_v3.py DAgger 微调。
"""
import os
os.environ["BENBEN_SCENE"] = "scene_v05_fixed.xml"
import json
import pickle
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V
import train_v05 as T
import train_v06 as M
import domain_randomization_v3 as DR3
import wrist_camera_v2 as W2
import wrist_camera_v3 as W3
from finalize_v06 import load_layouts

HERE = os.path.dirname(os.path.abspath(__file__))


def rigidity_check(n=200):
    rng = np.random.default_rng(0)
    fl2, fl3, det2, det3 = [], [], [], []
    for _ in range(n):
        E.DATA.qpos[:6] = rng.uniform(E.Q_MIN, E.Q_MAX)
        mujoco.mj_forward(E.MODEL, E.DATA)
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        _, Rc2 = W2.camera_pose_v2()
        _, Rc3 = W3.camera_pose_v3()
        fl2.append(R.T @ Rc2[:, 0]); fl3.append(R.T @ Rc3[:, 0])
        det2.append(np.linalg.det(Rc2)); det3.append(np.linalg.det(Rc3))
    return {
        "n_random_configs": n,
        "v2_det": float(np.mean(det2)), "v3_det": float(np.mean(det3)),
        "v2_f_local_std": np.std(fl2, axis=0).tolist(),
        "v3_f_local_std": np.std(fl3, axis=0).tolist(),
        "v3_f_local_mean": np.mean(fl3, axis=0).tolist(),
    }


def localization_compare(n=60):
    """观测位同布局同姿态，v2/v3 定位误差对比（seed42，同标定协议）。"""
    out = {}
    for name, render, estimate in (
            ("v2", W2.render_v2, W2.estimate_v2),
            ("v3", W3.render_v3, W3.estimate_v3)):
        rng = np.random.default_rng(42)
        errs, terrs, seen, obs_seen, obs_tot = [], [], 0, 0, 0
        for i in range(n):
            cube_xy, target, obstacles = V.random_layout_v05(rng)
            q_des = V.reset_v05(cube_xy, target, obstacles, rng=rng)
            for step in range(80):
                dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH)
                q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
                E.DATA.ctrl[:6] = q_des
                for _ in range(E.STEPS_PER_CTRL):
                    mujoco.mj_step(E.MODEL, E.DATA)
            img = render(target, obstacles, rng=rng)
            est = estimate(img)
            obs_seen += len(est["obstacles"]); obs_tot += len(obstacles)
            if est["cube"] is not None:
                seen += 1
                errs.append(np.linalg.norm(est["cube"][:2] - cube_xy))
            if est["target"] is not None:
                terrs.append(np.linalg.norm(est["target"] - target))
        out[name] = {
            "cube_visible": f"{seen}/{n}",
            "cube_xy_err_mean_cm": float(np.mean(errs) * 100),
            "cube_xy_err_median_cm": float(np.median(errs) * 100),
            "target_err_mean_cm": float(np.mean(terrs) * 100),
            "target_n": len(terrs),
            "obstacles_detected": f"{obs_seen}/{obs_tot}",
        }
        print(name, out[name], flush=True)
    return out


def closed_loop(policy, sx, sy):
    T.VisionTracker = W3.VisionTrackerV3
    M.DR = DR3
    layouts999 = load_layouts("layouts999")
    print("v3 标准档 simple seed999...", flush=True)
    std = T.summary(M.evaluate_layouts(policy, sx, sy, layouts999))
    print(std, flush=True)
    print("v3 域随机化档 simple seed999...", flush=True)
    dr = T.summary(M.evaluate_dr(policy, sx, sy, layouts999))
    print(dr, flush=True)
    return {"standard_simple_seed999": std, "dr_perturbed_simple_seed999": dr}


def main():
    metrics = {"camera": "wrist_camera_v3",
               "definition": {
                   "cam_local_gripperframe": W3.CAM_LOCAL_V3.tolist(),
                   "rigid_tilt_deg": W3.EXTRA_TILT_DEG,
                   "f_local": [float(np.cos(np.radians(28))),
                               float(np.sin(np.radians(28))), 0.0],
                   "basis": "columns [f,r,d], r=-R[:,2] proj, d=f x r, "
                            "det=+1 right-handed, no mirror",
                   "cube_area_k_v3": W3.CUBE_AREA_K_V3}}
    metrics["rigidity"] = rigidity_check()
    print(metrics["rigidity"], flush=True)
    metrics["localization_obs_pose"] = localization_compare()
    with open(os.path.join(HERE, "bc_policy_v0.6.pkl"), "rb") as f:
        ckpt = pickle.load(f)
    metrics["v06_policy_on_v3"] = closed_loop(
        ckpt["policy"], ckpt["scaler_x"], ckpt["scaler_y"])
    with open(os.path.join(HERE, "metrics_camera_v3.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("metrics_camera_v3.json written", flush=True)


if __name__ == "__main__":
    main()
