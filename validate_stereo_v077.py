"""双目数值验证：位姿/基线/光轴刚性 + 空中 z 测距误差对比单目 v4。

观测位（search 末端位）下随机空中方块 60 个，渲染左右图，
单目 v4 面积/包围盒测距 vs 双目三角化（基线 4/5/6cm，
含像素量化+匹配噪声，及标定残差 DR 一档）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4
import wrist_stereo_v077 as ST

HERE = os.path.dirname(os.path.abspath(__file__))


def set_observe_pose():
    E.DATA.qpos[:6] = [0, -0.3, 0.6, 0.4, 1.57, E.GRIP_OPEN]
    E.DATA.qvel[:] = 0
    for _ in range(300):
        dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH,
                     gain_p=0.5, max_dq=0.05)
        E.DATA.qpos[:5] += dq[:5]
        mujoco.mj_forward(E.MODEL, E.DATA)


def rigidity_check():
    """随机关节角下双相机相对位姿恒定性 + 基线/光轴夹角。"""
    rng = np.random.default_rng(3)
    base_err, ang_err, det_l, det_r = [], [], [], []
    rels = []
    for _ in range(200):
        E.DATA.qpos[:6] = rng.uniform(E.Q_MIN, E.Q_MAX)
        E.DATA.qpos[5] = E.GRIP_OPEN
        mujoco.mj_forward(E.MODEL, E.DATA)
        (cam_l, Rc_l), (cam_r, Rc_r) = ST.stereo_poses(0.05)
        base_err.append(abs(np.linalg.norm(cam_r - cam_l) - 0.05))
        ang_err.append(np.degrees(np.arccos(np.clip(
            Rc_l[:, 0] @ Rc_r[:, 0], -1, 1))))
        det_l.append(np.linalg.det(Rc_l))
        det_r.append(np.linalg.det(Rc_r))
        Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        rels.append(Rg.T @ (cam_l - E.tip_pos()))
    rels = np.array(rels)
    return {"baseline_err_mm_max": float(np.max(base_err) * 1000),
            "optical_axis_angle_deg_max": float(np.max(ang_err)),
            "det_left": float(np.mean(det_l)),
            "det_right": float(np.mean(det_r)),
            "cam_local_mean_cm": (rels.mean(0) * 100).tolist(),
            "cam_local_std_mm": (rels.std(0) * 1000).tolist()}


def main():
    W3.CAM_LOCAL_V3 = ST.CAM_LOCAL_L.copy()
    out = {"rigidity": rigidity_check()}
    print("rigidity", json.dumps(out["rigidity"]), flush=True)
    set_observe_pose()
    W3.CAM_LOCAL_V3 = ST.CAM_LOCAL_L.copy()
    (cam_l, Rc), _ = ST.stereo_poses(0.06)
    out["observe_cam_l"] = cam_l.tolist()
    out["observe_tip"] = E.tip_pos().tolist()
    rng = np.random.default_rng(2027)
    target = np.array([0.30, -0.10])
    obstacles = []
    rows = {k: [] for k in ("mono", "stereo4", "stereo5",
                            "stereo6", "stereo5_calibdr")}
    disp = []
    for i in range(60):
        ac = G.sample_air_cube(rng)
        E.DATA.qpos[6:9] = ac["pos"]
        E.DATA.qpos[9:13] = ac["quat"]
        mujoco.mj_forward(E.MODEL, E.DATA)
        img_l = ST._render_from(cam_l, Rc, target, obstacles,
                                np.random.default_rng(100 + i))
        mono = W4.estimate_v4(img_l, plane_fusion=False)["cube"]
        if mono is not None:
            rows["mono"].append(mono - ac["pos"])
        for b, key in ((0.04, "stereo4"), (0.05, "stereo5"),
                       (0.06, "stereo6")):
            _, Rc2 = ST.stereo_poses(b)[1]
            cam_r = cam_l + Rc[:, 1] * b
            img_r = ST._render_from(cam_r, Rc2, target, obstacles,
                                    np.random.default_rng(200 + i))
            est, info = ST.estimate_stereo(
                img_l, img_r, baseline=b,
                rng=np.random.default_rng(300 + i))
            if est is not None:
                rows[key].append(est - ac["pos"])
                if key == "stereo5":
                    disp.append(info["disparity_px"])
                    est2, _ = ST.estimate_stereo(
                        img_l, img_r, baseline=b,
                        rng=np.random.default_rng(400 + i),
                        calib=ST.sample_stereo_calib(
                            np.random.default_rng(500 + i)))
                    if est2 is not None:
                        rows["stereo5_calibdr"].append(
                            est2 - ac["pos"])
    for k, v in rows.items():
        v = np.array(v)
        out[k] = {"n": len(v),
                  "z_bias_cm": float(v[:, 2].mean() * 100),
                  "z_mae_cm": float(np.abs(v[:, 2]).mean() * 100),
                  "xyz_mae_cm": float(np.linalg.norm(
                      v, axis=1).mean() * 100),
                  "bias_cm": (v.mean(0) * 100).tolist()}
        print(k, json.dumps(out[k]), flush=True)
    out["disparity_px_stereo5"] = {
        "mean": float(np.mean(disp)), "min": float(np.min(disp)),
        "max": float(np.max(disp))}
    print("disp", out["disparity_px_stereo5"], flush=True)
    json.dump(out, open(os.path.join(
        HERE, "stereo_validate_v077.json"), "w"),
        ensure_ascii=False, indent=2)




def main_inview():
    """视野内协议：方块在光轴附近（接近/对准阶段实际工况）。"""
    set_observe_pose()
    W3.CAM_LOCAL_V3 = ST.CAM_LOCAL_L.copy()
    (cam_l, Rc), _ = ST.stereo_poses(0.06)
    rng = np.random.default_rng(777)
    target = np.array([0.30, -0.10])
    rows = {k: [] for k in ("mono", "stereo4", "stereo5",
                            "stereo6", "stereo5_calibdr")}
    for i in range(60):
        dist = rng.uniform(0.15, 0.42)
        off = rng.normal(0, 0.035, 2)
        pos = cam_l + Rc @ np.array([dist, off[0], off[1]])
        if pos[2] < 0.05:
            continue
        ac = G.sample_air_cube(rng)
        E.DATA.qpos[6:9] = pos
        E.DATA.qpos[9:13] = ac["quat"]
        mujoco.mj_forward(E.MODEL, E.DATA)
        img_l = ST._render_from(cam_l, Rc, target, [],
                                np.random.default_rng(100 + i))
        mono = W4.estimate_v4(img_l, plane_fusion=False)["cube"]
        if mono is not None:
            rows["mono"].append(mono - pos)
        for b, key in ((0.04, "stereo4"), (0.05, "stereo5"),
                       (0.06, "stereo6")):
            cam_r = cam_l + Rc[:, 1] * b
            img_r = ST._render_from(cam_r, Rc, target, [],
                                    np.random.default_rng(200 + i))
            est, _ = ST.estimate_stereo(
                img_l, img_r, baseline=b,
                rng=np.random.default_rng(300 + i))
            if est is not None:
                rows[key].append(est - pos)
                if key == "stereo5":
                    est2, _ = ST.estimate_stereo(
                        img_l, img_r, baseline=b,
                        rng=np.random.default_rng(400 + i),
                        calib=ST.sample_stereo_calib(
                            np.random.default_rng(500 + i)))
                    if est2 is not None:
                        rows["stereo5_calibdr"].append(est2 - pos)
    out = {}
    for k, v in rows.items():
        v = np.array(v)
        out[k] = {"n": len(v),
                  "z_bias_cm": float(v[:, 2].mean() * 100),
                  "z_mae_cm": float(np.abs(v[:, 2]).mean() * 100),
                  "xyz_mae_cm": float(np.linalg.norm(
                      v, axis=1).mean() * 100)}
        print("inview", k, json.dumps(out[k]), flush=True)
    prev = json.load(open(os.path.join(
        HERE, "stereo_validate_v077.json")))
    prev["inview"] = out
    json.dump(prev, open(os.path.join(
        HERE, "stereo_validate_v077.json"), "w"),
        ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main(); main_inview()
