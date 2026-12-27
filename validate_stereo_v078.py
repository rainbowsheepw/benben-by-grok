"""v0.7.8 双目数值验证：对称刚性 + 测距误差（视野内协议）。

- 刚性：200 随机关节角，基线误差/光轴夹角/det/左右目
  local 坐标恒定性与对称性（z=±b/2、中心 z=0）。
- 测距：观测位空中方块（光轴附近，接近/对准工况，同
  v0.7.7 inview 协议 seed777），单目左目 v4 vs 对称双目
  基线 2/2.5/3/3.5cm（含像素量化+匹配噪声）+ 定版基线
  标定残差 DR 一档。报 n（门控通过数）/z 偏差/z MAE。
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
import wrist_stereo_v077 as ST7
import wrist_stereo_v078 as ST

HERE = os.path.dirname(os.path.abspath(__file__))


def rigidity_check():
    rng = np.random.default_rng(3)
    base_err, ang_err, det_l, det_r = [], [], [], []
    rels_l, rels_r = [], []
    for _ in range(200):
        E.DATA.qpos[:6] = rng.uniform(E.Q_MIN, E.Q_MAX)
        E.DATA.qpos[5] = E.GRIP_OPEN
        mujoco.mj_forward(E.MODEL, E.DATA)
        (cam_l, Rc_l), (cam_r, Rc_r) = ST.stereo_poses()
        base_err.append(abs(np.linalg.norm(cam_r - cam_l)
                            - ST.BASELINE_M))
        ang_err.append(np.degrees(np.arccos(np.clip(
            Rc_l[:, 0] @ Rc_r[:, 0], -1, 1))))
        det_l.append(np.linalg.det(Rc_l))
        det_r.append(np.linalg.det(Rc_r))
        Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        rels_l.append(Rg.T @ (cam_l - E.tip_pos()))
        rels_r.append(Rg.T @ (cam_r - E.tip_pos()))
    rels_l, rels_r = np.array(rels_l), np.array(rels_r)
    return {
        "baseline_cm": ST.BASELINE_M * 100,
        "center_local_cm": (ST.CENTER_LOCAL * 100).tolist(),
        "tilt_deg": ST.TILT_DEG,
        "baseline_err_mm_max": float(np.max(base_err) * 1000),
        "optical_axis_angle_deg_max": float(np.max(ang_err)),
        "det_left": float(np.mean(det_l)),
        "det_right": float(np.mean(det_r)),
        "left_local_mean_cm": (rels_l.mean(0) * 100).tolist(),
        "right_local_mean_cm": (rels_r.mean(0) * 100).tolist(),
        "left_local_std_mm": (rels_l.std(0) * 1000).tolist(),
        "right_local_std_mm": (rels_r.std(0) * 1000).tolist(),
        "symmetry_center_z_cm": float(
            (rels_l.mean(0)[2] + rels_r.mean(0)[2]) / 2 * 100)}


def set_observe_pose():
    E.DATA.qpos[:6] = [0, -0.3, 0.6, 0.4, 1.57, E.GRIP_OPEN]
    E.DATA.qvel[:] = 0
    for _ in range(300):
        dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH,
                     gain_p=0.5, max_dq=0.05)
        E.DATA.qpos[:5] += dq[:5]
        mujoco.mj_forward(E.MODEL, E.DATA)


def ranging():
    set_observe_pose()
    target = np.array([0.30, -0.10])
    baselines = (0.02, 0.025, 0.03, 0.035)
    keys = ["mono_left"] + [f"stereo{b*100:g}" for b in baselines] \
        + ["stereo_final_calibdr", "old_asym_b6"]
    rows = {k: [] for k in keys}
    gate = {k: {} for k in keys}
    rng = np.random.default_rng(777)
    # 光轴中心点以定版双目中心相机为参照（同 v0.7.7 协议形状）
    (cam_l0, Rc), _ = ST.stereo_poses()
    cam_c = cam_l0 + Rc[:, 1] * (ST.BASELINE_M / 2)
    samples = []
    for i in range(60):
        dist = rng.uniform(0.15, 0.42)
        off = rng.normal(0, 0.035, 2)
        pos = cam_c + Rc @ np.array([dist, off[0], off[1]])
        if pos[2] < 0.05:
            continue
        ac = G.sample_air_cube(rng)
        samples.append((pos, ac["quat"]))
    for i, (pos, quat) in enumerate(samples):
        E.DATA.qpos[6:9] = pos
        E.DATA.qpos[9:13] = quat
        mujoco.mj_forward(E.MODEL, E.DATA)
        # 单目左目（定版挂载左目）
        with ST._cam_ctx():
            (cam_l, Rc_l), _ = ST.stereo_poses()
            img_l = ST._render_res(cam_l, Rc_l, target, [],
                                   np.random.default_rng(100 + i))
            mono = W4.estimate_v4(ST._downsample96(img_l),
                                  plane_fusion=False)["cube"]
        if mono is not None:
            rows["mono_left"].append(mono - pos)
        for b in baselines:
            key = f"stereo{b*100:g}"
            (cl, Rcl), (cr, _) = ST.stereo_poses(baseline=b)
            il = ST._render_res(cl, Rcl, target, [],
                                np.random.default_rng(100 + i))
            ir = ST._render_res(cr, Rcl, target, [],
                                np.random.default_rng(200 + i))
            est, info = ST.estimate_stereo(
                il, ir, baseline=b,
                rng=np.random.default_rng(300 + i))
            g = info.get("gate", "?")
            gate[key][g] = gate[key].get(g, 0) + 1
            if est is not None:
                rows[key].append(est - pos)
            if b == ST.BASELINE_M:
                est2, info2 = ST.estimate_stereo(
                    il, ir, baseline=b,
                    rng=np.random.default_rng(400 + i),
                    calib=ST.sample_stereo_calib(
                        np.random.default_rng(500 + i)))
                if est2 is not None:
                    rows["stereo_final_calibdr"].append(est2 - pos)
        # 旧挂载对照（不对称 6cm，中心 -10,-5 倾28）
        old_center = np.array([-0.10, -0.05, 0.0])
        Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        tilt = np.radians(28.0)
        f = Rg @ np.array([np.cos(tilt), np.sin(tilt), 0.0])
        f /= np.linalg.norm(f)
        d = np.cross(f, -Rg[:, 2]); d /= np.linalg.norm(d)
        r = np.cross(d, f)
        Rc_old = np.column_stack([f, r, d])
        cam_old_l = E.tip_pos() + Rg @ old_center
        cam_old_r = cam_old_l + r * 0.06
        il = ST7._render_from(cam_old_l, Rc_old, target, [],
                              np.random.default_rng(100 + i))
        ir = ST7._render_from(cam_old_r, Rc_old, target, [],
                              np.random.default_rng(200 + i))
        # 旧估计器几何（左目 z=0 右偏 6cm）
        W3.CAM_LOCAL_V3 = old_center.copy()
        W3.EXTRA_TILT_DEG = 28.0
        est, info = ST7.estimate_stereo(
            il, ir, baseline=0.06,
            rng=np.random.default_rng(300 + i))
        g = info.get("gate", "?") if isinstance(info, dict) else "?"
        if est is not None:
            rows["old_asym_b6"].append(est - pos)
    out = {"n_samples": len(samples)}
    for k, v in rows.items():
        if v:
            v = np.array(v)
            out[k] = {"n": len(v),
                      "gate_pass_rate": len(v) / len(samples),
                      "z_bias_cm": float(v[:, 2].mean() * 100),
                      "z_mae_cm": float(np.abs(v[:, 2]).mean() * 100),
                      "xyz_mae_cm": float(
                          np.linalg.norm(v, axis=1).mean() * 100),
                      "gate_counts": gate.get(k, {})}
        else:
            out[k] = {"n": 0, "gate_pass_rate": 0.0}
        print("ranging", k, json.dumps(out[k]), flush=True)
    return out


def main():
    out = {"rigidity": rigidity_check()}
    print("rigidity", json.dumps(out["rigidity"]), flush=True)
    out["ranging_inview"] = ranging()
    json.dump(out, open(os.path.join(
        HERE, "stereo_validate_v078.json"), "w"),
        ensure_ascii=False, indent=2)
    print("saved stereo_validate_v078.json", flush=True)


if __name__ == "__main__":
    main()
