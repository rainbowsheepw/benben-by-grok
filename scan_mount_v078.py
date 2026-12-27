"""v0.7.8 双目挂载扫描：对称居中 ±b/2，扫中心位置/倾角/基线。

用户审查 v0.7.7 静态图指出：左右目不对称（左目 z=0、右目
单边外挪 6cm）、6cm 基线近距共同视野差、验证漏检夹爪遮挡。
本脚本采集 grasp_air 三阶段帧（悬停 advance/闭合 close/搬运
carry），对每个候选挂载用合成渲染（96px，同 v4 点云口径）
统计：
- 共同完整入画率：方块在左右目同时不触边（bbox 距边>=2px）、
  可见率>=0.8（mask 面积/无遮挡渲染面积）、左右面积比>=0.65
- 门控通过率：不触边 + 面积比>=0.65（跟踪器实际门控）
- 夹爪本体像素占比（合成 arm mask）
候选：中心 x[-10,-9,-8]cm × y[-5,-6,-7,-8]cm × 倾角
[28,34,40,46]°，基线先固定 3cm；再对优选中心扫基线
2/2.5/3/3.5cm。含旧挂载（不对称 6cm）作对照。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v076 as SK6
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4
import wrist_camera as W
from scan_air_v076 import make_specs, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
IMG, F_PX = W3.IMG, W3.F_PX
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")


def collect_frames(n_ep=16):
    """跑 grasp_air(+carry_air_air)，记录三阶段采样帧。"""
    specs = make_specs(n_ep, dr=False)
    frames = []  # (stage, qpos, target, obstacles)
    for ep, (tgt, obs, ac, _) in enumerate(specs):
        rec = []

        def record(step, stage, dq, cb, vision, o):
            rec.append((stage, E.DATA.qpos.copy()))

        cb = SK6.CerebellumV076(models, tgt, obs, record=record,
                                rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            if r.get("holding"):
                dest = ac["pos"] + np.array([-0.05, 0.08, 0.03])
                cb.carry_air_air(dest, 50.0)
        finally:
            cb.close()
        stages = [s for s, _ in rec]

        def pick(stage, fracs, label):
            idx = [i for i, s in enumerate(stages) if s == stage]
            for fr in fracs:
                if idx:
                    frames.append((label,
                                   rec[idx[int(fr * (len(idx) - 1))]][1],
                                   tgt, obs))
        pick("advance", [0.1, 0.3, 0.5, 0.7], "hover")
        pick("close", [0.5, 0.85], "close")
        pick("carry", [0.3, 0.6], "carry")
        print("collect", ep, r["status"], len(frames), flush=True)
    return frames


def frame_points(qpos, target, obstacles):
    """一帧的点云（cube/arm/other 标签），世界坐标。"""
    E.DATA.qpos[:] = qpos
    mujoco.mj_forward(E.MODEL, E.DATA)
    rng = np.random.default_rng(11)
    cube_c = E.cube_pos()
    cube_R = E.DATA.body("cube").xmat.reshape(3, 3)
    half = float(E.MODEL.geom_size[E.MODEL.geom("cube_geom").id][0])
    cube_pts = W4._CUBE_PTS * (half / 0.018) @ cube_R.T + cube_c
    arm_pts = W3._arm_points(rng)
    other = []
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.55, 26),
                         np.linspace(-0.35, 0.35, 26))
    other.append(np.column_stack(
        [gx.ravel(), gy.ravel(), np.zeros(gx.size)]))
    for o in obstacles:
        c = np.array([o["xy"][0], o["xy"][1], o["h"] / 2])
        if o["type"] == "box":
            other.append(W._box_points(
                c, np.array([o["r"], o["r"] * 0.85, o["h"] / 2]),
                rng=rng))
        else:
            other.append(W._cyl_points(c, o["r"], o["h"], rng=rng))
    other_pts = np.vstack(other)
    pts = np.vstack([cube_pts, arm_pts, other_pts])
    lab = np.concatenate([np.full(len(cube_pts), 1),
                          np.full(len(arm_pts), 2),
                          np.full(len(other_pts), 3)])
    Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    return pts, lab, len(cube_pts), E.tip_pos(), Rg


def render_labels(pts, lab, cam, Rc):
    """合成渲染标签图（1=cube 2=arm 3=other），2x2 splat。"""
    rel = pts - cam
    pc = rel @ Rc
    ok = pc[:, 0] > 0.03
    pc, lb = pc[ok], lab[ok]
    u = np.round(IMG / 2 + F_PX * pc[:, 1] / pc[:, 0]).astype(int)
    v = np.round(IMG / 2 + F_PX * pc[:, 2] / pc[:, 0]).astype(int)
    inb = (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
    u, v, dep, lb = u[inb], v[inb], pc[inb, 0], lb[inb]
    us, vs, ds, ls = [], [], [], []
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        us.append(np.clip(u + du, 0, IMG - 1))
        vs.append(np.clip(v + dv, 0, IMG - 1))
        ds.append(dep)
        ls.append(lb)
    u = np.concatenate(us); v = np.concatenate(vs)
    dep = np.concatenate(ds); lb = np.concatenate(ls)
    order = np.argsort(-dep)
    img = np.zeros(IMG * IMG, dtype=np.int8)
    img[v[order] * IMG + u[order]] = lb[order]
    return img.reshape(IMG, IMG)


def eye_metrics(pts, lab, n_cube, cam, Rc):
    img = render_labels(pts, lab, cam, Rc)
    cube_only = render_labels(pts[:n_cube], lab[:n_cube], cam, Rc)
    m = img == 1
    n = int(m.sum())
    n_exp = int((cube_only == 1).sum())
    grip = float((img == 2).mean())
    if n < 6:
        return {"n": n, "n_exp": n_exp, "grip": grip,
                "edge_ok": False, "vis": 0.0}
    vs, us = np.nonzero(m)
    edge_ok = bool(us.min() >= 2 and us.max() <= IMG - 3
                   and vs.min() >= 2 and vs.max() <= IMG - 3)
    return {"n": n, "n_exp": n_exp, "grip": grip,
            "edge_ok": edge_ok,
            "vis": float(n / max(n_exp, 1))}


def mount_poses(tip, Rg, center, tilt_deg, baseline,
                symmetric=True):
    """左右目位姿。center: 夹爪系中心 local (x,y,0)；
    对称时左目 z=+b/2、右目 z=-b/2（r=-z 轴，左=-r*b/2）；
    不对称（旧）左目 z=0、右目 z=-b。光轴平行倾 tilt。"""
    tilt = np.radians(tilt_deg)
    f = Rg @ np.array([np.cos(tilt), np.sin(tilt), 0.0])
    f = f / np.linalg.norm(f)
    r0 = -Rg[:, 2]
    d = np.cross(f, r0); d /= np.linalg.norm(d)
    r = np.cross(d, f)
    Rc = np.column_stack([f, r, d])
    c = tip + Rg @ np.asarray(center, dtype=float)
    if symmetric:
        return (c - r * baseline / 2, Rc), (c + r * baseline / 2, Rc)
    return (c, Rc), (c + r * baseline, Rc)


def eval_mount(frames_pts, center, tilt, baseline, symmetric=True):
    per = {}
    for stage, pts, lab, n_cube, tip, Rg in frames_pts:
        (cam_l, Rc), (cam_r, _) = mount_poses(
            tip, Rg, center, tilt, baseline, symmetric)
        ml = eye_metrics(pts, lab, n_cube, cam_l, Rc)
        mr = eye_metrics(pts, lab, n_cube, cam_r, Rc)
        ratio = (min(ml["n"], mr["n"]) / max(ml["n"], mr["n"])
                 if max(ml["n"], mr["n"]) > 0 else 0.0)
        gate = ml["edge_ok"] and mr["edge_ok"] and ratio >= 0.65
        complete = gate and ml["vis"] >= 0.8 and mr["vis"] >= 0.8
        per.setdefault(stage, []).append(
            {"gate": gate, "complete": complete,
             "grip_l": ml["grip"], "grip_r": mr["grip"],
             "vis_l": ml["vis"], "vis_r": mr["vis"],
             "n_l": ml["n"], "n_r": mr["n"]})
    out = {}
    for stage, rows in per.items():
        out[stage] = {
            "n": len(rows),
            "gate_rate": float(np.mean([r["gate"] for r in rows])),
            "complete_rate": float(np.mean(
                [r["complete"] for r in rows])),
            "grip_l": float(np.mean([r["grip_l"] for r in rows])),
            "grip_r": float(np.mean([r["grip_r"] for r in rows])),
            "vis_l": float(np.mean([r["vis_l"] for r in rows])),
            "vis_r": float(np.mean([r["vis_r"] for r in rows]))}
    return out


def score(out):
    # 悬停（接物对准）权重最高，闭合/搬运次之，夹爪占比惩罚
    s = (3 * out["hover"]["complete_rate"]
         + out["close"]["complete_rate"]
         + out["carry"]["complete_rate"]
         + 2 * out["hover"]["gate_rate"])
    s -= 0.5 * (out["hover"]["grip_l"] + out["hover"]["grip_r"])
    return s


def main():
    frames = collect_frames(16)
    frames_pts = []
    for stage, qpos, tgt, obs in frames:
        pts, lab, n_cube, tip, Rg = frame_points(qpos, tgt, obs)
        frames_pts.append((stage, pts, lab, n_cube, tip, Rg))
    from collections import Counter
    print("frames", Counter(s for s, *_ in frames_pts), flush=True)

    results = []
    # 旧挂载对照（不对称 6cm）
    old = eval_mount(frames_pts, [-0.10, -0.05, 0], 28, 0.06,
                     symmetric=False)
    results.append({"name": "old_asym_b6", "center": [-10, -5],
                    "tilt": 28, "baseline_cm": 6, "sym": False,
                    "score": score(old), **old})
    print("old_asym_b6", json.dumps(old), flush=True)
    # 对称 b=6 对照
    sym6 = eval_mount(frames_pts, [-0.10, -0.05, 0], 28, 0.06)
    results.append({"name": "sym_b6", "center": [-10, -5],
                    "tilt": 28, "baseline_cm": 6, "sym": True,
                    "score": score(sym6), **sym6})
    print("sym_b6", json.dumps(sym6), flush=True)

    for x in (-0.10, -0.09, -0.08):
        for y in (-0.05, -0.06, -0.07, -0.08):
            for tilt in (28, 34, 40, 46):
                out = eval_mount(frames_pts, [x, y, 0], tilt, 0.03)
                results.append({
                    "name": f"c{x*100:.0f}_{y*100:.0f}_t{tilt}_b3",
                    "center": [x * 100, y * 100], "tilt": tilt,
                    "baseline_cm": 3, "sym": True,
                    "score": score(out), **out})
    results.sort(key=lambda r: -r["score"])
    print("\n== top12 (b=3cm scan + controls) ==")
    for r in results[:12]:
        print(f"{r['name']:22s} score={r['score']:.2f} "
              f"hover comp/gate={r['hover']['complete_rate']:.2f}/"
              f"{r['hover']['gate_rate']:.2f} "
              f"close={r['close']['complete_rate']:.2f} "
              f"carry={r['carry']['complete_rate']:.2f} "
              f"gripL/R={r['hover']['grip_l']:.2f}/"
              f"{r['hover']['grip_r']:.2f}", flush=True)

    # 优选中心（取扫描前 4 个不同中心/倾角）扫基线
    top = [r for r in results if r["baseline_cm"] == 3][:4]
    base_results = []
    for r in top:
        for b in (0.02, 0.025, 0.03, 0.035):
            out = eval_mount(frames_pts,
                             [r["center"][0] / 100,
                              r["center"][1] / 100, 0],
                             r["tilt"], b)
            base_results.append({
                "name": f"c{r['center'][0]:.0f}_{r['center'][1]:.0f}"
                        f"_t{r['tilt']}_b{b*100:g}",
                "center": r["center"], "tilt": r["tilt"],
                "baseline_cm": b * 100, "sym": True,
                "score": score(out), **out})
    base_results.sort(key=lambda r: -r["score"])
    print("\n== baseline scan at top centers ==")
    for r in base_results:
        print(f"{r['name']:22s} score={r['score']:.2f} "
              f"hover comp/gate={r['hover']['complete_rate']:.2f}/"
              f"{r['hover']['gate_rate']:.2f} "
              f"close={r['close']['complete_rate']:.2f} "
              f"carry={r['carry']['complete_rate']:.2f} "
              f"gripL/R={r['hover']['grip_l']:.2f}/"
              f"{r['hover']['grip_r']:.2f}", flush=True)
    json.dump({"scan_b3": results, "scan_baseline": base_results},
              open(os.path.join(HERE, "scan_mount_v078.json"), "w"),
              ensure_ascii=False, indent=2)
    print("saved scan_mount_v078.json", flush=True)


if __name__ == "__main__":
    main()
