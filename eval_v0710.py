"""v0.7.10 形状感知评估：校准集扫参定版 + 留出集分档评估。

协议：7 物体族随机尺度 0.85-1.15 / yaw / 桌面位置，
扫描位左目 192px mask。分档：clean（无噪声）/ noisy
（dropout+椒盐）/ occluded（单视角咬口遮挡，双视角融合
第二位横移 6cm、遮挡独立）。校准 seed 与测试 seed 不重叠。
真值长宽/主轴由足迹点云同定义 PCA 计算；抓取候选真值
判据为落在足迹内 + 沿颚口方向真实局部宽度。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import time

import numpy as np

import shape_perception_v0710 as SP

FAMS = list(SP.FAMILIES)


def make_specs(n, seed):
    rng = np.random.default_rng(seed)
    specs = []
    for ep in range(n):
        specs.append({
            "family": FAMS[ep % len(FAMS)],
            "scale": float(rng.uniform(0.85, 1.15)),
            "yaw": float(rng.uniform(0, np.pi)),
            "center": [float(rng.uniform(0.20, 0.34)),
                       float(rng.uniform(-0.12, 0.12))],
            "seed": int(seed + ep * 17),
        })
    return specs


def truth(spec):
    local = SP.footprint_local(spec["family"], spec["scale"],
                               step=0.001)
    xy = local @ SP._rot(spec["yaw"]).T + np.array(spec["center"])
    cen = xy.mean(0)
    X = xy - cen
    w, V = np.linalg.eigh(X.T @ X / len(X))
    major, minor = V[:, 1], V[:, 0]
    proj = X @ np.column_stack([major, minor])
    ext = np.percentile(proj, 99.5, axis=0) \
        - np.percentile(proj, 0.5, axis=0)
    return {"centroid": cen,
            "yaw": float(np.arctan2(major[1], major[0]) % np.pi),
            "length": float(max(ext)), "width": float(min(ext)),
            "aspect": float(np.sqrt(w[1] / max(w[0], 1e-12)))}


def point_inside(point, spec):
    local = (np.asarray(point) - np.array(spec["center"])) \
        @ SP._rot(spec["yaw"]) / spec["scale"]
    return bool(SP.inside_local(local[None, :],
                                spec["family"])[0])


def true_local_width(point, jaw_yaw, spec):
    """沿颚口方向从抓取点双向步进的足迹内总宽度（m）。"""
    d = np.array([np.cos(jaw_yaw), np.sin(jaw_yaw)])
    total = 0.0
    for s in (1, -1):
        t = 0.0
        while t < 0.06 and point_inside(point + s * t * d, spec):
            t += 0.0005
        total += t
    return total


def ang_err_deg(a, b):
    d = abs((a - b) % np.pi)
    return float(np.degrees(min(d, np.pi - d)))


def run_episode(spec, mode, params=None):
    """mode: clean/noisy/occluded_single/occluded_fused"""
    rng = np.random.default_rng(spec["seed"])
    ests = []
    views = [(0.0, mode != "clean", mode.startswith("occluded"))]
    if mode == "occluded_fused":
        views.append((0.06, True, True))
    for lateral, noise, occlude in views:
        _, cam, Rc = SP.set_scan_pose(spec["center"],
                                      lateral=lateral)
        mask = SP.render_mask(spec["center"], spec["yaw"],
                              spec["family"], spec["scale"], rng,
                              noise=noise, occlude=occlude)
        ests.append(SP.estimate_shape(mask, cam, Rc,
                                      **(params or {})))
    return SP.fuse_estimates(ests)


def score(rows):
    aniso = [r for r in rows if r["true_aspect"] > 1.3]
    return {
        "n": len(rows),
        "yaw_err_deg_median_aniso":
            float(np.median([r["yaw_err"] for r in aniso]))
            if aniso else None,
        "yaw_err_deg_p90_aniso":
            float(np.percentile([r["yaw_err"] for r in aniso], 90))
            if aniso else None,
        "centroid_err_cm_mean":
            float(np.mean([r["cen_err"] for r in rows])),
        "length_err_mm_mean":
            float(np.mean([r["len_err"] for r in rows])),
        "width_err_mm_mean":
            float(np.mean([r["wid_err"] for r in rows])),
        "grasp_inside_rate":
            float(np.mean([r["grasp_inside"] for r in rows])),
        "centroid_inside_rate":
            float(np.mean([r["cen_inside"] for r in rows])),
        "grasp_width_err_mm_mean":
            float(np.mean([r["gw_err"] for r in rows])),
        "feasible_rate":
            float(np.mean([r["feasible"] for r in rows])),
        "feasible_correct_rate":
            float(np.mean([r["feasible_correct"] for r in rows])),
        "edge_touch_rate":
            float(np.mean([r["edge_touch"] for r in rows])),
    }


def evaluate(specs, mode, params=None):
    rows = []
    for spec in specs:
        est = run_episode(spec, mode, params)
        tr = truth(spec)
        if est is None:
            continue
        tw = true_local_width(est["grasp_point"],
                              est["jaw_yaw"], spec)
        rows.append({
            "family": spec["family"], "true_aspect": tr["aspect"],
            "yaw_err": ang_err_deg(est["yaw"], tr["yaw"]),
            "cen_err": float(np.linalg.norm(
                est["centroid"] - tr["centroid"]) * 100),
            "len_err": abs(est["length"] - tr["length"]) * 1000,
            "wid_err": abs(est["width"] - tr["width"]) * 1000,
            "grasp_inside": point_inside(est["grasp_point"], spec),
            "cen_inside": point_inside(est["centroid"], spec),
            "gw_err": abs(est["grasp_width"] - tw) * 1000,
            "feasible": est["grasp_feasible"],
            "feasible_correct": bool(est["grasp_feasible"] == (tw <= 0.039)),
            "edge_touch": est["edge_touch"],
            "encoding_finite": bool(np.all(np.isfinite(
                SP.shape_encoding(est)))),
        })
    return rows


def calibrate():
    specs = make_specs(70, seed=7100)
    best = None
    for z in (0.0, 0.010, 0.015, 0.020):
        for pct in (98.0, 99.0, 99.5):
            for shrink in (0.0, 0.003, 0.006):
                p = {"z_plane": z, "extent_pct": pct,
                     "shrink": shrink}
                rows = evaluate(specs, "noisy", p)
                s = score(rows)
                obj = s["length_err_mm_mean"] \
                    + s["width_err_mm_mean"] \
                    + 2 * s["centroid_err_cm_mean"] * 10
                print("calib", p, "obj", round(obj, 2),
                      "len", round(s["length_err_mm_mean"], 1),
                      "wid", round(s["width_err_mm_mean"], 1),
                      "cen", round(s["centroid_err_cm_mean"], 2),
                      flush=True)
                if best is None or obj < best[0]:
                    best = (obj, p, s)
    return best


def make_figure(path="shape_check_v0710.png"):
    """静态核对图：4 异形 mask + 主轴/抓取候选叠加。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = [("bar", 0.6), ("L", 0.4), ("T", 1.1),
             ("dumbbell", 0.9)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (fam, yaw) in zip(axes, cases):
        center = np.array([0.27, 0.0])
        _, cam, Rc = SP.set_scan_pose(center)
        rng = np.random.default_rng(3)
        mask = SP.render_mask(center, yaw, fam, 1.0, rng,
                              noise=True)
        est = SP.estimate_shape(mask, cam, Rc)
        ax.imshow(mask, cmap="gray_r", vmin=0, vmax=1)
        # 世界点投回像素画主轴与抓取点
        def proj(p):
            pc = (np.array([p[0], p[1], SP.Z_PLANE]) - cam) @ Rc
            return (SP.RES / 2 + SP.F_PX * pc[1] / pc[0],
                    SP.RES / 2 + SP.F_PX * pc[2] / pc[0])
        major = np.array([np.cos(est["yaw"]),
                          np.sin(est["yaw"])])
        for s in (-1, 1):
            u, v = proj(est["centroid"]
                        + s * major * est["length"] / 2)
            ax.plot([proj(est["centroid"])[0], u],
                    [proj(est["centroid"])[1], v], "r-", lw=1.5)
        gu, gv = proj(est["grasp_point"])
        ax.plot(gu, gv, "go", ms=8)
        cu, cv = proj(est["centroid"])
        ax.plot(cu, cv, "bx", ms=8)
        ax.set_title(f"{fam} L{est['length']*100:.1f}cm "
                     f"W{est['width']*100:.1f}cm\n"
                     f"graspW{est['grasp_width']*1000:.0f}mm",
                     fontsize=9)
        vs, us = np.nonzero(mask)
        ax.set_xlim(us.min() - 18, us.max() + 18)
        ax.set_ylim(vs.max() + 18, vs.min() - 18)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("v0.7.10 shape mask (red=major axis, "
                 "green=grasp candidate, blue x=centroid)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("figure", path)


if __name__ == "__main__":
    t0 = time.time()
    obj, params, calib_score = calibrate()
    print("CALIB_BEST", params, calib_score, flush=True)
    # 定版参数写回模块默认值后应一致；评估显式传参
    specs = make_specs(210, seed=7200)
    out = {"calibration": {"params": params, "score": calib_score,
                           "n": 70, "seed": 7100},
           "test_n": len(specs), "test_seed": 7200, "modes": {}}
    for mode in ("clean", "noisy", "occluded_single",
                 "occluded_fused"):
        rows = evaluate(specs, mode, params)
        out["modes"][mode] = score(rows)
        out["modes"][mode]["per_family"] = {
            fam: score([r for r in rows if r["family"] == fam])
            for fam in FAMS}
        out["modes"][mode]["encoding_finite_rate"] = float(
            np.mean([r["encoding_finite"] for r in rows]))
        print(mode, {k: round(v, 3) if isinstance(v, float) else v
                     for k, v in out["modes"][mode].items()
                     if not isinstance(v, dict)}, flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(out, open("metrics_v0.7.10.json", "w"),
              ensure_ascii=False, indent=2)
    make_figure()
    print("DONE", out["elapsed_s"], "s")
