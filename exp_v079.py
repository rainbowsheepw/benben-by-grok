"""v0.7.9 消融实验：融合权重/自适应/单目眼/挂载微调。

用法: python exp_v079.py <variant> <n> <std|dr>
结果写 eval_parts/v079_<variant>_<std|dr>_n<n>.json（含逐集行）
协议同 eval_v078（seed8000 规格，配对种子）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import sys
import numpy as np

import grasp_v07 as G
import skills_v07 as SK
import skills_v079 as SK9
from scan_air_v076 import make_specs, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")

C = np.array([-0.100, -0.080, 0.0])
VARIANTS = {
    # 融合权重扫描（固定）
    "fuse03": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.3},
    "fuse05": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5},
    "fuse065": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.65},
    "fuse08": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.8},
    "adaptive": {"FUSE_MODE": "adaptive"},
    "adaptive_right": {"FUSE_MODE": "adaptive", "MONO_EYE": "right"},
    "fuse05_right": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
                     "MONO_EYE": "right"},
    # 挂载微调（自适应融合下）
    "b25_t34": {"STEREO_BASELINE": 0.025},
    "b35_t34": {"STEREO_BASELINE": 0.035},
    "b30_t30": {"STEREO_TILT_DEG": 30.0},
    "b30_t38": {"STEREO_TILT_DEG": 38.0},
    "b35_t38": {"STEREO_BASELINE": 0.035, "STEREO_TILT_DEG": 38.0},
    "b25_t30": {"STEREO_BASELINE": 0.025, "STEREO_TILT_DEG": 30.0},
    "center_up1": {"STEREO_CENTER": C + [0, -0.01, 0]},
    "center_fwd1": {"STEREO_CENTER": C + [0.01, 0, 0]},
    "center_back1": {"STEREO_CENTER": C + [-0.01, 0, 0]},
    # 跟踪平滑
    "ema04": {"EMA_ALPHA": 0.4},
    "ema07": {"EMA_ALPHA": 0.7},
    "bbox38": {"STEREO_MAX_BBOX_W": 38},
    "bbox52": {"STEREO_MAX_BBOX_W": 52},
    # 抓取 Z 偏置扫描（cm，挂载锁定后主线）
    "zb_m20": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": -0.020},
    "zb_m10": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": -0.010},
    "zb_m05": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": -0.005},
    "zb_0": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": 0.0},
    "zb_p05": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": 0.005},
    "zb_p10": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": 0.010},
    "zb_p20": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5, "AIR_Z_BIAS": 0.020},
    # 门控防抖（固定融合 0.5 与 v0.7.8 同口径对比）
    "gate_hard": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
                  "GATE_MODE": "hard"},
    "gate_hold": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
                  "GATE_MODE": "hold"},
    "gate_smooth": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
                    "GATE_MODE": "smooth"},
    # Z 偏置延伸 + 组合（zb_p05 std50/DR40 初筛最优）
    "zb_p15": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
               "AIR_Z_BIAS": 0.015},
    "combo_p05_hold": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
                       "AIR_Z_BIAS": 0.005, "GATE_MODE": "hold"},
    "combo_p05_smooth": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.5,
                         "AIR_Z_BIAS": 0.005, "GATE_MODE": "smooth"},
    "combo_p05_adaptive": {"FUSE_MODE": "adaptive",
                           "AIR_Z_BIAS": 0.005},
    "combo_p10_adaptive": {"FUSE_MODE": "adaptive",
                           "AIR_Z_BIAS": 0.010},
    "combo_p05_adaptive_hold": {"FUSE_MODE": "adaptive",
                                "AIR_Z_BIAS": 0.005,
                                "GATE_MODE": "hold"},
    "combo_p05_fuse03": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.3,
                         "AIR_Z_BIAS": 0.005},
    "combo_p10_fuse03": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.3,
                         "AIR_Z_BIAS": 0.010},
    "combo_p05_fuse065": {"FUSE_MODE": "fixed", "FUSE_WEIGHT": 0.65,
                          "AIR_Z_BIAS": 0.005},
}


def jump_stats(log):
    """悬停->闭合过渡段（advance/close）来源切换跳变统计。"""
    seg = [j for j in log if j["stage"] in ("advance", "close")]
    sw = [j["raw_jump_cm"] for j in seg
          if j["switch"] and j["raw_jump_cm"] is not None]
    allj = [j["raw_jump_cm"] for j in seg
            if j["raw_jump_cm"] is not None]
    gate_fail = sum(1 for j in seg
                    if j["gate"] not in ("ok", "ground/closed", None))
    return {"n_updates": len(seg), "gate_fail": gate_fail,
            "gate_fail_rate": gate_fail / max(len(seg), 1),
            "n_switch": len(sw),
            "switch_jump_cm_mean":
                float(np.mean(sw)) if sw else None,
            "switch_jump_cm_max":
                float(np.max(sw)) if sw else None,
            "jump_cm_p90":
                float(np.percentile(allj, 90)) if allj else None}


def run(variant, n, dr):
    overrides = VARIANTS[variant]
    cls = type("V079x", (SK9.CerebellumV079,), overrides)
    specs = make_specs(n, dr=dr)
    rows = []
    for ep, (tgt, obs, ac, drspec) in enumerate(specs):
        cb = cls(models, tgt, obs, dr=drspec,
                 rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            rows.append({
                "ep": ep,
                "success": r["status"] == "success",
                "holding": bool(r.get("holding")),
                "hand_contact": bool(r.get("hand_contact")),
                "seat_depth_cm": r.get("seat_depth_cm"),
                "err_cm": r["end_err_est_m"] * 100,
                "stereo_ok": cb.vision.stereo_ok,
                "fuse_w_mean": cb.vision.fuse_w_mean,
                "jump": jump_stats(cb.vision.jump_log),
                "gate": dict(cb.vision.gate_counts)})
            print(variant, "dr" if dr else "std", ep,
                  rows[-1]["holding"], flush=True)
        finally:
            cb.close()
    held = [r for r in rows if r["holding"]]
    out = {"variant": variant, "n": n, "dr": dr,
           "overrides": {k: (v.tolist() if isinstance(v, np.ndarray)
                             else v) for k, v in overrides.items()},
           "held_rate": float(np.mean([r["holding"] for r in rows])),
           "success_rate": float(np.mean(
               [r["success"] for r in rows])),
           "hand_contact_rate": float(np.mean(
               [r["hand_contact"] for r in rows])),
           "err_cm_held": float(np.mean(
               [r["err_cm"] for r in held])) if held else None,
           "fuse_w_mean": float(np.mean(
               [r["fuse_w_mean"] for r in rows
                if r["fuse_w_mean"] is not None])),
           "jump": {
               k: float(np.mean([r["jump"][k] for r in rows
                                 if r["jump"][k] is not None]))
               for k in ("gate_fail_rate", "n_switch",
                         "switch_jump_cm_mean",
                         "switch_jump_cm_max", "jump_cm_p90")},
           "rows": rows}
    os.makedirs(os.path.join(HERE, "eval_parts"), exist_ok=True)
    fn = os.path.join(
        HERE, "eval_parts",
        f"v079_{variant}_{'dr' if dr else 'std'}_n{n}.json")
    json.dump(out, open(fn, "w"), ensure_ascii=False, indent=2)
    print("RESULT", variant, "dr" if dr else "std", n,
          "held", out["held_rate"], "fuse_w",
          round(out["fuse_w_mean"], 3), flush=True)
    return out


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3] == "dr")
