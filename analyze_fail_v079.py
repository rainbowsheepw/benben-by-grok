"""v0.7.9 失败归因分析：读 diag_fail_v079 原始行分类对比。

分类（失败集，优先级从上到下，阈值见 classify）：
- slip_after_release 搬运滑脱：松手后持物、最终未持物
- squeeze_fly 顶挤飞：close 期间方块位移>3cm 或穿透>8mm
- z_high_empty Z偏高抓空：advance 末估计 dz>+2cm
- z_low Z偏低：advance 末估计 dz<-2cm（未挤飞）
- xy_eccentric XY偏心：advance 末估计水平误差>3cm
  或 close 末座位横向 |local_z-0.5|>2.5cm
- other_empty 其他抓空
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def classify(r):
    if r["holding"]:
        return "held"
    if r["held_after_release"]:
        return "slip_after_release"
    if (r["close_disp_cm"] or 0) > 3.0 or (r["pen_mm"] or 0) > 8:
        return "squeeze_fly"
    err = r["adv_est_err_cm"]
    if err is not None:
        if err[2] > 2.0:
            return "z_high_empty"
        if err[2] < -2.0:
            return "z_low"
        if np.hypot(err[0], err[1]) > 3.0:
            return "xy_eccentric"
    loc = r["close_last_local_cm"]
    if loc is not None and abs(loc[2] - 0.5) > 2.5:
        return "xy_eccentric"
    return "other_empty"


def stats(rows, key_fn):
    vals = [key_fn(r) for r in rows]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)),
            "median": float(np.median(vals)), "n": len(vals)}


def main():
    out = {}
    for variant in ("mono", "stereo"):
        for mode in ("std", "dr"):
            fn = os.path.join(HERE, "eval_parts",
                              f"v079_fail_{variant}_{mode}.json")
            if not os.path.exists(fn):
                continue
            d = json.load(open(fn))
            rows = d["rows"]
            cats = {}
            for r in rows:
                cats[classify(r)] = cats.get(classify(r), 0) + 1
            held = [r for r in rows if r["holding"]]
            fail = [r for r in rows if not r["holding"]]
            out[f"{variant}_{mode}"] = {
                "n": d["n"], "held_rate": d["held_rate"],
                "categories": cats,
                "fail_rate_by_cat": {
                    k: v / d["n"] for k, v in cats.items()
                    if k != "held"},
                "adv_dz_cm_held": stats(
                    held, lambda r: r["adv_est_err_cm"][2]
                    if r["adv_est_err_cm"] else None),
                "adv_dz_cm_fail": stats(
                    fail, lambda r: r["adv_est_err_cm"][2]
                    if r["adv_est_err_cm"] else None),
                "adv_xy_err_cm_held": stats(
                    held, lambda r: float(np.hypot(
                        r["adv_est_err_cm"][0],
                        r["adv_est_err_cm"][1]))
                    if r["adv_est_err_cm"] else None),
                "adv_xy_err_cm_fail": stats(
                    fail, lambda r: float(np.hypot(
                        r["adv_est_err_cm"][0],
                        r["adv_est_err_cm"][1]))
                    if r["adv_est_err_cm"] else None),
                "close_disp_cm_fail": stats(
                    fail, lambda r: r["close_disp_cm"]),
                "pen_mm_fail": stats(fail, lambda r: r["pen_mm"]),
                "hand_contact_rate": float(np.mean(
                    [r["hand_contact"] for r in rows])),
                "retries_mean": float(np.mean(
                    [r["retries"] or 0 for r in rows])),
            }
            print(variant, mode, "held", d["held_rate"], cats)
    json.dump(out, open(os.path.join(
        HERE, "eval_parts", "v079_fail_analysis.json"), "w"),
        ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
