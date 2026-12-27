"""笨笨 v0.7.2 hold 薄板夹持评估：夹厚度面/板边完整流程。

流程：grasp_board_air 接递来的 PCB（夹两面、板边插入 15mm）
-> hold 柔顺示教掰到随机角度 -> 锁定 300 步（15s）+ 焊接
扰动力（作用于板身焊点，法向 2-4N + 面内 1N + 力矩）
-> 测滑脱量/姿态漂移/恢复。
多尺寸：100x70x1.6 / 80x60x1.6 / 50x50x1.6（标准 PCB）
+ 100x70 的 0.8 / 2.4 / 3.2mm 厚度变体。
递板位姿随机（半径/高度/俯仰）+ 手晃抖动（位置 3mm、
法向 1.5mm、角度 2.5°、摆动 3mm）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v072.xml")
import json
import numpy as np
import mujoco

import expert_grasp as E
import skills_v07 as SK
import skills_v072 as S2

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [(100, 70, 1.6), (80, 60, 1.6), (50, 50, 1.6),
         (100, 70, 0.8), (100, 70, 2.4), (100, 70, 3.2)]


def jaw_geometry():
    """颚口间隙标定表（垫面间隙 vs q5）。"""
    return {f"q5={q}": round(S2.pad_gap_mm(q), 2)
            for q in (-0.175, -0.133, -0.12, -0.093, 0.0, 0.24, 0.45)}


def sample_drag(cb, spec, rng):
    """随机掰动目标：FK 检查板最低点不撞桌、关节不贴限位。"""
    q0 = E.DATA.qpos[:6].copy()
    local = cb.board_expected_local(spec)
    fk = mujoco.MjData(E.MODEL)
    fk.qpos[:] = E.DATA.qpos[:]
    long_mm, short_mm, _ = spec["size_mm"]
    for _ in range(30):
        drag = q0 + np.array([
            rng.uniform(-0.45, 0.45), rng.uniform(-0.25, 0.15),
            rng.uniform(-0.10, 0.35), rng.uniform(-0.35, 0.15),
            rng.uniform(-0.55, 0.55), 0.0])
        if np.any(drag[:5] < E.Q_MIN[:5] + 0.08) or \
                np.any(drag[:5] > E.Q_MAX[:5] - 0.08):
            continue
        fk.qpos[:5] = drag[:5]
        mujoco.mj_forward(E.MODEL, fk)
        tip = fk.site("gripperframe").xpos
        R = fk.site("gripperframe").xmat.reshape(3, 3)
        center = tip + R @ local
        corners = [center + R @ np.array([sx * short_mm / 2000,
                                           sy * long_mm / 2000, 0])
                   for sx in (-1, 1) for sy in (-1, 1)]
        if min(c[2] for c in corners) > 0.035 and \
                np.linalg.norm(center[:2]) < 0.40:
            return drag
    return q0.copy()


def board_rot_gf():
    R_gf = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    R_b = E.DATA.xmat[E.MODEL.body("cube").id].reshape(3, 3)
    return R_gf.T @ R_b


def run_size(models, size, n=12, seed=12000):
    rng = np.random.default_rng(seed)
    out = []
    for ep in range(n):
        spec = S2.sample_board_spec(rng, size)
        cb = S2.CerebellumV072(
            models, np.array([0.30, 0.10]), [],
            rng=np.random.default_rng(seed + ep))
        try:
            cb.reset(spec["center"][:2],
                     rng=np.random.default_rng(seed + ep))
            pres = S2.BoardPresenter(
                spec, rng=np.random.default_rng(seed + 1000 + ep))
            g = cb.grasp_board_air(spec, presenter=pres)
            grasp_ok = g["status"] == "success" \
                and g["board_slip_m"] < 0.02 \
                and E.cube_pos()[2] > 0.08
            rec = {"grasp_ok": bool(grasp_ok),
                   "grasp_slip_mm": g["board_slip_m"] * 1000,
                   "pitch_deg": spec["pitch_deg"]}
            if grasp_ok:
                drag = sample_drag(cb, spec, rng)
                R_gf = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                long_mm, short_mm, _ = size
                f_local = np.array([rng.uniform(-1, 1),
                                    rng.uniform(-1, 1),
                                    rng.choice([-1, 1])
                                    * rng.uniform(2, 4)])
                force = R_gf @ f_local
                solder_local = np.array(
                    [short_mm / 2000 - 0.012, long_mm / 4000, 0.0])
                r_vec = R_gf @ (solder_local
                                - cb.board_expected_local(spec))
                torque = np.cross(r_vec, force)
                rot0 = board_rot_gf()
                h = cb.hold(drag_to_q=drag, stiffness=0.7,
                            hold_steps=300, disturb_force=force,
                            disturb_torque=torque, disturb_steps=40)
                rot1 = board_rot_gf()
                dR = rot0.T @ rot1
                ang = float(np.degrees(np.arccos(np.clip(
                    (np.trace(dR) - 1) / 2, -1, 1))))
                local_err = float(np.linalg.norm(
                    cb.board_local() - cb.board_expected_local(spec)))
                hold_ok = h["status"] == "success" \
                    and h["board_slip_m"] < 0.01 and local_err < 0.025
                rec.update({
                    "hold_ok": bool(hold_ok),
                    "hold_slip_mm": h["board_slip_m"] * 1000,
                    "hold_max_slip_mm": h["board_max_slip_m"] * 1000,
                    "rot_slip_deg": ang,
                    "max_deviation_rad": h["max_deviation_rad"],
                    "recovery_err_rad": h["recovery_err_rad"],
                    "disturb_force_n": float(np.linalg.norm(force))})
            else:
                rec.update({"hold_ok": False})
            rec["full_ok"] = bool(rec["grasp_ok"] and rec["hold_ok"])
            out.append(rec)
            print(size, ep, "grasp", rec["grasp_ok"],
                  "slip", round(rec["grasp_slip_mm"], 1),
                  "hold", rec.get("hold_ok"),
                  "hslip", round(rec.get("hold_slip_mm", -1), 2),
                  flush=True)
        finally:
            cb.close()
            S2.set_cube_mode()
    held = [o for o in out if o["grasp_ok"]]
    return {"size_mm": list(size), "n": n,
            "grasp_rate": float(np.mean([o["grasp_ok"] for o in out])),
            "hold_rate_given_grasp": float(np.mean(
                [o["hold_ok"] for o in held])) if held else 0.0,
            "full_rate": float(np.mean([o["full_ok"] for o in out])),
            "mean_grasp_slip_mm": float(np.mean(
                [o["grasp_slip_mm"] for o in out])),
            "mean_hold_slip_mm": float(np.mean(
                [o["hold_slip_mm"] for o in held])) if held else None,
            "mean_rot_slip_deg": float(np.mean(
                [o["rot_slip_deg"] for o in held])) if held else None,
            "mean_max_deviation_rad": float(np.mean(
                [o["max_deviation_rad"] for o in held])) if held else None,
            "mean_recovery_err_rad": float(np.mean(
                [o["recovery_err_rad"] for o in held])) if held else None,
            "episodes": out}


def main(n=12):
    models = SK.load_skill_models(
        os.path.join(HERE, "skill_models_v0.7.1.pkl"))
    res = {"scenario": "third_hand_pcb_thickness_clamp",
           "jaw_pad_gap_mm": jaw_geometry(),
           "clampable_thickness_mm": [0.8, 3.2],
           "insertion_mm": 15.0, "pad_mm": [18, 22, 2.2],
           "sizes": []}
    for i, size in enumerate(SIZES):
        res["sizes"].append(run_size(models, size, n=n,
                                     seed=12000 + i * 100))
    res["overall_full_rate"] = float(np.mean(
        [s["full_rate"] for s in res["sizes"]]))
    res["overall_grasp_rate"] = float(np.mean(
        [s["grasp_rate"] for s in res["sizes"]]))
    with open(os.path.join(HERE, "metrics_v0.7.2.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "sizes"},
                     ensure_ascii=False, indent=2))
    for s in res["sizes"]:
        print(s["size_mm"], "grasp", s["grasp_rate"],
              "hold|grasp", s["hold_rate_given_grasp"],
              "full", s["full_rate"],
              "hold_slip_mm", s["mean_hold_slip_mm"])


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
