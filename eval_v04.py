"""笨笨 v0.4 闭环评估：v0.3 策略 + 视觉估计替代真值坐标。

与 v0.3 完全相同的评估协议（seed=999，50 个随机布局，相同的
q_noise 随机序列），唯一变化：策略观测与 StageTracker 中的方块
位置/速度、目标区位置全部来自俯视相机视觉估计，不再用仿真真值。
成功判定仍用真值（评估者视角，与 v0.3 一致）。
"""
import json
import os
import pickle
import numpy as np
import mujoco

import expert_grasp as E
from train_bc_v03 import N_STAGES, CARRY_T
from vision_estimator import VisionEstimator

HERE = os.path.dirname(os.path.abspath(__file__))


class StageTrackerV04:
    """与 v0.3 StageTracker 相同的转移逻辑，但方块位置来自视觉估计。"""

    def __init__(self, target_zone):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.stage = 0
        self.t_stage = 0
        self.grasp_point = None
        self.attempts = 1
        self.low_steps = 0
        self.carry_from = None

    def _advance(self):
        self.stage += 1
        self.t_stage = 0
        self.low_steps = 0

    def _retry(self):
        self.attempts += 1
        self.stage = 0
        self.t_stage = 0
        self.low_steps = 0

    def update(self, cube):
        name = E.Expert.STAGES[self.stage]
        self.t_stage += 1
        tip = E.tip_pos()
        if name == "hover":
            goal = E.grasp_tip(cube) + np.array([0, 0, 0.11])
            if (np.linalg.norm(goal - tip) < 0.02 and self.t_stage > 10) \
                    or self.t_stage > 90:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            if np.linalg.norm(E.grasp_tip(self.grasp_point) - tip) < 0.010 \
                    or self.t_stage > 130:
                self._advance()
        elif name == "close":
            if self.t_stage > 60:
                self._advance()
        elif name == "lift":
            if cube[2] > 0.12:
                self.carry_from = tip.copy()
                self._advance()
            elif self.t_stage > 110:
                if cube[2] > 0.055 or self.attempts >= 3:
                    self.carry_from = tip.copy()
                    self._advance()
                else:
                    self._retry()
        elif name == "carry":
            if cube[2] < 0.04 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09:
                self.low_steps += 1
            else:
                self.low_steps = 0
            if self.low_steps > 12 and self.attempts < 3 and self.t_stage > 30:
                self._retry()
            elif self.t_stage > CARRY_T + 30:
                self._advance()
        elif name == "place":
            if cube[2] < 0.035 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09 \
                    and self.attempts < 3 and self.t_stage > 40:
                self._retry()
            elif (cube[2] < 0.03
                    and np.linalg.norm(self.target_zone - cube[:2]) < 0.02
                    and self.t_stage > 25) or self.t_stage > 110:
                self._advance()
        elif name == "open":
            if self.t_stage > 25:
                self._advance()
        elif name == "retreat":
            goal = E.grasp_tip(np.array([self.target_zone[0],
                                         self.target_zone[1], 0.018])) \
                + np.array([0, 0, 0.18])
            if np.linalg.norm(goal - tip) < 0.03 or self.t_stage > 60:
                self._advance()
        return self.stage, E.Expert.STAGES[self.stage] == "done"


def obs_v04(target_est, cube_est, cube_vel_est, stage, attempts):
    q = E.DATA.qpos[:6].copy()
    tip = E.tip_pos()
    onehot = np.zeros(N_STAGES)
    onehot[min(stage, N_STAGES - 1)] = 1.0
    return np.concatenate([q, tip, cube_est, target_est, cube_est - tip,
                           cube_vel_est, [attempts / 3.0], onehot])


def run_policy_v04(policy, sx, sy, cube_xy, target, rng=None, record=None,
                   vision_seed=777):
    q_des = E.reset_episode(cube_xy, rng=rng, q_noise=0.05)
    mujoco.mj_forward(E.MODEL, E.DATA)
    est = VisionEstimator(seed=vision_seed)
    target_est = est.init_target(target)
    target_err = float(np.linalg.norm(target_est - np.asarray(target)))
    tracker = StageTrackerV04(target_est)
    cube_est, cube_vel = est.update(target, "hover", E.DATA.qpos[5])
    max_cube_z, lifted = 0.0, False
    est_errs = []
    for step in range(1600):
        stage, done = tracker.update(cube_est)
        if done:
            break
        stage_name = E.Expert.STAGES[stage]
        cube_est, cube_vel = est.update(target, stage_name, E.DATA.qpos[5])
        est_errs.append(float(np.linalg.norm(cube_est[:2] - E.cube_pos()[:2])))
        o = sx.transform(obs_v04(target_est, cube_est, cube_vel,
                                 stage, tracker.attempts).reshape(1, -1))
        dq = np.clip(sy.inverse_transform(policy.predict(o))[0], -0.07, 0.07)
        if record is not None:
            record(step, stage, dq, est, cube_est)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, E.DATA.qpos[:6] - 0.18, E.DATA.qpos[:6] + 0.18)
        E.DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(E.MODEL, E.DATA)
        max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
        lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
    return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final, "attempts": tracker.attempts,
            "target_est_err": target_err,
            "cube_est_err_mean": float(np.mean(est_errs)) if est_errs else None,
            "vision_confident_frac": est.n_confident / max(est.n_updates, 1)}


def evaluate_v04(policy, sx, sy, n=50, seed=999):
    rng = np.random.default_rng(seed)
    res = []
    for ep in range(n):
        cube_xy, target = E.random_layout(rng)
        r = run_policy_v04(policy, sx, sy, cube_xy, target, rng=rng,
                           vision_seed=777 + ep)
        res.append(r)
        print(f"ep{ep:02d} lifted={r['lifted']} placed={r['placed']} "
              f"place_err={r['place_err']*100:.1f}cm "
              f"est_err={r['cube_est_err_mean']*100:.2f}cm "
              f"attempts={r['attempts']}", flush=True)
    return res


def main():
    with open(os.path.join(HERE, "bc_policy_v0.3.pkl"), "rb") as f:
        b = pickle.load(f)
    with open(os.path.join(HERE, "vision_metrics_v0.4.json")) as f:
        vision_metrics = json.load(f)
    res = evaluate_v04(b["policy"], b["scaler_x"], b["scaler_y"])
    lift = float(np.mean([r["lifted"] for r in res]))
    place = float(np.mean([r["placed"] for r in res]))
    err = float(np.mean([r["place_err"] for r in res]))
    print(f"v0.4 视觉闭环: 抓取 {lift:.0%}, 搬运 {place:.0%}, "
          f"平均放置误差 {err*100:.1f}cm (v0.3 真值: 90%/54%/9.7cm)")
    metrics = {
        "version": "v0.4",
        "task": "grasp_and_carry_with_vision",
        "method": "synthetic top-down camera + color segmentation + numpy CNN fusion; "
                  "v0.3 policy unchanged, cube/target obs from vision",
        "vision": vision_metrics,
        "eval_n": 50, "eval_seed": 999,
        "eval_lift_rate": lift,
        "eval_place_rate": place,
        "eval_mean_place_err_m": err,
        "v03_truth_baseline": {"lift_rate": 0.90, "place_rate": 0.54,
                               "mean_place_err_m": 0.0969},
        "closed_loop_cube_est_err_mean_cm":
            float(np.mean([r["cube_est_err_mean"] for r in res]) * 100),
        "target_est_err_mean_cm":
            float(np.mean([r["target_est_err"] for r in res]) * 100),
        "vision_confident_frac_mean":
            float(np.mean([r["vision_confident_frac"] for r in res])),
    }
    with open(os.path.join(HERE, "metrics_v0.4.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("已保存 metrics_v0.4.json")


if __name__ == "__main__":
    main()
