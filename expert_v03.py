"""笨笨 v0.3 专家：快速搬运 + 滑脱检测重新抓取。

v0.2 失败分析（failure_analysis_v03.json）：
- 抬起后失败 19/50，全部伴随 carry/place 阶段方块跌回桌面（滑脱），
  与搬运距离、方块半径无关 -> 握持/轨迹问题，不是布局问题。
- 未抬起 17/50 与 |cube_y| 大相关（0.107 vs 成功 0.056）。

改进：
1. carry 更快（T 170->110 步）：滑脱是握持蠕变，慢速搬运专家仅 10%，
   快速搬运 47%（30 布局无重试）。强压紧会把方块挤出，保持 -0.025。
3. 滑脱/抓取失败反馈重试：lift 后方块没起来、或 carry 中方块跌回
   桌面且不在目标区附近 -> 回到 hover 重新抓取（最多 3 次尝试）。
   这是真实机器人也会做的闭环恢复，策略侧 StageTracker 同步实现。
4. 橡胶垫建模（scene_grasp_v03.xml）试过，垫片干涉使抓取降至 43%，放弃。
"""
import os
import numpy as np
import mujoco
import expert_grasp as E

MODEL, DATA = E.MODEL, E.DATA

PARAMS = dict(
    carry_T=110, carry_max_dq=0.055, carry_gain=0.6,
    lift_max_dq=0.025, squeeze=-0.025,
    close_rate=0.02, close_steps=60,
    carry_pitch_deg=68, max_attempts=3,
    jaw_friction=4.0, condim=4,
)


def apply_contact_params(p):
    for i in range(MODEL.ngeom):
        if MODEL.geom_contype[i] != 0 and MODEL.body(MODEL.geom_bodyid[i]).name in (
                "gripper", "moving_jaw_so101_v1"):
            if (MODEL.geom(i).name or "").startswith("pad_"):
                MODEL.geom_friction[i] = [2.0, 0.08, 0.002]  # 橡胶垫
            else:
                MODEL.geom_friction[i] = [p["jaw_friction"], 0.08, 0.002]
            MODEL.geom_condim[i] = p["condim"]


class ExpertV03:
    STAGES = E.Expert.STAGES

    def __init__(self, target_zone, params=None):
        self.p = dict(PARAMS, **(params or {}))
        apply_contact_params(self.p)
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

    def step(self):
        p = self.p
        name = self.STAGES[self.stage]
        self.t_stage += 1
        cube, tip = E.cube_pos(), E.tip_pos()
        dq = np.zeros(6)
        grip_q = DATA.qpos[5]
        pitch = np.radians(p["carry_pitch_deg"]) if name in ("carry", "place") \
            else E.GRASP_PITCH

        if name == "hover":
            goal = E.grasp_tip(cube) + np.array([0, 0, 0.11])
            dq = E.ik_dq(goal, E.GRASP_PITCH)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if (np.linalg.norm(goal - tip) < 0.02 and self.t_stage > 10) \
                    or self.t_stage > 90:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            goal = E.grasp_tip(self.grasp_point)
            dq = E.ik_dq(goal, E.GRASP_PITCH, gain_p=0.5, max_dq=0.04)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.010 or self.t_stage > 130:
                self._advance()
        elif name == "close":
            goal = E.grasp_tip(self.grasp_point)
            dq = E.ik_dq(goal, E.GRASP_PITCH, gain_p=0.3, max_dq=0.02)
            dq[5] = -p["close_rate"] if grip_q > E.GRIP_CLOSE else 0.0
            if self.t_stage > p["close_steps"]:
                self._advance()
        elif name == "lift":
            goal = E.grasp_tip(self.grasp_point) + np.array([0, 0, 0.15])
            dq = E.ik_dq(goal, E.GRASP_PITCH, gain_p=0.3, max_dq=p["lift_max_dq"])
            dq[5] = p["squeeze"] if grip_q > E.GRIP_CLOSE else 0.0
            if cube[2] > 0.12:
                self.carry_from = tip.copy()
                self._advance()
            elif self.t_stage > 110:
                if cube[2] > 0.055:  # 起来了但不高，继续搬运
                    self.carry_from = tip.copy()
                    self._advance()
                elif self.attempts < p["max_attempts"]:
                    self._retry()  # 没抓住，重抓
                else:
                    self.carry_from = tip.copy()
                    self._advance()
        elif name == "carry":
            dest = E.grasp_tip(np.array([self.target_zone[0],
                                         self.target_zone[1], 0.018])) \
                + np.array([0, 0, 0.15])
            T = p["carry_T"]
            u = min(self.t_stage / T, 1.0)
            u = u * u * (3 - 2 * u)
            a, b = self.carry_from, dest
            ra, rb = np.linalg.norm(a[:2]), np.linalg.norm(b[:2])
            tha, thb = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
            r = (1 - u) * ra + u * rb
            th = (1 - u) * tha + u * thb
            goal = np.array([r * np.cos(th), r * np.sin(th),
                             (1 - u) * a[2] + u * b[2] + 0.02 * np.sin(np.pi * u)])
            dq = E.ik_dq(goal, pitch, gain_p=p["carry_gain"],
                         max_dq=p["carry_max_dq"])
            dq[5] = p["squeeze"] if grip_q > E.GRIP_CLOSE else 0.0
            # 滑脱检测：方块跌回桌面且离目标区还远 -> 重新抓取
            if cube[2] < 0.04 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09:
                self.low_steps += 1
            else:
                self.low_steps = 0
            if self.low_steps > 12 and self.attempts < p["max_attempts"] \
                    and self.t_stage > 30:
                self._retry()
            elif self.t_stage > T + 30:
                self._advance()
        elif name == "place":
            base_goal = E.grasp_tip(np.array([self.target_zone[0],
                                              self.target_zone[1], 0.018]))
            corr = np.clip(self.target_zone - cube[:2], -0.05, 0.05)
            goal = np.array([tip[0] + 0.85 * corr[0],
                             tip[1] + 0.85 * corr[1], base_goal[2]])
            dq = E.ik_dq(goal, pitch, gain_p=0.4, max_dq=0.028)
            dq[5] = p["squeeze"] if grip_q > E.GRIP_CLOSE else 0.0
            if cube[2] < 0.035 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09 \
                    and self.attempts < p["max_attempts"] and self.t_stage > 40:
                self._retry()
            elif (cube[2] < 0.03 and np.linalg.norm(corr) < 0.02
                    and self.t_stage > 25) or self.t_stage > 110:
                self._advance()
        elif name == "open":
            dq[5] = 0.07 if grip_q < E.GRIP_OPEN else 0.0
            if self.t_stage > 25:
                self._advance()
        elif name == "retreat":
            goal = E.grasp_tip(np.array([self.target_zone[0],
                                         self.target_zone[1], 0.018])) \
                + np.array([0, 0, 0.18])
            dq = E.ik_dq(goal, E.GRASP_PITCH)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.03 or self.t_stage > 60:
                self._advance()
        return dq, self.stage, name == "done"


def run_expert_v03(cube_xy, target_zone, rng=None, record=None, params=None,
                   max_steps=1600):
    q_des = E.reset_episode(cube_xy, rng=rng, q_noise=0.05)
    expert = ExpertV03(target_zone, params=params)
    max_cube_z, lifted = 0.0, False
    for step in range(max_steps):
        dq, stage, done = expert.step()
        if record is not None:
            record(step, stage, dq)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, DATA.qpos[:6] - 0.18, DATA.qpos[:6] + 0.18)
        DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(MODEL, DATA)
        max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
        lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
        if done:
            break
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target_zone)))
    return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final, "steps": step + 1,
            "attempts": expert.attempts}


if __name__ == "__main__":
    import itertools, sys
    layouts_rng = np.random.default_rng(777)
    layouts = [E.random_layout(layouts_rng) for _ in range(30)]
    variants = {
        "v03_default(retry+fast)": {},
        "no_retry": {"max_attempts": 1},
        "carry_pitch50": {"carry_pitch_deg": 50},
        "carry_pitch85": {"carry_pitch_deg": 85},
        "friction8": {"jaw_friction": 8.0},
        "condim6": {"condim": 6},
        "very_slow": {"carry_T": 340, "carry_max_dq": 0.02},
        "fast": {"carry_T": 110, "carry_max_dq": 0.055, "carry_gain": 0.6},
        "fast_noretry": {"carry_T": 110, "carry_max_dq": 0.055, "carry_gain": 0.6, "max_attempts": 1},
        "v02speed": {"carry_T": 170, "carry_max_dq": 0.04, "carry_gain": 0.55, "max_attempts": 1},
    }
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for name, params in variants.items():
        if only and only not in name:
            continue
        res = []
        for i, (cube_xy, target) in enumerate(layouts):
            res.append(run_expert_v03(cube_xy, target,
                                      rng=np.random.default_rng(1000 + i),
                                      params=params))
        print(f"{name}: 抓取 {np.mean([r['lifted'] for r in res]):.0%} "
              f"搬运 {np.mean([r['placed'] for r in res]):.0%} "
              f"平均尝试 {np.mean([r['attempts'] for r in res]):.2f} "
              f"平均步数 {np.mean([r['steps'] for r in res]):.0f}", flush=True)
