"""笨笨 v0.5 环境：障碍物场景 + 避障专家 + 碰撞统计。

相对 v0.3 的升级（用户要求全面重训：到位/抓取/避障）：
- 桌面随机障碍物 0-4 个（盒体/圆柱，高 6-17cm），避开方块与目标区。
- 专家分阶段：search（v0.1 式到位到观测位，腕部相机搜索）-> hover
  -> descend -> close -> lift -> carry -> place -> open -> retreat。
- 避障：安全高度路点（抬升/搬运高度 = 最高障碍 + 13cm）+ 水平斥力
  修正（末端低空接近障碍时把目标点推开）；下降/放置只在方块/目标区
  正上方竖直进行（布局保证障碍远离这两处）。
- avoid=False 即无避障基线（v0.3 高度），用于碰撞率对比。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import numpy as np
import mujoco
import expert_grasp as E

MODEL, DATA = E.MODEL, E.DATA
OBS_NAMES = [f"obstacle_{i}" for i in range(4)]
OBS_IDS = [MODEL.geom(n).id for n in OBS_NAMES]
OBS_TYPES = ["box", "box", "cylinder", "cylinder"]
SEARCH_GOAL = np.array([0.26, 0.0, 0.32])  # 腕部相机观测位（末端点）


def random_layout_v05(rng, n_obstacles=None):
    cube_xy, target = E.random_layout(rng)
    if n_obstacles is None:
        n_obstacles = int(rng.integers(2, 5))
    obstacles = []
    tries = 0
    while len(obstacles) < n_obstacles and tries < 300:
        tries += 1
        # 一半概率放在方块->目标区路径附近，制造真实避障需求
        if rng.random() < 0.55:
            u = rng.uniform(0.15, 0.85)
            c = (1 - u) * cube_xy + u * target + rng.normal(0, 0.035, 2)
        else:
            c = np.array([rng.uniform(0.16, 0.38), rng.uniform(-0.20, 0.20)])
        if np.linalg.norm(c) < 0.15 or np.linalg.norm(c) > 0.42:
            continue
        if np.linalg.norm(c - cube_xy) < 0.125:
            continue
        if np.linalg.norm(c - target) < 0.125:
            continue
        if any(np.linalg.norm(c - o["xy"]) < 0.09 for o in obstacles):
            continue
        h = float(rng.uniform(0.06, 0.17))
        r = float(rng.uniform(0.020, 0.035))
        obstacles.append({"xy": c, "h": h, "r": r,
                          "type": OBS_TYPES[len(obstacles)]})
    return cube_xy, target, obstacles


def set_obstacles(obstacles):
    for i, gid in enumerate(OBS_IDS):
        if i < len(obstacles):
            o = obstacles[i]
            MODEL.geom_pos[gid] = [o["xy"][0], o["xy"][1], o["h"] / 2]
            if o["type"] == "box":
                MODEL.geom_size[gid] = [o["r"], o["r"] * 0.85, o["h"] / 2]
            else:
                MODEL.geom_size[gid] = [o["r"], o["h"] / 2, 0]
        else:
            MODEL.geom_pos[gid] = [0, 0, -0.5]  # 隐藏到桌面下方


def reset_v05(cube_xy, target, obstacles, rng=None, q_noise=0.05):
    set_obstacles(obstacles)
    gid = MODEL.geom("target_zone").id
    MODEL.geom_pos[gid] = [target[0], target[1], 0.002]
    return E.reset_episode(cube_xy, rng=rng, q_noise=q_noise)


def count_collisions():
    """当前步机械臂/方块与障碍物的接触数。"""
    n = 0
    for i in range(DATA.ncon):
        c = DATA.contact[i]
        if c.geom1 in OBS_IDS or c.geom2 in OBS_IDS:
            n += 1
    return n


class ExpertV05:
    STAGES = ["search", "hover", "descend", "close", "lift", "carry",
              "place", "open", "retreat", "done"]
    PARAMS = dict(carry_T=125, carry_max_dq=0.055, carry_gain=0.6,
                  lift_max_dq=0.03, squeeze=-0.025,
                  close_rate=0.02, close_steps=60,
                  carry_pitch_deg=68, max_attempts=3, safe_cap=0.30, repel=True)

    def __init__(self, target_zone, obstacles, avoid=True, params=None):
        self.p = dict(self.PARAMS, **(params or {}))
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.obstacles = obstacles
        self.avoid = avoid
        self.stage = 0
        self.t_stage = 0
        self.grasp_point = None
        self.attempts = 1
        self.low_steps = 0
        self.carry_from = None
        self.search_err = None
        max_h = max([o["h"] for o in obstacles], default=0.0)
        self.safe_z = float(np.clip(max_h + 0.07, 0.21, self.p["safe_cap"])) if avoid else 0.19

    def _advance(self):
        self.stage += 1
        self.t_stage = 0
        self.low_steps = 0

    def _retry(self):
        self.attempts += 1
        self.stage = 1  # 回 hover 重新抓取（已搜索过）
        self.t_stage = 0
        self.low_steps = 0

    def _repel(self, goal):
        """低空接近障碍时把水平目标推开（势场式避障）。"""
        if not self.avoid or not self.p.get("repel", True):
            return goal
        goal = goal.copy()
        tip = E.tip_pos()
        for o in self.obstacles:
            if goal[2] > o["h"] + 0.07:
                continue
            d = tip[:2] - o["xy"]
            dist = np.linalg.norm(d)
            margin = o["r"] + 0.055
            if dist < margin and dist > 1e-6:
                goal[:2] += (d / dist) * (margin - dist) * 1.2
                goal[2] = max(goal[2], o["h"] + 0.08)
        return goal

    def step(self):
        p = self.p
        name = self.STAGES[self.stage]
        self.t_stage += 1
        cube, tip = E.cube_pos(), E.tip_pos()
        dq = np.zeros(6)
        grip_q = DATA.qpos[5]
        pitch = E.GRASP_PITCH

        if name == "search":
            # v0.1 式到位：到观测位让腕部相机看到工作区
            goal = SEARCH_GOAL.copy()
            dq = E.ik_dq(self._repel(goal), pitch)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if (np.linalg.norm(goal - tip) < 0.025 and self.t_stage > 12) \
                    or self.t_stage > 90:
                self.search_err = float(np.linalg.norm(goal - tip))
                self._advance()
        elif name == "hover":
            goal = E.grasp_tip(cube)
            # 先在安全高度横移到方块上方，再降到预抓取高度（+11cm）
            if np.linalg.norm(tip[:2] - cube[:2]) > 0.045:
                goal[2] = self.safe_z
            else:
                goal[2] = goal[2] + 0.11
            dq = E.ik_dq(self._repel(goal), pitch)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if (np.linalg.norm(goal - tip) < 0.022 and self.t_stage > 10
                    and goal[2] < self.safe_z - 0.01) \
                    or self.t_stage > 130:
                self.grasp_point = cube.copy()
                self._advance()
        elif name == "descend":
            goal = E.grasp_tip(self.grasp_point)
            dq = E.ik_dq(goal, pitch, gain_p=0.5, max_dq=0.04)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.010 or self.t_stage > 150:
                self._advance()
        elif name == "close":
            goal = E.grasp_tip(self.grasp_point)
            dq = E.ik_dq(goal, pitch, gain_p=0.3, max_dq=0.02)
            dq[5] = -p["close_rate"] if grip_q > E.GRIP_CLOSE else 0.0
            if self.t_stage > p["close_steps"]:
                self._advance()
        elif name == "lift":
            goal = E.grasp_tip(self.grasp_point) + np.array([0, 0, 0.15])
            dq = E.ik_dq(goal, pitch, gain_p=0.35, max_dq=p["lift_max_dq"])
            dq[5] = p["squeeze"] if grip_q > E.GRIP_CLOSE else 0.0
            if cube[2] > 0.12:
                self.carry_from = tip.copy()
                self._advance()
            elif self.t_stage > 130:
                if cube[2] > 0.055:
                    self.carry_from = tip.copy()
                    self._advance()
                elif self.attempts < p["max_attempts"]:
                    self._retry()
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
            # 绕障路点：路径附近有高障碍时，经侧向偏移点搬运
            via = None
            if self.avoid:
                ab = b[:2] - a[:2]
                L2 = max(np.dot(ab, ab), 1e-9)
                worst = None
                for o in self.obstacles:
                    tt = np.clip(np.dot(o["xy"] - a[:2], ab) / L2, 0, 1)
                    d = np.linalg.norm(a[:2] + tt * ab - o["xy"])
                    if d < 0.10 and o["h"] > 0.09 and (worst is None or d < worst[0]):
                        worst = (d, o, tt)
                if worst is not None:
                    _, o, tt = worst
                    perp = np.array([-ab[1], ab[0]]) / np.sqrt(L2)
                    side = 1.0 if np.dot(perp, (a[:2] + tt * ab) - o["xy"]) >= 0 else -1.0
                    via_xy = a[:2] + tt * ab + side * perp * 0.12
                    rn = np.linalg.norm(via_xy)
                    if rn > 0.40:
                        via_xy = via_xy / rn * 0.40
                    via = np.array([via_xy[0], via_xy[1],
                                    max(a[2], b[2], min(o["h"] + 0.09, 0.26))])
            def arc(p0, p1, uu):
                ra, rb = np.linalg.norm(p0[:2]), np.linalg.norm(p1[:2])
                tha, thb = np.arctan2(p0[1], p0[0]), np.arctan2(p1[1], p1[0])
                r = (1 - uu) * ra + uu * rb
                th = (1 - uu) * tha + uu * thb
                return np.array([r * np.cos(th), r * np.sin(th),
                                 (1 - uu) * p0[2] + uu * p1[2]])
            if via is None:
                goal = arc(a, b, u)
                goal[2] += 0.015 * np.sin(np.pi * u)
            elif u < 0.5:
                goal = arc(a, via, u * 2)
            else:
                goal = arc(via, b, (u - 0.5) * 2)
            dq = E.ik_dq(self._repel(goal), pitch, gain_p=p["carry_gain"],
                         max_dq=p["carry_max_dq"])
            dq[5] = p["squeeze"] if grip_q > E.GRIP_CLOSE else 0.0
            if cube[2] < 0.04 and np.linalg.norm(cube[:2] - self.target_zone) > 0.09:
                self.low_steps += 1
            else:
                self.low_steps = 0
            if self.low_steps > 12 and self.attempts < p["max_attempts"] \
                    and self.t_stage > 30:
                self._retry()
            elif self.t_stage > T + 35:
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
                    and self.t_stage > 25) or self.t_stage > 120:
                self._advance()
        elif name == "open":
            dq[5] = 0.07 if grip_q < E.GRIP_OPEN else 0.0
            if self.t_stage > 25:
                self._advance()
        elif name == "retreat":
            goal = E.grasp_tip(np.array([self.target_zone[0],
                                         self.target_zone[1], 0.018]))
            goal[2] = self.safe_z
            if tip[2] < self.safe_z - 0.03:  # 先竖直抬升再横移
                goal = np.array([tip[0], tip[1], self.safe_z])
            dq = E.ik_dq(self._repel(goal), pitch)
            dq[5] = np.clip(E.GRIP_OPEN - grip_q, -0.08, 0.08)
            if np.linalg.norm(goal - tip) < 0.03 or self.t_stage > 70:
                self._advance()
        return dq, self.stage, name == "done"


def run_expert_v05(cube_xy, target, obstacles, rng=None, record=None,
                   avoid=True, max_steps=2000, params=None):
    q_des = reset_v05(cube_xy, target, obstacles, rng=rng)
    expert = ExpertV05(target, obstacles, avoid=avoid, params=params)
    max_cube_z, lifted = 0.0, False
    collision_steps, collision_contacts = 0, 0
    for step in range(max_steps):
        dq, stage, done = expert.step()
        if record is not None:
            record(step, stage, dq, expert)
        q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
        q_des = np.clip(q_des, DATA.qpos[:6] - 0.18, DATA.qpos[:6] + 0.18)
        DATA.ctrl[:6] = q_des
        for _ in range(E.STEPS_PER_CTRL):
            mujoco.mj_step(MODEL, DATA)
        nc = count_collisions()
        if nc > 0:
            collision_steps += 1
            collision_contacts += nc
        max_cube_z = max(max_cube_z, float(E.cube_pos()[2]))
        lifted = lifted or E.cube_pos()[2] > 0.018 + 0.05
        if done:
            break
    final = E.cube_pos()
    place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
    return {"lifted": bool(lifted), "max_cube_z": max_cube_z,
            "place_err": place_err,
            "placed": bool(place_err < 0.06 and final[2] < 0.05),
            "final_cube": final, "steps": step + 1,
            "attempts": expert.attempts,
            "search_err": expert.search_err,
            "collision_steps": collision_steps,
            "collision_contacts": collision_contacts,
            "collided": collision_steps > 0}


if __name__ == "__main__":
    import time
    for avoid in (False, True):
        rng = np.random.default_rng(999)
        layouts = [random_layout_v05(rng) for _ in range(50)]
        t0 = time.time()
        res = [run_expert_v05(c, t, o, rng=np.random.default_rng(5000 + i),
                              avoid=avoid)
               for i, (c, t, o) in enumerate(layouts)]
        print(f"专家 avoid={avoid}: 抓取 {np.mean([r['lifted'] for r in res]):.0%} "
              f"搬运 {np.mean([r['placed'] for r in res]):.0%} "
              f"碰撞率 {np.mean([r['collided'] for r in res]):.0%} "
              f"平均碰撞步 {np.mean([r['collision_steps'] for r in res]):.1f} "
              f"到位误差 {np.nanmean([r['search_err'] for r in res])*100:.1f}cm "
              f"({time.time()-t0:.0f}s)", flush=True)
