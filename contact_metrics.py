"""笨笨障碍接触量化（v0.5 统计口径升级）。

旧口径：env_v05.count_collisions() 在每个 20Hz 控制步末采样，
collision_steps = 存在障碍接触的控制步数（持续时间近似），
collision_rate = 出现过接触的集数占比。

新口径（本模块）：每个物理步（1kHz）记录涉及障碍物的接触，
分解接触部位（连杆/夹爪/方块）、阶段、穿透深度（contact.dist<0
的绝对值）、法向冲量（mj_contactForce 的法向力 × dt），并合并
连续接触为事件。旧口径数值同时保留，便于与 38% 对照。
"""
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V

MODEL, DATA = E.MODEL, E.DATA
OBS_IDS = set(V.OBS_IDS)

# 连杆归类：body 名 -> 部位标签
PART_LABEL = {
    "base": "底座", "shoulder": "肩部", "upper_arm": "大臂",
    "lower_arm": "前臂", "wrist": "腕部", "gripper": "夹爪(固定颚/舵机)",
    "moving_jaw_so101_v1": "活动颚", "cube": "方块", "world": "世界",
}


def _part_of_geom(gid):
    body = MODEL.body(MODEL.geom_bodyid[gid]).name
    return PART_LABEL.get(body, body)


class ContactRecorder:
    """逐物理步记录障碍接触。每个控制步内调用 record_physics_step()。"""

    def __init__(self):
        self.dt = MODEL.opt.timestep
        self.t = 0.0
        self.stage = "?"
        # 旧口径
        self.legacy_steps = 0
        # 新口径聚合
        self.phys_steps_with_contact = 0
        self.contact_samples = 0          # 接触点采样总数
        self.by_part_steps = {}           # 部位 -> 存在接触的物理步数
        self.by_stage_steps = {}          # 阶段 -> 存在接触的物理步数
        self.by_part_stage_steps = {}
        self.max_penetration = 0.0        # m
        self.penetration_samples = []     # 每个接触采样的穿透深度
        self.normal_impulse = 0.0         # N·s（法向力积分）
        self.max_normal_force = 0.0       # N
        self.events = []                  # 合并后的接触事件
        self._open = {}                   # (part, obstacle) -> event dict
        self._force = np.zeros(6)

    def set_stage(self, stage):
        self.stage = stage

    def record_physics_step(self):
        """在每次 mj_step 之后调用。"""
        self.t += self.dt
        seen = {}
        for i in range(DATA.ncon):
            c = DATA.contact[i]
            if c.geom1 in OBS_IDS:
                obs_gid, other_gid = c.geom1, c.geom2
            elif c.geom2 in OBS_IDS:
                obs_gid, other_gid = c.geom2, c.geom1
            else:
                continue
            part = _part_of_geom(other_gid)
            pen = max(0.0, -float(c.dist))
            mujoco.mj_contactForce(MODEL, DATA, i, self._force)
            f_n = abs(float(self._force[0]))
            self.contact_samples += 1
            self.penetration_samples.append(pen)
            self.max_penetration = max(self.max_penetration, pen)
            self.normal_impulse += f_n * self.dt
            self.max_normal_force = max(self.max_normal_force, f_n)
            key = (part, int(obs_gid))
            if key not in seen or pen > seen[key][0]:
                seen[key] = (pen, f_n)
        if seen:
            self.phys_steps_with_contact += 1
            self.by_stage_steps[self.stage] = \
                self.by_stage_steps.get(self.stage, 0) + 1
            parts_this_step = set()
            for (part, obs_gid), (pen, f_n) in seen.items():
                parts_this_step.add(part)
                ps = (part, self.stage)
                self.by_part_stage_steps[ps] = \
                    self.by_part_stage_steps.get(ps, 0) + 1
                ev = self._open.get((part, obs_gid))
                if ev is None:
                    ev = {"part": part, "obstacle_geom": obs_gid,
                          "stage_start": self.stage, "t_start": self.t,
                          "t_end": self.t, "max_penetration_m": pen,
                          "max_normal_force_n": f_n, "stages": {self.stage}}
                    self._open[(part, obs_gid)] = ev
                else:
                    ev["t_end"] = self.t
                    ev["max_penetration_m"] = max(ev["max_penetration_m"], pen)
                    ev["max_normal_force_n"] = max(ev["max_normal_force_n"], f_n)
                    ev["stages"].add(self.stage)
            for part in parts_this_step:
                self.by_part_steps[part] = self.by_part_steps.get(part, 0) + 1
        # 关闭本步未出现的事件（允许 1 个物理步间隙不合并，口径从严）
        for key in list(self._open):
            if key not in seen:
                ev = self._open.pop(key)
                ev["duration_s"] = ev["t_end"] - ev["t_start"] + self.dt
                ev["stages"] = sorted(ev["stages"])
                self.events.append(ev)

    def record_control_step_end(self):
        """旧口径采样：控制步末是否存在障碍接触。"""
        if V.count_collisions() > 0:
            self.legacy_steps += 1

    def finish(self):
        for ev in self._open.values():
            ev["duration_s"] = ev["t_end"] - ev["t_start"] + self.dt
            ev["stages"] = sorted(ev["stages"])
            self.events.append(ev)
        self._open.clear()
        pen = np.array(self.penetration_samples) if self.penetration_samples \
            else np.zeros(1)
        return {
            # 旧口径（与 metrics_v0.5.json 对照）
            "legacy_collision_steps_20hz": int(self.legacy_steps),
            "legacy_collided": bool(self.legacy_steps > 0),
            # 新口径：障碍接触
            "obstacle_contact": bool(self.phys_steps_with_contact > 0),
            "contact_duration_s": self.phys_steps_with_contact * self.dt,
            "contact_physics_steps": int(self.phys_steps_with_contact),
            "contact_samples": int(self.contact_samples),
            "n_events": len(self.events),
            "max_event_duration_s": max(
                [e["duration_s"] for e in self.events], default=0.0),
            "max_penetration_mm": self.max_penetration * 1000,
            "mean_penetration_mm": float(pen.mean() * 1000),
            "p95_penetration_mm": float(np.percentile(pen, 95) * 1000),
            "normal_impulse_ns": self.normal_impulse,
            "max_normal_force_n": self.max_normal_force,
            "duration_by_part_s": {k: v * self.dt
                                   for k, v in self.by_part_steps.items()},
            "duration_by_stage_s": {k: v * self.dt
                                    for k, v in self.by_stage_steps.items()},
            "duration_by_part_stage_s": {
                f"{p}|{s}": v * self.dt
                for (p, s), v in self.by_part_stage_steps.items()},
            "events": self.events,
        }
