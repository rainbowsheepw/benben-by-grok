"""笨笨 v0.7.1：组合链执行层修复（诊断见 diag_chain_v071.json /
diag_trace_v071.json）。

诊断根因（20 集标准链 + 12 集逐歩轨迹）：
- carry_avoid 0/15 成功，但 near 判据 15/15 满足（末端距
  target_est 中位 3.8cm、最小中位 2.6cm），target_est 误差中位
  仅 1.6cm——不是判据/视觉问题，是真滑脱：方块在 carry 第
  16-119 步（中位约 76 步）从夹爪脱落，落点距目标中位约
  2.7cm（多已进目标区，所以 place 靠兜底 70%）。
- 夹爪 q5 在 carry 起点约 0.24（持物），随后被执行层
  dq[5]=-0.025/步 持续压紧蠕变下降，脱落瞬间 snap 到
  -0.175（全闭合）。v0.3 已知结论：强压紧会把方块挤出、
  搬运越慢滑得越多。v0.7 组合链比 v0.6.1 单模型多了
  move_end 段 + carry 固定跑满 165 步（观测无时间特征，
  模型到点后只能徘徊），持物压紧时长远超蠕变极限。
- place_ground 因此几乎不被调用；grasp_ground end_miss
  12/20 时调度层盲目 retry（hover 张开夹爪把已抓起的方块
  扔掉重抓），3/20 集 attempts 耗尽从未进入 carry。

修复（执行层/调度层，成功判据不变）：
1. 持物夹爪位置伺服保持（试过、已否决）：close 结束记录
   持物 q5、目标 q5-0.05 预紧伺服。消融 20 集 place 仅
   10%（both 配置 5%），远差于斜坡压紧——预紧力不足，
   放置下降中滑脱更远。故默认保留 v0.7 斜坡压紧
   （grip_mode="ramp"），靠缩短持物时长（修复 2/5）治蠕变；
   servo 保留为消融选项。
2. carry_avoid 到达即结束：tip 距 target_est <5.5cm 且
   持物（q5 判据不变）且 t>=20 即成功返回（SKILL_SPECS
   定义本就是「到达放置区上方且未滑脱」），不再固定
   跑满 165 步徘徊等滑脱；超时/最终判据不变（near<10cm）。
3. slip 检测加本体信号：q5 snap 到 <-0.10（颚口全闭合=
   空夹）持续 5 步即判滑脱；视觉低位判据只在 cube_est
   非 None 时启用（原代码 cube_est=None 时用默认值
   [0.28,0,0.02] 参与判据，会误报/漏报）。
4. 调度层：grasp 返回 end_miss 但本体判据确认持物
   （q5>-0.14 且 cube_est z>0.08）时直接 carry，不再
   扔掉重抓；carry/place 失败后「已落入目标区」兜底改用
   视觉估计判断（原 run_episode 用真值 cube_pos，特权信息）。
5. place_ground 阶段转移：方块估计已落桌（z<3cm）且末端
   低（<8cm）即松开。原条件要求估计距离 <2.5cm，
   target_est 误差中位 1.6cm 使其常不触发，夹爪在桌面
   推挤方块 60-121 步直至挤出（diag_place_v071.json）；
   空夹滑脱判据在估计方块已落入目标区/估计缺失且末端低
   时改走松开撤退。成功判据（估计误差 <6cm）不变。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import time

import numpy as np

import expert_grasp as E
import env_v05 as V
import train_v05 as T
import grasp_v07 as G
import skills_v07 as SK

STAGES = SK.STAGES


class CerebellumV071(SK.Cerebellum):
    def __init__(self, *a, grip_mode="ramp", carry_early_exit=True,
                 grip_preload=0.05, **kw):
        super().__init__(*a, **kw)
        self.grip_mode = grip_mode
        self.carry_early_exit = carry_early_exit
        self.grip_preload = grip_preload
        self.grip_hold_des = None

    # ------------------------------------------------------------ 执行
    def _act(self, stage_name, skill=None, end_pose=None):
        skill = skill or SK.STAGE_SKILL[stage_name]
        self.current_skill, self.current_stage = skill, stage_name
        if stage_name != getattr(self, "_last_stage", None):
            self._last_stage = stage_name
            self.t_stage = 0
        self.t_stage += 1
        if self.air_hold is not None:
            self.air_hold.apply()
        if self.step_count % 2 == 0:
            self._vision_update()
        if end_pose is not None:
            o = G.make_obs_grasp(stage_name, self.attempts, self.cube_est,
                                 self.target_est, self.obs_est,
                                 self.vision.cube_vel, end_pose)
        else:
            onehot_stage = G.ONEHOT_STAGE.get(stage_name, stage_name)
            o = T.make_obs(STAGES.index(onehot_stage), self.attempts,
                           self.cube_est, self.target_est, self.obs_est,
                           self.vision.cube_vel)
        dq = np.clip(SK.fast_predict(self.models[skill], o), -0.07, 0.07)
        if stage_name in ("lift", "move_end", "carry", "hold", "place"):
            if self.grip_mode == "servo":
                if self.grip_hold_des is None:
                    self.grip_hold_des = float(E.DATA.qpos[5]) \
                        - self.grip_preload
                dq[5] = float(np.clip(
                    self.grip_hold_des - self.q_des[5], -0.02, 0.02))
            else:  # ramp: v0.7 原行为（消融对照）
                dq[5] = -0.025 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
        elif stage_name == "close":
            dq[5] = -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
        elif stage_name in ("search", "hover", "approach", "advance",
                            "descend", "retreat"):
            self.grip_hold_des = None
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
        elif stage_name == "open":
            self.grip_hold_des = None
            dq[5] = 0.07 if E.DATA.qpos[5] < E.GRIP_OPEN else 0.0
        if self.use_safety:
            dq = T.safety_filter(dq, STAGES.index(
                G.ONEHOT_STAGE.get(stage_name, stage_name)), self.obs_est)
        self._execute(dq, stage_name, obs=o)

    def _holding(self):
        return bool(E.DATA.qpos[5] > E.GRIP_CLOSE + 0.03)

    # ------------------------------------------------------------ 抓取
    def grasp_ground(self, target=None, end_pose=None,
                     timeout_steps=620):
        r = super().grasp_ground(target=target, end_pose=end_pose,
                                 timeout_steps=timeout_steps)
        # 结构化补充：调度层据此决定 end_miss 时是否直接 carry
        r["holding"] = self._holding()
        r["cube_z_est"] = None if self.cube_est is None \
            else float(self.cube_est[2])
        self.skill_calls[-1] = r
        return r

    # ------------------------------------------------------------ 搬运
    def carry_avoid(self, dest=None, timeout_steps=175):
        t0, tw = self.step_count, time.time()
        total = T.EXPERT_PARAMS["carry_T"] + 35
        low_steps = 0
        empty_steps = 0
        for t in range(1, min(total, timeout_steps) + 1):
            self._act("carry")
            cube, tgt = self._cube(), self._target_est()
            dist = float(np.linalg.norm(E.tip_pos()[:2] - tgt))
            if self.carry_early_exit and t >= 20 and dist < 0.055 \
                    and self._holding():
                return self._result("carry_avoid", "success", t0, tw,
                                    reason=None,
                                    cube_z_est=float(cube[2]),
                                    tip_target_est_m=dist,
                                    early_exit=True)
            if E.DATA.qpos[5] < -0.10:  # 颚口全闭合 = 空夹（滑脱）
                empty_steps += 1
            else:
                empty_steps = 0
            if empty_steps > 5 and t > 15:
                return self._result("carry_avoid", "failed", t0, tw,
                                    reason="slip",
                                    tip_target_est_m=dist)
            if self.cube_est is not None and cube[2] < 0.04 \
                    and np.linalg.norm(cube[:2] - tgt) > 0.09:
                low_steps += 1
            else:
                low_steps = 0
            if low_steps > 12 and t > 30:
                return self._result("carry_avoid", "failed", t0, tw,
                                    reason="slip",
                                    tip_target_est_m=dist)
        cube = self._cube()
        near = np.linalg.norm(E.tip_pos()[:2]
                              - self._target_est()) < 0.10
        ok = self._holding() and near
        return self._result("carry_avoid",
                            "success" if ok else "failed", t0, tw,
                            reason=None if ok else "slip",
                            cube_z_est=float(cube[2]),
                            tip_target_est_m=float(np.linalg.norm(
                                E.tip_pos()[:2] - self._target_est())))

    # ------------------------------------------------------------ 放置
    def place_ground(self, zone=None, timeout_steps=225):
        t0, tw = self.step_count, time.time()
        budget = {"place": 120, "open": 26, "retreat": 70}
        stage, t_stage = "place", 0
        empty_steps = 0
        while self.step_count - t0 < timeout_steps:
            self._act(stage, skill="place_ground")
            t_stage += 1
            cube, tgt = self._cube(), self._target_est()
            if stage == "place":
                if E.DATA.qpos[5] < -0.10:
                    empty_steps += 1
                else:
                    empty_steps = 0
                # 方块已落桌（估计 z 低）或末端已降到桌面高度：
                # 立即松开。原转移条件要求估计距离 <2.5cm，
                # target_est 误差中位 1.6cm 使其常不触发，夹爪
                # 在桌面持续推挤方块直至挤出（diag_place_v071）。
                cube_down = self.cube_est is not None \
                    and cube[2] < 0.03
                if (cube_down and E.tip_pos()[2] < 0.08
                        and t_stage > 12) or t_stage > budget[stage]:
                    stage, t_stage = "open", 0
                elif empty_steps > 5 and t_stage > 15:
                    # 空夹：若估计方块已在目标区附近落桌，视为
                    # 已放置走松开撤退；估计缺失且末端低（遮挡）
                    # 同理；否则真滑脱
                    placed_est = self.cube_est is not None \
                        and cube[2] < 0.05 \
                        and np.linalg.norm(cube[:2] - tgt) < 0.09
                    if placed_est or (self.cube_est is None
                                      and E.tip_pos()[2] < 0.08):
                        stage, t_stage = "open", 0
                    else:
                        return self._result("place_ground", "failed",
                                            t0, tw, reason="slip")
                elif self.cube_est is not None and cube[2] < 0.035 \
                        and np.linalg.norm(cube[:2] - tgt) > 0.09 \
                        and t_stage > 40:
                    return self._result("place_ground", "failed", t0, tw,
                                        reason="slip")
            elif stage == "open":
                if t_stage > 25:
                    stage, t_stage = "retreat", 0
            elif stage == "retreat":
                if t_stage > budget[stage]:
                    break
        self._vision_update()
        cube, tgt = self._cube(), self._target_est()
        err = float(np.linalg.norm(cube[:2] - tgt))
        ok = err < 0.06 and cube[2] < 0.05
        return self._result("place_ground",
                            "success" if ok else "failed", t0, tw,
                            reason=None if ok else "miss",
                            place_err_est_m=err)


def run_episode_v071(models, cube_xy, target, obstacles, rng=None,
                     dr=None, record=None, use_safety=True,
                     max_attempts=3, finish_home=True,
                     grip_mode="ramp", carry_early_exit=True,
                     scheduler_holding_proceed=True):
    """大脑固定串联 v0.7.1：search -> grasp -> carry -> place -> home。
    与 v0.7 run_episode 差异：end_miss 但持物时直接 carry；
    落入目标区兜底用视觉估计而非真值。"""
    rng = rng or np.random.default_rng()
    cb = CerebellumV071(models, target, obstacles, dr=dr,
                        use_safety=use_safety, record=record, rng=rng,
                        grip_mode=grip_mode,
                        carry_early_exit=carry_early_exit)
    try:
        cb.reset(cube_xy, rng=rng)
        cb.search_observe()
        end_pose = G.carry_ready_end_pose(cb._cube()[:2])
        placed_ok = False
        first = True
        while True:
            if first:
                g = cb.grasp_ground(end_pose=end_pose)
                first = False
            else:
                g = cb.retry(reason="regrasp", mode="ground",
                             end_pose=end_pose)
            grasp_ok = g["status"] == "success" or (
                scheduler_holding_proceed
                and g.get("holding")
                and (g.get("cube_z_est") or 0) > 0.08)
            if not grasp_ok:
                if cb.attempts >= max_attempts:
                    break
                continue
            c = cb.carry_avoid()
            if c["status"] != "success":
                # 滑脱但视觉估计已落入目标区：视为放置完成
                cb._vision_update()
                cube_est, tgt_est = cb.cube_est, cb._target_est()
                if cube_est is not None \
                        and np.linalg.norm(cube_est[:2] - tgt_est) < 0.06 \
                        and cube_est[2] < 0.05:
                    placed_ok = True
                    break
                if cb.attempts >= max_attempts:
                    break
                continue
            p = cb.place_ground()
            if p["status"] == "success":
                placed_ok = True
                break
            cb._vision_update()
            if cb.cube_est is not None \
                    and np.linalg.norm(cb.cube_est[:2]
                                       - cb._target_est()) < 0.06 \
                    and cb.cube_est[2] < 0.05:
                placed_ok = True
                break
            if cb.attempts >= max_attempts or p.get("reason") != "slip":
                break
        if finish_home:
            cb.home()
        final = E.cube_pos()
        place_err = float(np.linalg.norm(final[:2] - np.asarray(target)))
        return {"lifted": bool(cb.lifted), "max_cube_z": cb.max_cube_z,
                "place_err": place_err,
                "placed": bool(place_err < 0.06 and final[2] < 0.05),
                "scheduler_placed_ok": placed_ok,
                "attempts": cb.attempts,
                "search_err": cb.search_err, "hover_err": cb.hover_err,
                "collision_steps": int(cb.collision_steps),
                "collided": bool(cb.collision_steps > 0),
                "skill_calls": cb.skill_calls,
                "steps": cb.step_count}
    finally:
        cb.close()
