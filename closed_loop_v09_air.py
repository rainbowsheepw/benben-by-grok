"""笨笨 v0.9 空中抓取（grasp_air）全闭环控制 + 闭环残差强化学习。

相对 v0.8 的核心升级（严格零真值泄漏，锁定座深 1.4cm 与 3cm 对称双目挂载）：
1. 全流程真闭环控制（彻底移除开环 MLP approach 与开环插值搬运）：
   - 运动学解耦：基于 SO-101 实际肩轴 (0.039, 0) 的精确 5-DOF 关节限位投影 IK
     （3D 末端位置 + 1D 俯仰 + 1D 滚转），消除 v0.8 6x5 过约束偏航冲突导致的 ±2.4cm 切向稳态误差；
   - 无碰撞颚口对准：AIR_SEAT_Z=0.019m（方块半宽 1.8cm + 1mm 间隙，贴合固定颚内垫 z=0），
     消除旧 0.5cm 设定导致的固定颚硬撞方块与高穿透问题（座深 AIR_SEAT_DEPTH=0.014m 锁定不动）；
   - 主动视觉搜索（air_observe）：若默认观察位未检测到方块，闭环扫视工作空间直至双目锁定；
   - 闭环视觉伺服预备位（approach）：以 5-DOF 闭环 IK 伺服替代旧开环 MLP _act("approach")，
     严格横向对准后执行双目优先中值锁距；
   - 两阶段无碰撞推进（advance）：横向优先伺服（横向误差 > 6mm 时抑制前向推进）+ 近距双目锁定防单目跳变
     + 避手/可达自适应俯仰调度（近中距稍陡避开手部包围球，远距适度放平防关节饱和）；
   - 双目锁定闭合（close）+ 本体 q5 夹持确认与回退重试；
   - 松手后静置夹紧落座 + 5-DOF 闭环柔顺搬运（含 dq5 滑脱保护）至 end_pose。
2. 闭环多步残差 RL（替代 v0.8 整集一次采样开环残差）：
   - 2 层 MLP(64x64) 策略 + 价值基线 V(s)，输入 16 维纯真实传感器闭环观测
     （双目估计 + 本体编码器 q5/dq5/tip/pitch + 阶段/重试信息，无任何真值或 DR 标志泄漏）；
   - 输出 5 维有界平滑残差 Δa（切向、世界 z、pitch、闭合速率、持物夹紧），
     不含径向座深维（座深 1.4cm 锁定不动）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time

import mujoco
import numpy as np

import env_v05 as V
import expert_grasp as E
import grasp_v07 as G
import skills_v079 as SK9

AIR_OBS_DIM = 16
# Δa = [切向偏移(m), 世界z偏移(m), pitch偏移(rad), 闭合速率偏移, 持物夹紧偏移]
AIR_BOUNDS = np.array([0.010, 0.012, 0.12, 0.018, 0.020], dtype=float)
SHOULDER_XY = np.array([0.039, 0.0], dtype=float)


def shoulder_frame(target_pos, pitch):
    """SO-101 5-DOF 可达夹爪坐标系：偏航对齐实际肩轴 (0.039, 0)。"""
    d = np.asarray(target_pos[:2], float) - SHOULDER_XY
    r_dir = d / max(float(np.linalg.norm(d)), 1e-6)
    f = np.array([np.cos(pitch) * r_dir[0], np.cos(pitch) * r_dir[1],
                  -np.sin(pitch)])
    a = np.array([-r_dir[1], r_dir[0], 0.0])
    y = np.cross(a, f)
    return np.column_stack([f, y, a])


def ik_dq_5dof_safe(target_pos, target_pitch, gain_p=0.55, gain_o=0.55,
                    max_dq=0.05):
    """精确 5-DOF 阻尼最小二乘 IK（3 位置 + 1 俯仰 + 1 滚转）+ 活动集关节限位投影。"""
    jacp = np.zeros((3, E.MODEL.nv))
    jacr = np.zeros((3, E.MODEL.nv))
    mujoco.mj_jacSite(E.MODEL, E.DATA, jacp, jacr,
                      E.MODEL.site("gripperframe").id)
    R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    f = R[:, 0]
    a = R[:, 2]

    d = np.asarray(target_pos[:2], float) - SHOULDER_XY
    r_dir = d / max(float(np.linalg.norm(d)), 1e-6)
    f_des = np.array([np.cos(target_pitch) * r_dir[0],
                      np.cos(target_pitch) * r_dir[1],
                      -np.sin(target_pitch)])
    a_des = np.array([-r_dir[1], r_dir[0], 0.0])

    e_pitch = float(np.dot(np.cross(f, f_des), a_des))
    e_roll = float(np.dot(np.cross(a, a_des), f_des))
    J_pitch = a_des @ jacr[:, :5]
    J_roll = f_des @ jacr[:, :5]

    J = np.vstack([jacp[:, :5],
                   0.30 * J_pitch[None, :],
                   0.30 * J_roll[None, :]])
    err = np.concatenate([
        gain_p * (np.asarray(target_pos, float) - E.tip_pos()),
        [0.30 * gain_o * e_pitch, 0.30 * gain_o * e_roll],
    ])

    q = E.DATA.qpos[:5]
    mask = np.ones(5, dtype=float)
    dq5 = np.zeros(5, dtype=float)
    for _ in range(2):
        Jm = J * mask[None, :]
        dq5 = Jm.T @ np.linalg.solve(Jm @ Jm.T + 0.0008 * np.eye(5), err)
        blocked = (((q >= E.Q_MAX[:5] - 0.015) & (dq5 > 0))
                   | ((q <= E.Q_MIN[:5] + 0.015) & (dq5 < 0)))
        if not np.any(blocked & (mask > 0)):
            break
        mask[blocked] = 0.0

    dq = np.zeros(6)
    dq[:5] = np.clip(dq5, -max_dq, max_dq)
    return dq


def air_obs_v09(cb, cube_est, pitch_cur, phase_id, retry_idx,
                prev_q5, dq5_smooth, end_pose):
    """16 维纯真实传感器闭环观测（零真值、零 DR 标志泄漏）。"""
    cube_est = np.asarray(cube_est, float)
    tip = E.tip_pos()
    r = float(np.linalg.norm(cube_est[:2] - SHOULDER_XY))
    th = float(np.arctan2(cube_est[1], cube_est[0] - SHOULDER_XY[0]))
    vis = cb.vision
    stereo_on = 1.0 if getattr(vis, "last_source", None) in (
        "stereo_only", "stereo_fused") else 0.0
    fuse_w = float(getattr(vis, "fuse_w_mean", 0.5) or 0.5)
    q5 = float(E.DATA.qpos[5])
    return np.array([
        r - 0.24,
        np.sin(th),
        np.cos(th),
        cube_est[2] - 0.19,
        float(pitch_cur) - 0.85,
        tip[2] - 0.19,
        cube_est[0] - tip[0],
        cube_est[1] - tip[1],
        cube_est[2] - tip[2],
        q5 - 0.35,
        float(np.clip(dq5_smooth * 20.0, -2.0, 2.0)),
        stereo_on,
        fuse_w,
        float(phase_id),          # 0.0=advance, 0.5=close, 1.0=carry
        float(retry_idx) / 2.0,
        float(prev_q5) - 0.35,
    ], dtype=float)


class ClosedLoopResidualPolicy:
    """两层 MLP(64x64) 高斯闭环残差策略 + 价值头 V(s)，纯 NumPy。"""

    def __init__(self, obs_dim=AIR_OBS_DIM, act_dim=len(AIR_BOUNDS),
                 bounds=AIR_BOUNDS, hidden=64, sigma0=0.40, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.bounds = np.asarray(bounds, dtype=float)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(self.obs_dim),
                             (self.obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, 0.008, (hidden, self.act_dim))
        self.b3 = np.zeros(self.act_dim)
        self.logstd = np.full(self.act_dim, np.log(sigma0))
        # 价值基线头 V(s)
        self.VW1 = rng.normal(0, 1.0 / np.sqrt(self.obs_dim),
                              (self.obs_dim, hidden))
        self.Vb1 = np.zeros(hidden)
        self.VW2 = rng.normal(0, 0.01, (hidden, 1))
        self.Vb2 = np.zeros(1)
        self.obs_mean = np.zeros(self.obs_dim)
        self.obs_std = np.ones(self.obs_dim)

    def update_obs_stats(self, obs):
        obs = np.asarray(obs, dtype=float)
        if len(obs) >= 8:
            self.obs_mean = 0.8 * self.obs_mean + 0.2 * obs.mean(axis=0)
            self.obs_std = np.maximum(0.8 * self.obs_std + 0.2 * obs.std(axis=0), 0.1)

    def _norm(self, obs):
        x = (np.asarray(obs, dtype=float) - self.obs_mean) / self.obs_std
        return np.clip(x, -5.0, 5.0)

    def mean(self, obs):
        x = self._norm(obs)
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return h2 @ self.W3 + self.b3

    def value(self, obs):
        x = self._norm(obs)
        hv = np.tanh(x @ self.VW1 + self.Vb1)
        v = hv @ self.VW2 + self.Vb2
        return v.squeeze(-1)

    def act(self, obs, rng=None, deterministic=False):
        mu = self.mean(obs)
        std = np.exp(self.logstd)
        if deterministic:
            u = mu.copy()
        else:
            u = mu + std * rng.normal(size=self.act_dim)
        logp = float(-0.5 * np.sum(((u - mu) / std) ** 2)
                     - np.sum(self.logstd)
                     - 0.5 * self.act_dim * np.log(2 * np.pi))
        delta = self.bounds * np.tanh(u)
        return delta, u, logp

    def state_dict(self):
        return {
            "W1": self.W1.copy(), "b1": self.b1.copy(),
            "W2": self.W2.copy(), "b2": self.b2.copy(),
            "W3": self.W3.copy(), "b3": self.b3.copy(),
            "logstd": self.logstd.copy(),
            "VW1": self.VW1.copy(), "Vb1": self.Vb1.copy(),
            "VW2": self.VW2.copy(), "Vb2": self.Vb2.copy(),
            "obs_mean": self.obs_mean.copy(), "obs_std": self.obs_std.copy(),
            "bounds": self.bounds.copy(),
            "obs_dim": np.array(self.obs_dim),
            "act_dim": np.array(self.act_dim),
            "hidden": np.array(self.hidden),
        }

    def load(self, d):
        for k in ("W1", "b1", "W2", "b2", "W3", "b3", "logstd",
                  "VW1", "Vb1", "VW2", "Vb2", "obs_mean", "obs_std"):
            if k in d:
                setattr(self, k, np.asarray(d[k], dtype=float).copy())
        if "bounds" in d:
            self.bounds = np.asarray(d["bounds"], dtype=float).copy()
        return self

    def params(self):
        return self.state_dict()

    def update(self, obs, u, adv, old_logp, returns=None, lr=2.0e-3,
               v_lr=4e-3, epochs=6, minibatch=128, clip=0.18,
               beta_kl=0.015, sigma_prior=0.5, ent_coef=0.002,
               adam_state=None, rng=None):
        return self.ppo_update(
            obs, u, old_logp, adv, returns=returns, lr=lr, v_lr=v_lr,
            clip=clip, beta_kl=beta_kl, sigma_prior=sigma_prior,
            ent_coef=ent_coef, epochs=epochs, batch_size=minibatch,
            adam_state=adam_state)

    def save(self, path):
        np.savez(path, **self.state_dict())

    @classmethod
    def from_file(cls, path):
        d = np.load(path, allow_pickle=True)
        p = cls(obs_dim=int(d["obs_dim"]), act_dim=int(d["act_dim"]),
                bounds=d["bounds"], hidden=int(d["hidden"]))
        return p.load(d)

    def ppo_update(self, obs, u, old_logp, adv, returns=None,
                   lr=2.5e-3, v_lr=4e-3, clip=0.18, beta_kl=0.015,
                   sigma_prior=0.5, ent_coef=0.002, epochs=6,
                   batch_size=64, target_kl=0.04, adam_state=None):
        """Mini-batch PPO-Clip + 弱 KL 先验锚 + 价值基线回归 + 目标 KL 早停。"""
        obs = self._norm(obs)
        u = np.asarray(u, dtype=float)
        old_logp = np.asarray(old_logp, dtype=float)
        adv = np.asarray(adv, dtype=float)
        if adv.std() > 1e-8:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs)
        if n == 0:
            return {"clip_frac": 0.0, "approx_kl": 0.0,
                    "kl_to_prior": 0.0, "mu_abs_mean": 0.0,
                    "std_mean": float(np.mean(np.exp(self.logstd))),
                    "epochs_ran": 0, "early_stop": False}, adam_state

        actor_names = ["W1", "b1", "W2", "b2", "W3", "b3", "logstd"]
        critic_names = ["VW1", "Vb1", "VW2", "Vb2"]
        if adam_state is None:
            adam_state = {
                "m": {k: np.zeros_like(getattr(self, k))
                      for k in actor_names + critic_names},
                "v": {k: np.zeros_like(getattr(self, k))
                      for k in actor_names + critic_names},
                "t": 0,
            }

        def adam_step(names, grads, step_lr):
            adam_state["t"] += 1
            t = adam_state["t"]
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k in names:
                g = np.clip(grads[k], -2.0, 2.0)
                m = b1 * adam_state["m"][k] + (1.0 - b1) * g
                v = b2 * adam_state["v"][k] + (1.0 - b2) * (g * g)
                adam_state["m"][k] = m
                adam_state["v"][k] = v
                m_hat = m / (1.0 - b1 ** t)
                v_hat = v / (1.0 - b2 ** t)
                setattr(self, k,
                        getattr(self, k) - step_lr * m_hat / (np.sqrt(v_hat) + eps))

        rng = np.random.default_rng(int(adam_state["t"]) + 17)
        last_info = {}
        early_stop = False
        for ep in range(epochs):
            idx = rng.permutation(n)
            clip_fracs, approx_kls = [], []
            for start in range(0, n, batch_size):
                bi = idx[start:start + batch_size]
                o, ub, olp, ab = obs[bi], u[bi], old_logp[bi], adv[bi]
                bn = len(bi)

                h1 = np.tanh(o @ self.W1 + self.b1)
                h2 = np.tanh(h1 @ self.W2 + self.b2)
                mu = h2 @ self.W3 + self.b3
                std = np.exp(self.logstd)
                z = (ub - mu) / std
                logp = (-0.5 * np.sum(z ** 2, 1) - np.sum(self.logstd)
                        - 0.5 * self.act_dim * np.log(2 * np.pi))
                log_ratio = np.clip(logp - olp, -10.0, 10.0)
                ratio = np.exp(log_ratio)
                clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
                use_ratio = (ratio * ab) <= (clipped * ab)

                clip_fracs.append(float(np.mean(~use_ratio)))
                approx_kls.append(float(np.mean((ratio - 1.0) - log_ratio)))

                dlogp = -np.where(use_ratio, ratio * ab, 0.0) / bn
                dmu = dlogp[:, None] * (z / std)
                dlogstd = np.sum(dlogp[:, None] * (z ** 2 - 1.0), 0)
                dmu = dmu + beta_kl * mu / (sigma_prior ** 2) / bn
                dlogstd = dlogstd + beta_kl * (
                    np.exp(2 * self.logstd) / (sigma_prior ** 2) - 1.0) * 0.05
                dlogstd = dlogstd - ent_coef

                grads = {}
                grads["W3"] = h2.T @ dmu
                grads["b3"] = dmu.sum(0)
                dh2 = dmu @ self.W3.T
                dh2_pre = dh2 * (1.0 - h2 ** 2)
                grads["W2"] = h1.T @ dh2_pre
                grads["b2"] = dh2_pre.sum(0)
                dh1 = dh2_pre @ self.W2.T
                dh1_pre = dh1 * (1.0 - h1 ** 2)
                grads["W1"] = o.T @ dh1_pre
                grads["b1"] = dh1_pre.sum(0)
                grads["logstd"] = dlogstd
                adam_step(actor_names, grads, lr)
                self.logstd[:] = np.clip(self.logstd,
                                         np.log(0.10), np.log(0.55))

                if returns is not None:
                    rb = returns[bi]
                    hv = np.tanh(o @ self.VW1 + self.Vb1)
                    vp = (hv @ self.VW2 + self.Vb2).squeeze(-1)
                    dv = (2.0 * (vp - rb) / bn)[:, None]
                    vgrads = {}
                    vgrads["VW2"] = hv.T @ dv
                    vgrads["Vb2"] = dv.sum(0)
                    dhv = (dv @ self.VW2.T) * (1.0 - hv ** 2)
                    vgrads["VW1"] = o.T @ dhv
                    vgrads["Vb1"] = dhv.sum(0)
                    adam_step(critic_names, vgrads, v_lr)

            mean_kl = float(np.mean(approx_kls))
            mu_all = self.mean(obs)
            kl_prior = float(np.mean(
                0.5 * np.sum((mu_all / sigma_prior) ** 2, 1)))
            last_info = {
                "clip_frac": float(np.mean(clip_fracs)),
                "approx_kl": mean_kl,
                "kl_to_prior": kl_prior,
                "mu_abs_mean": float(np.mean(np.abs(mu_all))),
                "std_mean": float(np.mean(np.exp(self.logstd))),
                "epochs_ran": ep + 1,
            }
            if target_kl is not None and mean_kl > 1.5 * target_kl:
                early_stop = True
                break
        last_info["early_stop"] = early_stop
        return last_info, adam_state


class CerebellumV09Air(SK9.CerebellumV079):
    """v0.9 空中抓取全闭环运行时（锁定座深 1.4cm 与 3cm 对称双目挂载）。"""

    AIR_SEAT_DEPTH = 0.014   # 锁定不动
    AIR_SEAT_Z = 0.019       # 贴合固定颚垫 (cube半宽1.8cm + 1mm间隙)，消除硬撞
    AIR_Z_BIAS = 0.0         # 5-DOF 精确 IK 无需旧 Z 偏置补偿

    RL_STRIDE = 20
    DELTA_EMA = 0.70

    residual_air_policy = None
    residual_rng = None
    residual_deterministic = True
    residual_fixed = None

    def _query_closed_loop_residual(self, cube_est, pitch_cur, phase_id,
                                    retry_idx, prev_q5, dq5_smooth,
                                    end_pose):
        obs = air_obs_v09(self, cube_est, pitch_cur, phase_id,
                          retry_idx, prev_q5, dq5_smooth, end_pose)
        if self.residual_fixed is not None:
            raw = np.asarray(self.residual_fixed, float)
            u, logp = None, None
        elif self.residual_air_policy is not None:
            raw, u, logp = self.residual_air_policy.act(
                obs, rng=self.residual_rng,
                deterministic=self.residual_deterministic)
        else:
            raw = np.zeros(len(AIR_BOUNDS), dtype=float)
            u, logp = None, None

        if self._cl_delta is None:
            self._cl_delta = raw.copy()
        else:
            a = self.DELTA_EMA
            self._cl_delta = a * raw + (1.0 - a) * self._cl_delta

        if u is not None:
            self._cl_traj.append({
                "obs": obs.tolist(),
                "u": u.tolist(),
                "logp": float(logp),
                "delta": self._cl_delta.tolist(),
                "phase": float(phase_id),
            })
        self._cl_deltas_log.append(self._cl_delta.tolist())
        return self._cl_delta

    def _air_pitch_base(self, cube0):
        """避手/可达自适应基准俯仰（纯视觉估计，零真值）。"""
        cube0 = np.asarray(cube0, float)
        p = G.air_pitch_for_height(cube0[2]) + np.radians(4.0)
        r = float(np.linalg.norm(cube0[:2] - SHOULDER_XY))
        if r > 0.28:
            p -= np.radians(min(18.0, (r - 0.28) * 320.0))
        return float(np.clip(p, np.radians(24.0), np.radians(68.0)))

    # 固定俯仰偏置（rad）：参数扫描 /tmp/sweep_v09_air_pitch 显示 -0.05 在 std 94% / DR 86%（零残差 86% / 82%），
    # 是唯一同时显著提升 std 与 DR 的常量修正；只作用于 advance/close 的闭环俯仰，与扫描口径一致。
    AIR_PITCH_CL_BIAS = -0.05

    def _air_pitch_cl(self, cube0):
        p = self._air_pitch_base(cube0) + self.AIR_PITCH_CL_BIAS
        if self._cl_delta is not None:
            p = p + float(self._cl_delta[2])
        return float(np.clip(p, np.radians(20.0), np.radians(72.0)))

    def _air_goal_cl(self, cube0, pitch0):
        cube0 = np.asarray(cube0, float)
        Rd = shoulder_frame(cube0, pitch0)
        goal = cube0 - Rd @ np.array([-self.AIR_SEAT_DEPTH, 0.0,
                                      self.AIR_SEAT_Z])
        if self._cl_delta is None:
            return goal
        tang = Rd[:, 2]
        return (goal
                + tang * float(self._cl_delta[0])
                + np.array([0.0, 0.0, float(self._cl_delta[1])]))

    def _vis_update_guarded(self, allow_mono_jump=True):
        """双目优先视觉更新：近距时拒绝单目 >1.2cm 异常跳变。"""
        self._vision_update()
        src = getattr(self.vision, "last_source", None)
        if self.cube_est is not None:
            cur = np.asarray(self.cube_est, float)
            if src in ("stereo_only", "stereo_fused"):
                self._last_stereo_cube = cur.copy()
            elif (not allow_mono_jump
                  and getattr(self, "_last_stereo_cube", None) is not None):
                if np.linalg.norm(cur - self._last_stereo_cube) > 0.012:
                    self.cube_est = self._last_stereo_cube.copy()
                    self.vision.cube_est = self._last_stereo_cube.copy()

    def _air_dwell_stereo(self, steps=12):
        """原地多帧双目优先中值锁距。"""
        st_samples, all_samples = [], []
        q_hold = E.DATA.qpos[:6].copy()
        for _ in range(steps):
            dq = np.clip((q_hold - E.DATA.qpos[:6]) * 0.5, -0.03, 0.03)
            dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
            if self.air_hold is not None:
                self.air_hold.apply()
            self._vision_update()
            if self.cube_est is not None:
                c = np.asarray(self.cube_est, float).copy()
                all_samples.append(c)
                if getattr(self.vision, "last_source", None) in (
                        "stereo_only", "stereo_fused"):
                    st_samples.append(c)
            self.current_skill, self.current_stage = "grasp_air", "air_align"
            self._execute(dq, "air_align")
        if len(st_samples) >= 3:
            med = np.median(np.array(st_samples), axis=0)
            self._last_stereo_cube = med.copy()
            self.cube_est = med.copy()
            self.vision.cube_est = med.copy()
            return med
        if len(all_samples) >= 4:
            med = np.median(np.array(all_samples), axis=0)
            self.cube_est = med.copy()
            self.vision.cube_est = med.copy()
            return med
        return None

    def _closed_loop_end_pose_carry(self, end_pose, retry_idx, prev_q5):
        """松手后静置夹紧落座 + 5-DOF 闭环柔顺搬运（含 dq5 滑脱保护）。"""
        end_pos = np.asarray(end_pose["pos"], float)
        pitch = np.radians(float(end_pose["pitch_deg"]))

        # 松手后 10 步原位稳固夹紧，防止瞬间加速度导致方块滑脱
        q_settle = E.DATA.qpos[:6].copy()
        for _ in range(10):
            dq = np.clip((q_settle - E.DATA.qpos[:6]) * 0.4, -0.015, 0.015)
            dq[5] = -0.040 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0
            self.current_skill, self.current_stage = "grasp_air", "settle"
            self._execute(dq, "settle")

        goal = E.grasp_tip(end_pos, pitch)
        q5_prev = float(E.DATA.qpos[5])
        dq5_smooth = 0.0

        for t in range(135):
            q5 = float(E.DATA.qpos[5])
            dq5_smooth = 0.5 * (q5 - q5_prev) + 0.5 * dq5_smooth
            q5_prev = q5

            if t % (self.RL_STRIDE + 6) == 0:
                self._query_closed_loop_residual(
                    self._seat_cube_est(), np.radians(G.pitch_of_gripper()),
                    1.0, retry_idx, prev_q5, dq5_smooth, end_pose)

            grip_hold = float(np.clip(
                0.036 + (self._cl_delta[4] if self._cl_delta is not None else 0.0),
                0.015, 0.060))
            if dq5_smooth < -0.010:
                grip_hold = min(grip_hold + 0.015, 0.060)

            # 柔顺加速（前 20 步限速斜坡，防甩脱）
            max_dq = 0.020 + 0.024 * min(1.0, t / 20.0)
            dq = ik_dq_5dof_safe(goal, pitch, gain_p=0.55, gain_o=0.55,
                                 max_dq=max_dq)
            dq[5] = -grip_hold if q5 > E.GRIP_CLOSE else 0.0
            self.current_skill, self.current_stage = "grasp_air", "move_end_cl"
            self._execute(dq, "move_end_cl")
            if t % 6 == 0:
                self._vision_update()
            if float(np.linalg.norm(goal - E.tip_pos())) < 0.012 and t > 20:
                break

    def grasp_air(self, target=None, end_pose=None, air_cube=None,
                  timeout_steps=850):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        if air_cube is not None:
            self.air_hold = G.AirHold(air_cube)
        self.vision.plane_fusion = False
        self.cube_est = None
        self.vision.cube_est = None
        if hasattr(self.vision, "_raw_buf"):
            self.vision._raw_buf = []
        self._hand_track = True
        self.hand_min_dist = 9.9
        self.hand_contact_steps = 0
        self.max_penetration = 0.0

        self._last_stereo_cube = None
        self._cl_delta = None
        self._cl_traj = []
        self._cl_deltas_log = []
        retries = 0
        prev_q5 = float(E.GRIP_OPEN)

        try:
            # 1) 主动闭环视觉搜索 + 稳态双目锁距
            search_targets = [
                (V.SEARCH_GOAL, E.GRASP_PITCH, 35),
                (np.array([0.16, 0.14, 0.26]), np.radians(40), 30),
                (np.array([0.16, -0.14, 0.26]), np.radians(40), 30),
                (np.array([0.14, 0.0, 0.30]), np.radians(28), 30),
                (np.array([0.16, 0.18, 0.20]), np.radians(52), 30),
                (np.array([0.16, -0.18, 0.20]), np.radians(52), 30),
            ]
            found = False
            for s_goal, s_pitch, s_steps in search_targets:
                seen = 0
                for t in range(s_steps):
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    dq = ik_dq_5dof_safe(s_goal, s_pitch,
                                         gain_p=0.55, max_dq=0.06)
                    dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
                    self._execute(dq, "air_observe")
                    if self.step_count % 2 == 0:
                        self._vis_update_guarded(allow_mono_jump=True)
                        if self.cube_est is not None:
                            seen += 1
                    if seen >= 3 and t >= 10:
                        found = True
                        break
                if found:
                    break
            self._air_dwell_stereo(12)

            while True:
                # 2) 真闭环 5-DOF 视觉伺服至 8.5cm 对准预备位
                for t in range(100):
                    if self.step_count - t0 >= timeout_steps - 180:
                        break
                    cube0 = self._cube()
                    pitch0 = self._air_pitch_base(cube0)
                    Rd = shoulder_frame(cube0, pitch0)
                    standoff = self._air_goal_cl(cube0, pitch0) - Rd[:, 0] * 0.085
                    dq = ik_dq_5dof_safe(standoff, pitch0, gain_p=0.55,
                                         gain_o=0.60, max_dq=0.05)
                    dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    if self.step_count % 2 == 0:
                        self._vis_update_guarded(allow_mono_jump=True)
                    self.current_skill, self.current_stage = "grasp_air", "approach"
                    self._execute(dq, "approach")
                    e_loc = Rd.T @ (standoff - E.tip_pos())
                    if (np.linalg.norm(e_loc) < 0.010
                            and np.linalg.norm(e_loc[1:]) < 0.006 and t > 12):
                        break

                self._air_dwell_stereo(10)

                # 3) 两阶段无碰撞闭环 advance（横向优先 + 近距双目锁 + 在线闭环残差 RL）
                q5_prev = float(E.DATA.qpos[5])
                dq5_smooth = 0.0
                for t in range(110):
                    q5 = float(E.DATA.qpos[5])
                    dq5_smooth = 0.5 * (q5 - q5_prev) + 0.5 * dq5_smooth
                    q5_prev = q5
                    cube0 = self._cube()
                    if t % self.RL_STRIDE == 0:
                        self._query_closed_loop_residual(
                            cube0, self._air_pitch_cl(cube0),
                            0.0, retries, prev_q5, dq5_smooth, end_pose)
                    pitch0 = self._air_pitch_cl(cube0)
                    Rd = shoulder_frame(cube0, pitch0)
                    goal = self._air_goal_cl(cube0, pitch0)
                    e_loc = Rd.T @ (goal - E.tip_pos())
                    if np.linalg.norm(e_loc[1:]) > 0.006 and e_loc[0] > 0.012:
                        sub_goal = E.tip_pos() + Rd @ np.array([
                            min(e_loc[0], 0.004), e_loc[1], e_loc[2]])
                    else:
                        sub_goal = goal
                    dq = ik_dq_5dof_safe(sub_goal, pitch0, gain_p=0.50,
                                         gain_o=0.60, max_dq=self.AIR_ADV_MAXDQ)
                    dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    if self.step_count % 2 == 0:
                        self._vis_update_guarded(allow_mono_jump=(e_loc[0] > 0.04))
                    self.current_skill, self.current_stage = "grasp_air", "advance"
                    self._execute(dq, "advance")
                    if float(np.linalg.norm(goal - E.tip_pos())) < 0.006 and t > 12:
                        break

                # 4) 双目锁定闭环 close（闭合期间锁定洁净双目坐标防遮挡跳变 + 在线残差 RL）
                cube_lock = (self._last_stereo_cube.copy()
                             if self._last_stereo_cube is not None
                             else self._cube().copy())
                for t in range(85):
                    q5 = float(E.DATA.qpos[5])
                    dq5_smooth = 0.5 * (q5 - q5_prev) + 0.5 * dq5_smooth
                    q5_prev = q5
                    if t % self.RL_STRIDE == 0:
                        self._query_closed_loop_residual(
                            cube_lock, self._air_pitch_cl(cube_lock),
                            0.5, retries, prev_q5, dq5_smooth, end_pose)
                    pitch_lock = self._air_pitch_cl(cube_lock)
                    goal_lock = self._air_goal_cl(cube_lock, pitch_lock)
                    close_rate = float(np.clip(
                        0.032 + (self._cl_delta[3] if self._cl_delta is not None else 0.0),
                        0.010, 0.055))
                    dq = ik_dq_5dof_safe(goal_lock, pitch_lock,
                                         gain_p=0.35, gain_o=0.50, max_dq=0.012)
                    dq[5] = -close_rate if q5 > E.GRIP_CLOSE else 0.0
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    self.current_skill, self.current_stage = "grasp_air", "close"
                    self._execute(dq, "close")

                prev_q5 = float(E.DATA.qpos[5])
                if prev_q5 > 0.12 or retries >= 2 or (
                        self.step_count - t0 > timeout_steps - 200):
                    break
                retries += 1
                pitch_r = self._air_pitch_base(cube_lock)
                Rd = shoulder_frame(cube_lock, pitch_r)
                retreat = self._air_goal_cl(cube_lock, pitch_r) - Rd[:, 0] * 0.09
                for _ in range(55):
                    dq = ik_dq_5dof_safe(retreat, pitch_r, gain_p=0.50,
                                         max_dq=0.045)
                    dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
                    if self.air_hold is not None:
                        self.air_hold.apply()
                    self.current_skill, self.current_stage = "grasp_air", "advance"
                    self._execute(dq, "advance")
                    if float(np.linalg.norm(retreat - E.tip_pos())) < 0.015:
                        break

            seat_before = self._seat_local().copy()
            if self.air_hold is not None:
                self.air_hold.release()

            # 5) 闭环落座 + 5-DOF 柔顺搬运至 end_pose
            self._closed_loop_end_pose_carry(end_pose, retries, prev_q5)

        finally:
            self.air_hold = None
            self._hand_track = False
            self.vision.plane_fusion = True

        self._vision_update()
        cube = self._cube()
        err = float(np.linalg.norm(cube - np.asarray(end_pose["pos"])))
        goal = E.grasp_tip(np.asarray(end_pose["pos"], float),
                           np.radians(end_pose["pitch_deg"]))
        tip_err = float(np.linalg.norm(goal - E.tip_pos()))
        holding = self._holding() and E.cube_pos()[2] > 0.05
        ok = holding and tip_err < 0.07
        seat = self._seat_local()
        self._air_v09_info = {
            "traj": self._cl_traj,
            "deltas": self._cl_deltas_log,
        }
        return self._result(
            "grasp_air", "success" if ok else "failed", t0, tw,
            reason=None if ok else "empty_grasp/end_miss",
            end_err_est_m=err, tip_err_m=tip_err,
            air_retries=retries, holding=bool(holding),
            seat_depth_cm=float(-seat[0] * 100),
            seat_z_cm=float(seat[2] * 100),
            seat_depth_before_cm=float(-seat_before[0] * 100),
            hand_contact=bool(self.hand_contact_steps > 0),
            hand_contact_steps=int(self.hand_contact_steps),
            hand_min_dist_cm=float(self.hand_min_dist * 100),
            max_penetration_mm=float(self.max_penetration * 1000),
            pitch_deg=G.pitch_of_gripper())
