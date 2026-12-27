"""笨笨 v0.95 地面抓取全闭环控制 + 多阶段 Actor-Critic PPO（ground 专属）。

相对 v0.8 的核心升级（零特权真值，全在线本体+腕部视觉闭环）：
1. 搜索与观测闭环：IK 伺服到观测位 + 名义腕部相机桌面平面射线投影
   + 在线障碍物地图累积 obs_map。
2. 悬停视觉再定位：高空安全过渡（safe_z <= 0.22m）+ 连续一致性门控
   （防 DR 视觉单帧野值拉偏）+ 多帧驻留中值滤波；远距自适应降低下俯角。
3. 全程闭环下探：取消 v0.8 冻结 grasp_point 的开环做法，下探上半段持续融合
   腕部视觉更新目标 XY，桌面高度锁定物理桌面平面（+ RL 微调 dz）。
4. 闭合/抬起接触与滑脱闭环：实时监测夹爪关节角 q5 与速度 dq5；适配 realistic
   最小 14mm 方块防误松爪，空夹/滑脱自动张爪回悬停重观测再抓取（最多 1 次重试）。
5. 避障平稳两段搬运 + 积分闭环末端精对准：先高空避障低加速度逼近目标 XY
   （max_dq=0.032 防甩脱）再直降到 end_pose，杜绝弧线插值导致的 5DOF 肘/腕
   反向分支翻转；末段叠加有界积分消除 DR 关节偏置/回差稳态误差。
6. 多阶段闭环 Actor-Critic PPO + GAE：在 hover_refine / descend / close_lift /
   move_end 四个闭环决策节点接收 20 维实时在线状态并输出有界残差修正；
   终点误差严格按原始 end_pose 评估（零 reward hacking）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import time
import numpy as np
import mujoco

import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import skills_v079 as SK9
import wrist_stereo_v078 as ST8

# 决策节点: 0=hover_refine, 1=descend, 2=close_lift, 3=move_end
GROUND_CL_OBS_DIM = 20
GROUND_CL_ACT_DIM = 4
HOVER_SETTLE_MAX = 45
STAGED_DESCENT = True
STAGED_DZ = 0.012
HOVER_GAIN_O = 0.9
GROUND_CL_BOUNDS = np.array([0.015, 0.015, 0.015, 0.12], dtype=float)
TABLE_CUBE_Z = 0.018


def project_to_table(cube_est, center=SK9.CerebellumV079.STEREO_CENTER,
                     tilt_deg=SK9.CerebellumV079.STEREO_TILT_DEG,
                     baseline=SK9.CerebellumV079.STEREO_BASELINE,
                     table_z=TABLE_CUBE_Z):
    """用 v0.7.9 名义左眼相机位姿将视觉估计射线投影到桌面平面 z=table_z。"""
    if cube_est is None:
        return None
    c = np.asarray(cube_est, dtype=float)
    (cam_l, _), _ = ST8.stereo_poses(center, tilt_deg, baseline)
    ray = c - cam_l
    if ray[2] < -0.04 and cam_l[2] > table_z + 0.02:
        t = (table_z - cam_l[2]) / ray[2]
        if 0.04 < t < 2.5:
            p = cam_l + t * ray
            if 0.05 < p[0] < 0.52 and abs(p[1]) < 0.42:
                return np.array([p[0], p[1], table_z], dtype=float)
    return np.array([c[0], c[1], table_z], dtype=float)


def adaptive_ground_pitch(cube_xy):
    """远距方块（如 realistic r=0.37m）适度降低下俯角，避免 5DOF 关节限位。"""
    r = float(np.linalg.norm(cube_xy[:2]))
    drop_deg = float(np.clip((r - 0.30) * 130.0, 0.0, 13.0))
    return float(np.radians(68.0 - drop_deg))


# ============================================================ Actor-Critic PPO
class ClosedLoopActorCriticPPO:
    """2 层 tanh Actor + 2 层 tanh Value Critic（纯 NumPy，GAE + PPO Clip + KL 锚）。"""

    def __init__(self, obs_dim=GROUND_CL_OBS_DIM, act_dim=GROUND_CL_ACT_DIM,
                 bounds=GROUND_CL_BOUNDS, hidden=64, sigma0=0.38, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.bounds = np.asarray(bounds, dtype=float)

        # Actor
        self.W1 = rng.normal(0, 1.0 / np.sqrt(obs_dim), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, 0.01, (hidden, act_dim))
        self.b3 = np.zeros(act_dim)
        self.logstd = np.full(act_dim, np.log(sigma0))

        # Value Critic
        self.VW1 = rng.normal(0, 1.0 / np.sqrt(obs_dim), (obs_dim, hidden))
        self.Vb1 = np.zeros(hidden)
        self.VW2 = rng.normal(0, 1.0 / np.sqrt(hidden), (hidden, hidden))
        self.Vb2 = np.zeros(hidden)
        self.VW3 = rng.normal(0, 0.05, (hidden, 1))
        self.Vb3 = np.zeros(1)

        # Running obs normalization
        self.obs_mean = np.zeros(obs_dim)
        self.obs_std = np.ones(obs_dim)

    def params(self):
        return {
            "W1": self.W1.copy(), "b1": self.b1.copy(),
            "W2": self.W2.copy(), "b2": self.b2.copy(),
            "W3": self.W3.copy(), "b3": self.b3.copy(),
            "logstd": self.logstd.copy(),
            "VW1": self.VW1.copy(), "Vb1": self.Vb1.copy(),
            "VW2": self.VW2.copy(), "Vb2": self.Vb2.copy(),
            "VW3": self.VW3.copy(), "Vb3": self.Vb3.copy(),
            "obs_mean": self.obs_mean.copy(), "obs_std": self.obs_std.copy(),
            "bounds": self.bounds.copy(),
        }

    def load(self, d):
        for k in ("W1", "b1", "W2", "b2", "W3", "b3", "logstd",
                  "VW1", "Vb1", "VW2", "Vb2", "VW3", "Vb3",
                  "obs_mean", "obs_std", "bounds"):
            setattr(self, k, np.asarray(d[k], dtype=float).copy())
        self.obs_dim = self.W1.shape[0]
        self.hidden = self.W1.shape[1]
        self.act_dim = self.W3.shape[1]
        return self

    def save(self, path):
        np.savez(path, **self.params())

    @classmethod
    def from_file(cls, path):
        d = np.load(path)
        p = cls(obs_dim=d["W1"].shape[0], act_dim=d["W3"].shape[1],
                bounds=d["bounds"], hidden=d["W1"].shape[1])
        return p.load(d)

    def update_obs_stats(self, obs_batch, blend=0.5):
        obs_batch = np.asarray(obs_batch, dtype=float)
        m = obs_batch.mean(axis=0)
        s = np.maximum(obs_batch.std(axis=0), 1e-2)
        if np.allclose(self.obs_mean, 0.0) and np.allclose(self.obs_std, 1.0):
            self.obs_mean, self.obs_std = m, s
        else:
            self.obs_mean = (1.0 - blend) * self.obs_mean + blend * m
            self.obs_std = (1.0 - blend) * self.obs_std + blend * s

    def _norm(self, obs):
        return np.clip((np.asarray(obs, dtype=float) - self.obs_mean) / self.obs_std, -8.0, 8.0)

    def forward_actor(self, o):
        h1 = np.tanh(o @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        mu = h2 @ self.W3 + self.b3
        return mu, h1, h2

    def forward_critic(self, o):
        vh1 = np.tanh(o @ self.VW1 + self.Vb1)
        vh2 = np.tanh(vh1 @ self.VW2 + self.Vb2)
        val = (vh2 @ self.VW3 + self.Vb3).squeeze(-1)
        return val, vh1, vh2

    def act(self, obs, rng=None, deterministic=False):
        o = self._norm(obs)
        mu, _, _ = self.forward_actor(o)
        val, _, _ = self.forward_critic(o)
        std = np.exp(self.logstd)
        if deterministic:
            u = mu.copy()
        else:
            u = mu + std * rng.standard_normal(self.act_dim)
        logp = float(-0.5 * np.sum(((u - mu) / std) ** 2)
                     - np.sum(self.logstd)
                     - 0.5 * self.act_dim * np.log(2.0 * np.pi))
        delta = np.tanh(u) * self.bounds
        return delta, u, logp, float(val)

    def update(self, obs, u, adv, ret, old_logp,
               lr_actor=2.5e-3, lr_critic=5e-3, epochs=6, minibatch=64,
               clip=0.2, beta_kl=0.025, ent_coef=0.005, sigma_prior=0.40,
               adam_state=None, grad_clip=1.0, rng=None):
        obs = np.asarray(obs, dtype=float)
        u = np.asarray(u, dtype=float)
        adv = np.asarray(adv, dtype=float)
        ret = np.asarray(ret, dtype=float)
        old_logp = np.asarray(old_logp, dtype=float)
        n = len(obs)
        o_all = self._norm(obs)
        # Advantage normalization
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        actor_names = ["W1", "b1", "W2", "b2", "W3", "b3", "logstd"]
        critic_names = ["VW1", "Vb1", "VW2", "Vb2", "VW3", "Vb3"]
        if adam_state is None:
            adam_state = {k: [np.zeros_like(getattr(self, k)),
                              np.zeros_like(getattr(self, k)), 0]
                          for k in actor_names + critic_names}

        rng = rng or np.random.default_rng(0)
        clip_fracs, kls, v_losses, ratios = [], [], [], []

        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, minibatch):
                idx = perm[start:start + minibatch]
                m = len(idx)
                o = o_all[idx]
                ub = u[idx]
                ab = adv[idx]
                rb = ret[idx]
                olp = old_logp[idx]

                # --- Actor forward & PPO + KL + Entropy grad ---
                mu, h1, h2 = self.forward_actor(o)
                std = np.exp(self.logstd)
                z = (ub - mu) / std
                logp = (-0.5 * np.sum(z ** 2, axis=1)
                        - np.sum(self.logstd)
                        - 0.5 * self.act_dim * np.log(2.0 * np.pi))
                ratio = np.exp(np.clip(logp - olp, -10.0, 10.0))
                clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
                use_ratio = (ratio * ab) <= (clipped * ab)
                dlogp = -np.where(use_ratio, ratio * ab, 0.0) / m
                dmu = dlogp[:, None] * (z / std)
                dlogstd = np.sum(dlogp[:, None] * (z ** 2 - 1.0), axis=0)
                # KL anchor toward zero-residual prior + mild entropy bonus
                dmu = dmu + (beta_kl / (sigma_prior ** 2)) * mu / m
                dlogstd = dlogstd + beta_kl * (
                    np.exp(2.0 * self.logstd) / (sigma_prior ** 2) - 1.0) * 0.08 - ent_coef

                g_act = {}
                g_act["W3"] = h2.T @ dmu
                g_act["b3"] = dmu.sum(axis=0)
                dh2 = (dmu @ self.W3.T) * (1.0 - h2 ** 2)
                g_act["W2"] = h1.T @ dh2
                g_act["b2"] = dh2.sum(axis=0)
                dh1 = (dh2 @ self.W2.T) * (1.0 - h1 ** 2)
                g_act["W1"] = o.T @ dh1
                g_act["b1"] = dh1.sum(axis=0)
                g_act["logstd"] = dlogstd

                gn = np.sqrt(sum(float(np.sum(v ** 2)) for v in g_act.values()))
                if gn > grad_clip:
                    for k in g_act:
                        g_act[k] *= grad_clip / gn

                for k in actor_names:
                    mm, vv, tt = adam_state[k]
                    tt += 1
                    mm[:] = 0.9 * mm + 0.1 * g_act[k]
                    vv[:] = 0.999 * vv + 0.001 * (g_act[k] ** 2)
                    mh = mm / (1.0 - 0.9 ** tt)
                    vh = vv / (1.0 - 0.999 ** tt)
                    p = getattr(self, k)
                    p -= lr_actor * mh / (np.sqrt(vh) + 1e-8)
                    adam_state[k][2] = tt
                self.logstd[:] = np.clip(self.logstd, np.log(0.08), np.log(0.55))

                # --- Critic forward & MSE loss grad ---
                val, vh1, vh2 = self.forward_critic(o)
                verr = (val - rb)
                v_losses.append(float(0.5 * np.mean(verr ** 2)))
                dv = (verr / m)[:, None]
                g_cri = {}
                g_cri["VW3"] = vh2.T @ dv
                g_cri["Vb3"] = dv.sum(axis=0)
                dvh2 = (dv @ self.VW3.T) * (1.0 - vh2 ** 2)
                g_cri["VW2"] = vh1.T @ dvh2
                g_cri["Vb2"] = dvh2.sum(axis=0)
                dvh1 = (dvh2 @ self.VW2.T) * (1.0 - vh1 ** 2)
                g_cri["VW1"] = o.T @ dvh1
                g_cri["Vb1"] = dvh1.sum(axis=0)

                gn_c = np.sqrt(sum(float(np.sum(v ** 2)) for v in g_cri.values()))
                if gn_c > grad_clip:
                    for k in g_cri:
                        g_cri[k] *= grad_clip / gn_c

                for k in critic_names:
                    mm, vv, tt = adam_state[k]
                    tt += 1
                    mm[:] = 0.9 * mm + 0.1 * g_cri[k]
                    vv[:] = 0.999 * vv + 0.001 * (g_cri[k] ** 2)
                    mh = mm / (1.0 - 0.9 ** tt)
                    vh = vv / (1.0 - 0.999 ** tt)
                    p = getattr(self, k)
                    p -= lr_critic * mh / (np.sqrt(vh) + 1e-8)
                    adam_state[k][2] = tt

                clip_fracs.append(float(np.mean(~use_ratio)))
                kls.append(float(np.mean(0.5 * np.sum((mu / sigma_prior) ** 2, axis=1))))
                ratios.append(float(np.mean(ratio)))

        info = {
            "ratio_mean": float(np.mean(ratios)),
            "clip_frac": float(np.mean(clip_fracs)),
            "kl_to_prior": float(np.mean(kls)),
            "v_loss": float(np.mean(v_losses)),
            "std_mean": float(np.mean(np.exp(self.logstd))),
        }
        return info, adam_state


# ============================================================ 全闭环控制器
class ClosedLoopGroundV09(SK9.CerebellumV079):
    """v0.95 地面抓取全闭环控制器（自包含，不依赖旧版 .pkl 模仿骨干）。"""

    cl_policy = None
    cl_rng = None
    cl_deterministic = True

    def __init__(self, target, obstacles, dr=None, use_safety=True,
                 rng=None, fault=None):
        super().__init__(None, target, obstacles, dr=dr,
                         use_safety=use_safety, rng=rng, fault=fault)
        self.obs_map = []
        self._rl_traj = []

    def _proj(self, cube_est):
        return project_to_table(
            cube_est, center=self.STEREO_CENTER,
            tilt_deg=self.STEREO_TILT_DEG, baseline=self.STEREO_BASELINE)

    # -------------------------------------------------- 在线障碍物地图
    def _update_obs_map(self):
        for o in (self.obs_est or []):
            xy = np.asarray(o["xy"], dtype=float)
            if not (0.08 < xy[0] < 0.48 and abs(xy[1]) < 0.35):
                continue
            h = float(np.clip(o.get("h", 0.09), 0.04, 0.14))
            r = float(np.clip(o.get("r", 0.028), 0.018, 0.042))
            matched = False
            for m in self.obs_map:
                if np.linalg.norm(m["xy"] - xy) < 0.075:
                    m["xy"] = 0.7 * m["xy"] + 0.3 * xy
                    m["h"] = max(m["h"], h)
                    m["r"] = max(m["r"], r)
                    m["hits"] += 1
                    matched = True
                    break
            if not matched and len(self.obs_map) < 6:
                self.obs_map.append({"xy": xy.copy(), "h": h, "r": r, "hits": 1})

    def _safe_z(self):
        max_h = max((o["h"] for o in self.obs_map), default=0.10)
        return float(np.clip(max_h + 0.08, 0.19, 0.22))

    def _vision_update(self):
        super()._vision_update()
        self._update_obs_map()

    # -------------------------------------------------- 闭环避障安全滤波
    def _apply_obs_avoid(self, goal_tip, stage_name):
        if not self.use_safety or not self.obs_map:
            return goal_tip
        if stage_name in ("descend_low", "close", "fine_align", "search"):
            return goal_tip
        tip = E.tip_pos()
        g = np.asarray(goal_tip, dtype=float).copy()
        for o in self.obs_map:
            oxy = o["xy"]
            oh = o["h"]
            margin = o["r"] + 0.045
            d_tip = tip[:2] - oxy
            dist_tip = float(np.linalg.norm(d_tip))
            if tip[2] < oh + 0.06 and dist_tip < margin and dist_tip > 1e-5:
                push = (d_tip / dist_tip) * (margin - dist_tip) * 0.85
                g[:2] += push
                g[2] = max(g[2], min(oh + 0.08, 0.22))
            if stage_name in ("hover", "move_end", "lift"):
                seg = g[:2] - tip[:2]
                seg_len2 = float(np.dot(seg, seg))
                if seg_len2 > 1e-6:
                    t_proj = float(np.clip(np.dot(oxy - tip[:2], seg) / seg_len2, 0.0, 1.0))
                    closest = tip[:2] + t_proj * seg
                    d_seg = float(np.linalg.norm(oxy - closest))
                    if d_seg < margin and min(tip[2], g[2]) < oh + 0.055:
                        g[2] = max(g[2], min(oh + 0.08, 0.22))
        return g

    def _ik_step(self, goal_tip, pitch, grip_cmd, stage_name,
                 gain_p=0.55, gain_o=0.55, max_dq=0.05, int_err=None):
        g = self._apply_obs_avoid(goal_tip, stage_name)
        if int_err is not None:
            g = g + int_err
        dq = E.ik_dq(g, pitch, gain_p=gain_p, gain_o=gain_o, max_dq=max_dq)
        q5 = float(E.DATA.qpos[5])
        if grip_cmd == "open":
            dq[5] = np.clip(E.GRIP_OPEN - q5, -0.08, 0.08)
        elif grip_cmd == "hold":
            dq[5] = -0.03 if q5 > E.GRIP_CLOSE else 0.0
        elif isinstance(grip_cmd, (int, float)):
            dq[5] = float(grip_cmd) if q5 > E.GRIP_CLOSE else 0.0
        self.current_skill = "grasp_ground"
        self.current_stage = stage_name
        if self.step_count % 2 == 0:
            self._vision_update()
        self._execute(dq, stage_name)
        return float(np.linalg.norm(np.asarray(goal_tip, float) - E.tip_pos()))

    # -------------------------------------------------- RL 观测与决策
    def _cl_obs(self, phase_id, est_cube, end_pose, pitch_nom):
        tip = E.tip_pos()
        q = E.DATA.qpos[:6]
        ep = np.asarray(end_pose["pos"], dtype=float)
        c = np.asarray(est_cube, dtype=float)
        r = float(np.linalg.norm(c[:2]))
        th = float(np.arctan2(c[1], c[0]))
        min_obs_d = 0.5
        for o in self.obs_map:
            min_obs_d = min(min_obs_d, float(np.linalg.norm(tip[:2] - o["xy"])))
        phase_oh = np.zeros(4, dtype=float)
        phase_oh[phase_id] = 1.0
        return np.concatenate([
            [r - 0.28, np.sin(th), np.cos(th), c[2] - 0.018],
            tip - c,
            ep - c,
            [np.radians(end_pose["pitch_deg"]) - 1.0,
             pitch_nom - E.GRASP_PITCH,
             float(q[5]),
             min_obs_d,
             len(self.obs_map) / 3.0,
             1.0 if self.dr is not None else 0.0],
            phase_oh,
        ])

    def _query_rl(self, phase_id, est_cube, end_pose, pitch_nom):
        obs = self._cl_obs(phase_id, est_cube, end_pose, pitch_nom)
        if self.cl_policy is None:
            delta = np.zeros(GROUND_CL_ACT_DIM, dtype=float)
            item = {"obs": obs, "u": None, "logp": None,
                    "val": 0.0, "delta": delta, "phase": phase_id,
                    "step_rew": 0.0, "col_start": int(self.collision_steps)}
            self._rl_traj.append(item)
            return delta, item
        delta, u, logp, val = self.cl_policy.act(
            obs, rng=self.cl_rng, deterministic=self.cl_deterministic)
        item = {"obs": obs, "u": u, "logp": logp,
                "val": val, "delta": delta, "phase": phase_id,
                "step_rew": 0.0, "col_start": int(self.collision_steps)}
        self._rl_traj.append(item)
        return delta, item

    # -------------------------------------------------- 搜索观测
    def search_observe(self, timeout_steps=75, air=False):
        t0, tw = self.step_count, time.time()
        self.obs_map = []
        samples = []
        err = 9.9
        for t in range(1, timeout_steps + 1):
            err = self._ik_step(V.SEARCH_GOAL, E.GRASP_PITCH, "open",
                                "search", gain_p=0.55, max_dq=0.06)
            if self.cube_est is not None:
                p = self._proj(self.cube_est)
                if p is not None and err < 0.06:
                    samples.append(p)
            if err < 0.025 and t > 28 and len(samples) >= 4:
                break
        self._vision_update()
        if self.cube_est is not None:
            p = self._proj(self.cube_est)
            if p is not None:
                samples.append(p)
        if samples:
            self.cube_est = np.median(np.array(samples[-8:]), axis=0)
        visible = self.cube_est is not None
        return self._result(
            "search_observe", "success" if visible else "failed", t0, tw,
            search_err_m=err, cube_visible=bool(visible))

    # -------------------------------------------------- 全闭环地面抓取
    def grasp_ground(self, target=None, end_pose=None, timeout_steps=720):
        end_pose = end_pose or G.carry_ready_end_pose(self._cube()[:2])
        t0, tw = self.step_count, time.time()
        self._rl_traj = []

        est_cube = self._proj(self._cube())
        if est_cube is None:
            est_cube = np.array([0.28, 0.0, TABLE_CUBE_Z], dtype=float)

        max_attempts = 2
        holding_est = False
        grasp_pitch = adaptive_ground_pitch(est_cube[:2])

        for attempt in range(max_attempts):
            if self.step_count - t0 >= timeout_steps - 160:
                break
            grasp_pitch = adaptive_ground_pitch(est_cube[:2])
            safe_z = self._safe_z()

            # ---- Phase 1: 高空安全过渡 + 悬停闭环视觉精对准 ----
            hover_goal = E.grasp_tip(est_cube, grasp_pitch) + np.array([0.0, 0.0, 0.105])
            far_buf = []
            for t in range(105):
                if self.step_count - t0 >= timeout_steps - 170:
                    break
                tip = E.tip_pos()
                horiz = float(np.linalg.norm(tip[:2] - hover_goal[:2]))
                g = hover_goal.copy()
                if horiz > 0.055:
                    g[2] = max(g[2], safe_z)
                self._ik_step(g, grasp_pitch, "open", "hover",
                              gain_p=0.55, max_dq=0.055)
                if self.cube_est is not None and horiz < 0.10:
                    p = self._proj(self.cube_est)
                    if p is not None:
                        d_p = float(np.linalg.norm(p[:2] - est_cube[:2]))
                        if d_p < 0.075:
                            est_cube = 0.72 * est_cube + 0.28 * p
                            far_buf.clear()
                        elif d_p < 0.16:
                            far_buf.append(p)
                            if len(far_buf) >= 3 and np.max(np.linalg.norm(
                                    np.array(far_buf) - far_buf[-1], axis=1)) < 0.03:
                                est_cube = np.median(np.array(far_buf), axis=0)
                                far_buf.clear()
                        grasp_pitch = adaptive_ground_pitch(est_cube[:2])
                        hover_goal = E.grasp_tip(est_cube, grasp_pitch) + np.array([0.0, 0.0, 0.105])
                if np.linalg.norm(hover_goal - tip) < 0.015 and t >= 12:
                    break

            # 悬停多帧驻留视觉融合 + RL 节点 0 (hover_refine)
            samps = []
            for _ in range(10):
                self._ik_step(hover_goal, grasp_pitch, "open", "hover_refine",
                              gain_p=0.45, max_dq=0.025)
                self._vision_update()
                if self.cube_est is not None:
                    p = self._proj(self.cube_est)
                    if p is not None and np.linalg.norm(p[:2] - est_cube[:2]) < 0.065:
                        samps.append(p)
            if len(samps) >= 3:
                est_cube = np.median(np.array(samps), axis=0)
            grasp_pitch = adaptive_ground_pitch(est_cube[:2])
            # v0.95: 悬停姿态收敛门控——俯仰未到位不下探（否则浅俯仰下探时固定颚压住方块顶面卡死）
            for _ in range(HOVER_SETTLE_MAX):
                if G.pitch_of_gripper() >= np.degrees(grasp_pitch) - 4.0:
                    break
                hover_goal = E.grasp_tip(est_cube, grasp_pitch) + np.array([0.0, 0.0, 0.105])
                self._ik_step(hover_goal, grasp_pitch, "open", "hover_refine",
                              gain_p=0.40, gain_o=HOVER_GAIN_O, max_dq=0.035)

            d_hover, item_h = self._query_rl(0, est_cube, end_pose, grasp_pitch)
            target_cube = est_cube + np.array([d_hover[0], d_hover[1], d_hover[2]])
            target_cube[2] = float(np.clip(target_cube[2], 0.008, 0.032))
            pitch_cmd = float(np.clip(grasp_pitch + d_hover[3],
                                      np.radians(48.0), np.radians(78.0)))

            # ---- Phase 2: 闭环视觉伺服下探 ----
            desc_int = np.zeros(3, dtype=float)
            d_desc, item_d = self._query_rl(1, target_cube, end_pose, pitch_cmd)
            for t in range(100):
                if self.step_count - t0 >= timeout_steps - 150:
                    break
                tip = E.tip_pos()
                if tip[2] > 0.075 and self.cube_est is not None:
                    p = self._proj(self.cube_est)
                    if p is not None and np.linalg.norm(p[:2] - est_cube[:2]) < 0.04:
                        est_cube[:2] = 0.85 * est_cube[:2] + 0.15 * p[:2]
                        target_cube[:2] = est_cube[:2] + d_hover[:2]
                cur_cube = target_cube + np.array([d_desc[0], d_desc[1], d_desc[2]])
                cur_cube[2] = float(np.clip(cur_cube[2], 0.008, 0.032))
                cur_pitch = float(np.clip(pitch_cmd + d_desc[3],
                                          np.radians(48.0), np.radians(78.0)))
                goal_tip = E.grasp_tip(cur_cube, cur_pitch)
                final_goal = goal_tip.copy()
                if STAGED_DESCENT:
                    # v0.95: 分段下探——目标 z 每步最多比当前低 STAGED_DZ，保持姿态不翻分支
                    goal_tip = goal_tip.copy()
                    goal_tip[2] = max(goal_tip[2], tip[2] - STAGED_DZ)
                desc_int = np.clip(desc_int + 0.03 * (goal_tip - tip), -0.012, 0.012)
                st_name = "descend_low" if tip[2] < 0.075 else "descend"
                err = self._ik_step(goal_tip, cur_pitch, "open", st_name,
                                    gain_p=0.50, max_dq=0.038, int_err=desc_int)
                # v0.95 fix: 终止判据必须对最终抓取目标，而非分段下探的中间路点
                # （否则中间路点距当前 tip 仅 ~STAGED_DZ，err<8mm 会在半空提前结束下探）
                err_final = float(np.linalg.norm(final_goal - E.tip_pos()))
                if err_final < 0.008 and t >= 12:
                    break
            col_d = int(self.collision_steps) - item_d["col_start"]
            item_h["step_rew"] = -0.008 * min(col_d, 15)
            item_d["step_rew"] = -0.008 * min(col_d, 15)

            # ---- Phase 3: 闭环接触检测夹爪闭合 ----
            d_close, item_c = self._query_rl(2, target_cube, end_pose, pitch_cmd)
            close_cube = target_cube + np.array([d_close[0], d_close[1], d_close[2]])
            close_cube[2] = float(np.clip(close_cube[2], 0.008, 0.032))
            close_goal = E.grasp_tip(close_cube, pitch_cmd)
            close_rate = float(np.clip(0.024 + 0.08 * d_close[3], 0.015, 0.038))
            prev_q5 = float(E.DATA.qpos[5])
            stable_steps = 0
            empty_detected = False
            for t in range(65):
                self._ik_step(close_goal, pitch_cmd, -close_rate, "close",
                              gain_p=0.35, max_dq=0.018, int_err=desc_int * 0.5)
                q5 = float(E.DATA.qpos[5])
                if q5 <= E.GRIP_CLOSE + 0.010 and t >= 30:
                    empty_detected = True
                    break
                if abs(q5 - prev_q5) < 0.0018 and t >= 20 and q5 > E.GRIP_CLOSE + 0.016:
                    stable_steps += 1
                    if stable_steps >= 14:
                        break
                else:
                    stable_steps = 0
                prev_q5 = q5

            if empty_detected:
                item_c["step_rew"] = -0.25
                for _ in range(28):
                    self._ik_step(hover_goal + np.array([0, 0, 0.03]),
                                  E.GRASP_PITCH, "open", "retry_up",
                                  gain_p=0.55, max_dq=0.055)
                self._vision_update()
                if self.cube_est is not None:
                    p = self._proj(self.cube_est)
                    if p is not None:
                        est_cube = p
                continue

            # ---- Phase 4: 闭环竖直抬起 + 实时滑脱监测 ----
            lift_goal = close_goal.copy()
            lift_goal[2] = max(lift_goal[2] + 0.12, safe_z)
            slip_steps = 0
            slipped = False
            for t in range(85):
                err = self._ik_step(lift_goal, pitch_cmd, "hold", "lift",
                                    gain_p=0.42, max_dq=0.028)
                if float(E.DATA.qpos[5]) < E.GRIP_CLOSE + 0.008:
                    slip_steps += 1
                    if slip_steps >= 10 and t >= 12:
                        slipped = True
                        break
                else:
                    slip_steps = 0
                if (E.tip_pos()[2] >= lift_goal[2] - 0.020 and t >= 15) or err < 0.018:
                    break

            if slipped:
                item_c["step_rew"] = -0.25
                for _ in range(26):
                    self._ik_step(hover_goal + np.array([0, 0, 0.03]),
                                  E.GRASP_PITCH, "open", "retry_up",
                                  gain_p=0.55, max_dq=0.055)
                self._vision_update()
                if self.cube_est is not None:
                    p = self._proj(self.cube_est)
                    if p is not None:
                        est_cube = p
                continue

            # 训练期中段稀疏成型（仅写入 reward，绝不进入 obs）
            lifted_ok = bool(E.cube_pos()[2] > 0.055)
            col_c = int(self.collision_steps) - item_c["col_start"]
            item_c["step_rew"] = (0.35 if lifted_ok else -0.2) - 0.008 * min(col_c, 15)
            holding_est = bool(E.DATA.qpos[5] > E.GRIP_CLOSE + 0.008)
            if holding_est:
                break

        # ---- Phase 5: 避障平稳两段搬运 + 积分闭环末端精对准 ----
        if holding_est:
            end_pos = np.asarray(end_pose["pos"], dtype=float)
            end_pitch = float(np.radians(end_pose["pitch_deg"]))
            d_end, item_e = self._query_rl(3, est_cube, end_pose, end_pitch)
            cmd_pos = end_pos + np.array([d_end[0], d_end[1], d_end[2]])
            cmd_pitch = float(np.clip(end_pitch + d_end[3],
                                      np.radians(24.0), np.radians(82.0)))
            final_tip = E.grasp_tip(cmd_pos, cmd_pitch)
            safe_z = self._safe_z()

            # 段 5a：高空避障平稳直达（低速防甩脱，防肘腕翻转）
            high_tip = final_tip.copy()
            high_tip[2] = max(final_tip[2], safe_z)
            for t in range(95):
                if self.step_count - t0 >= timeout_steps - 80:
                    break
                tip = E.tip_pos()
                if np.linalg.norm(tip[:2] - final_tip[:2]) < 0.055:
                    break
                self._ik_step(high_tip, cmd_pitch, "hold", "move_end",
                              gain_p=0.45, gain_o=0.52, max_dq=0.032)

            # 段 5b：直接闭环伺服到 final_tip + 座位中心积分精对准
            end_int = np.zeros(3, dtype=float)
            for t in range(110):
                if self.step_count - t0 >= timeout_steps:
                    break
                tip = E.tip_pos()
                R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                seat_pos = tip + R @ E.GRASP_LOCAL
                seat_err = cmd_pos - seat_pos
                goal_t = final_tip + np.clip(seat_err - (final_tip - tip), -0.025, 0.025)
                if np.linalg.norm(final_tip - tip) < 0.06:
                    end_int = np.clip(end_int + 0.05 * (goal_t - tip), -0.022, 0.022)
                self._ik_step(goal_t, cmd_pitch, "hold", "fine_align",
                              gain_p=0.48, gain_o=0.55, max_dq=0.030,
                              int_err=end_int)
                if float(np.linalg.norm(seat_err)) < 0.005 and t >= 15:
                    break

        # 严格按原始 end_pose 口径汇报（与 v0.8 完全一致，零投机）
        self._vision_update()
        cube_true = E.cube_pos()
        end_err_true_m = float(np.linalg.norm(
            cube_true - np.asarray(end_pose["pos"], dtype=float)))
        holding_true = bool(cube_true[2] > 0.055)
        ok = holding_true and end_err_true_m < 0.06
        r = self._result(
            "grasp_ground", "success" if ok else "failed", t0, tw,
            reason=None if ok else ("empty_grasp" if not holding_true else "end_miss"),
            end_err_true_m=end_err_true_m,
            holding_true=holding_true,
            holding=bool(E.DATA.qpos[5] > E.GRIP_CLOSE + 0.008),
            pitch_deg=G.pitch_of_gripper(),
        )
        return r
