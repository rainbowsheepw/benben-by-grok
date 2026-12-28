"""笨笨 v1.0 hold（第三只手）DR 夹爪偏置补偿闭环 + 宽幅多步深度残差 Actor-Critic PPO。

相对 v0.7.2 hold 的升级（控制器只用本体感知 q/dq、夹爪 q5 与指令差、腕部相机图像估计、
大脑给出的名义递板位姿/尺寸；不读仿真真值物体位姿）：
1. 视觉+本体板边对准：预备位用 v3 腕部相机模型渲染（与既有视觉管线同源的合成图像），
   绿色 PCB 掩膜凸包 -> 已知板尺寸 + 名义板姿态先验的 PnP 平移拟合，得到板中心在
   gripperframe 的估计；与期望插入位姿比较得到 (dx, dy, dz) 偏差，多帧中值 + 一致性门控，
   有界修正插入目标（修正法向偏置与横向偏置，板边插入更深更居中）。
2. 接触/卡滞感知夹紧：慢闭合过程中用 q5 跟踪指令的滞后（位置伺服力矩 ~ kp*(q_des-q5)）
   与 q5 速度停滞检测活动垫接触板面，记录接触角；预紧量按接触角自适应
   （目标 = 接触角 - 预紧），并保留力限（q_des 不低于 q5-3mrad）防挤出薄板。
   本体判据：闭合后 q5 若低于接触角过多（空夹）-> 张爪、视觉重对准、重试一次。
3. 柔顺示教 + 自动重锁：示教段速度阻尼（限制关节速度、低增益跟随人手目标），
   人手停止（关节速度连续低于阈值）自动判定松手并锁定当前关节角；支持再次掰动重锁。
4. 扰动抑制闭环：锁定段 PI-D 关节保持（积分消除持续外力稳态偏差，微分阻尼），
   夹爪防滑：监测 q5 相对锁定时的变化与 q5 速度，滑移迹象时小步加深预紧（有上限）。
5. 残差 PPO：在 align / clamp / lock 三个决策点输出有界残差
   （对准修正比例、预紧量、锁定刚度/积分增益、防滑加深量）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v072.xml")
import itertools
import time

import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares

import expert_grasp as E
import env_v05 as V
import skills_v072 as S2
import wrist_camera_v3 as W3

HOLD_OBS_DIM = 48
HOLD_ACT_DIM = 8
# v1.0 residual: [dx, dy, dz (gripperframe insertion offsets, m), dpitch (rad),
#                 preload_delta (rad), hold_squeeze_deepen (rad), lock_gain_delta, slip_deepen (rad)]
# XYZ/pitch/jaw authority ~3-4x the v0.9 residual authority (v0.9: align gain 0.5 on <=8mm
# vision correction, preload 1.5mrad, lock gain 0.25, slip deepen 1.5mrad).
HOLD_BOUNDS = np.array([0.012, 0.010, 0.008, 0.10, 0.005, 0.005, 0.6, 0.005], dtype=float)
PRELOAD_V10 = 0.0035       # baseline preload (v0.9: GRIP_PRELOAD_RAD = 0.002)
GRIP_FORCE_MARGIN = 0.016  # max q_des lead below measured q5 (force cap), covers DR bias +-0.01
IMG = W3.IMG
BOARD_RGB = np.array([0.05, 0.45, 0.25])
EXTRA_INSERT_M = 0.002   # 名义插入 15mm -> 17mm（垫覆盖 18mm），加深板边咬合
VISION_MAX_DELTA_M = 0.012  # 视觉估计偏差超过此值视为不可信（板在图像中只剩细条）


# ------------------------------------------------------------------ vision
def render_board_image(rng, noise=True):
    """v3 腕部相机合成图像（板=PCB 绿，夹爪遮挡），与 wrist_camera_v3 渲染同源。"""
    cam, Rc = W3.camera_pose_v3()
    hs = E.MODEL.geom_size[E.MODEL.geom("cube_geom").id]
    bc = E.cube_pos()
    Rb = E.DATA.xmat[E.MODEL.body("cube").id].reshape(3, 3)
    n = 48
    pts = []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for s in (-1, 1):
            u = rng.uniform(-1, 1, n * n)
            v = rng.uniform(-1, 1, n * n)
            loc = np.zeros((n * n, 3))
            loc[:, ax] = s * hs[ax]
            loc[:, o[0]] = u * hs[o[0]]
            loc[:, o[1]] = v * hs[o[1]]
            pts.append(loc @ Rb.T + bc)
    groups = [(np.vstack(pts), "board"), (W3._arm_points(rng), "arm")]
    img = np.tile(np.array([0.55, 0.60, 0.66]), (IMG, IMG, 1))
    depth = np.full((IMG, IMG), 1e9)
    light = rng.uniform(0.85, 1.08) if noise else 1.0
    for p, name in groups:
        pc = (p - cam) @ Rc
        pc = pc[pc[:, 0] > 0.02]
        if len(pc) == 0:
            continue
        u = np.round(IMG / 2 + W3.F_PX * pc[:, 1] / pc[:, 0]).astype(int)
        v = np.round(IMG / 2 + W3.F_PX * pc[:, 2] / pc[:, 0]).astype(int)
        inb = (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
        u, v, dep = u[inb], v[inb], pc[inb, 0]
        col = BOARD_RGB * light if name == "board" else np.array([0.12, 0.12, 0.12])
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu, vv = np.clip(u + du, 0, IMG - 1), np.clip(v + dv, 0, IMG - 1)
                closer = dep < depth[vv, uu]
                idx = np.where(closer)[0]
                img[vv[idx], uu[idx]] = col
                depth[vv[idx], uu[idx]] = dep[idx]
    if noise:
        img = img + rng.normal(0, 0.02, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _project(Xc):
    return np.column_stack([IMG / 2 + W3.F_PX * Xc[:, 0] / Xc[:, 2],
                            IMG / 2 + W3.F_PX * Xc[:, 1] / Xc[:, 2]])


def board_quad(img):
    m = np.linalg.norm(img.astype(float) - BOARD_RGB * 255, axis=2) < 60
    ys, xs = np.nonzero(m)
    if len(xs) < 12:
        return None, int(len(xs))
    P = np.column_stack([xs, ys]).astype(float)
    try:
        H = P[ConvexHull(P).vertices]
    except Exception:
        return None, int(len(xs))
    if len(H) < 4:
        return None, int(len(xs))
    idx = range(len(H))
    if len(H) > 16:
        idx = sorted(set(np.linspace(0, len(H) - 1, 16).astype(int).tolist()))
    best, ba = None, -1
    for comb in itertools.combinations(idx, 4):
        Q = H[list(comb)]
        area = 0.5 * abs(np.dot(Q[:, 0], np.roll(Q[:, 1], 1)) - np.dot(Q[:, 1], np.roll(Q[:, 0], 1)))
        if area > ba:
            ba, best = area, Q
    cen = best.mean(0)
    ang = np.arctan2(best[:, 1] - cen[1], best[:, 0] - cen[0])
    return best[np.argsort(ang)], int(len(xs))


def estimate_board_center_world(img, size_mm, R_board_nominal_world):
    """已知尺寸 + 名义姿态先验，拟合板中心世界坐标。返回 (center, reproj_err_px, npix)。"""
    corners, npix = board_quad(img)
    if corners is None:
        return None, 99.0, npix
    long_mm, short_mm, thick_mm = size_mm
    a, b, t = short_mm / 2000.0, long_mm / 2000.0, thick_mm / 2000.0
    cam, Rc = W3.camera_pose_v3()
    R_cv_w = np.column_stack([Rc[:, 1], Rc[:, 2], Rc[:, 0]])  # cv(x右,y下,z前) -> world
    R_bc = R_cv_w.T @ R_board_nominal_world
    best = None
    cen = corners.mean(0)
    span = max(np.linalg.norm(corners - cen, axis=1).mean(), 1.0)
    z0 = W3.F_PX * max(a, b) * 1.4 / span
    t_init = np.array([(cen[0] - IMG / 2) / W3.F_PX * z0, (cen[1] - IMG / 2) / W3.F_PX * z0, z0])
    for sz in (t, -t):
        face = np.array([[-a, -b, sz], [a, -b, sz], [a, b, sz], [-a, b, sz]])
        for k in range(4):
            for rev in (False, True):
                o = np.roll(face, -k, axis=0)
                if rev:
                    o = o[::-1]
                oc = o @ R_bc.T

                def f(tv):
                    Xc = oc + tv
                    if np.any(Xc[:, 2] < 0.01):
                        return np.ones(8) * 100
                    return (_project(Xc) - corners).ravel()
                try:
                    sol = least_squares(f, t_init)
                except Exception:
                    continue
                err = float(np.sqrt(np.mean(sol.fun ** 2)))
                if best is None or err < best[0]:
                    best = (err, sol.x)
    if best is None:
        return None, 99.0, npix
    return cam + R_cv_w @ best[1], best[0], npix


# ------------------------------------------------------------ deterministic search
def deterministic_search_observe(self, timeout_steps=75, air=False):
    """v0.7.1 搜索模型权重文件在本机缺失；用 IK 伺服到同一观测位 SEARCH_GOAL 代替。
    所有对比方法（v0.7.2 基线 / v0.9 零残差 / v0.9 RL）共用此替代。"""
    t0, tw = self.step_count, time.time()
    for t in range(timeout_steps):
        dq = E.ik_dq(V.SEARCH_GOAL, np.radians(60), gain_p=0.5, max_dq=0.05)
        dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
        self._execute(dq, "search")
        if np.linalg.norm(V.SEARCH_GOAL - E.tip_pos()) < 0.02 and t > 30:
            break
    return self._result("search_observe", "success", t0, tw)


# ============================================================ Actor-Critic PPO
class HoldActorCriticPPOV09:
    def __init__(self, obs_dim=HOLD_OBS_DIM, act_dim=HOLD_ACT_DIM, bounds=HOLD_BOUNDS,
                 hidden=48, sigma0=0.35, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, hidden
        self.bounds = np.asarray(bounds, float)
        self.W1 = rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = np.zeros((hidden, act_dim))
        self.b3 = np.zeros(act_dim)
        self.logstd = np.full(act_dim, np.log(sigma0))
        self.VW1 = rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, hidden))
        self.Vb1 = np.zeros(hidden)
        self.VW2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden))
        self.Vb2 = np.zeros(hidden)
        self.VW3 = np.zeros((hidden, 1))
        self.Vb3 = np.zeros(1)
        self.obs_mean = np.zeros(obs_dim)
        self.obs_std = np.ones(obs_dim)
        self.m = {}
        self.v = {}
        self.t_adam = 0

    KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "logstd", "VW1", "Vb1", "VW2", "Vb2",
            "VW3", "Vb3", "obs_mean", "obs_std", "bounds")

    def params(self):
        return {k: np.asarray(getattr(self, k)).copy() for k in self.KEYS}

    def load(self, d):
        for k in self.KEYS:
            setattr(self, k, np.asarray(d[k], float).copy())
        return self

    def save(self, path):
        np.savez(path, **self.params())

    @classmethod
    def from_file(cls, path):
        d = np.load(path)
        p = cls(obs_dim=d["W1"].shape[0], act_dim=d["W3"].shape[1], bounds=d["bounds"],
                hidden=d["W1"].shape[1])
        return p.load(d)

    def update_obs_stats(self, obs):
        obs = np.asarray(obs, float)
        if len(obs) < 2:
            return
        self.obs_mean = 0.7 * self.obs_mean + 0.3 * obs.mean(0)
        self.obs_std = 0.7 * self.obs_std + 0.3 * np.maximum(obs.std(0), 1e-3)

    def _norm(self, o):
        return np.clip((np.asarray(o, float) - self.obs_mean) / self.obs_std, -8, 8)

    def _actor(self, X):
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3), h1, h2

    def value(self, obs):
        X = np.atleast_2d(self._norm(obs))
        h1 = np.tanh(X @ self.VW1 + self.Vb1)
        h2 = np.tanh(h1 @ self.VW2 + self.Vb2)
        return (h2 @ self.VW3 + self.Vb3).ravel()

    def act(self, obs, rng=None, deterministic=False):
        mu, _, _ = self._actor(self._norm(obs)[None])
        mu = mu[0]
        if deterministic:
            u = mu
        else:
            rng = rng or np.random.default_rng()
            u = mu + np.exp(self.logstd) * rng.normal(size=self.act_dim)
        u = np.clip(u, -1.5, 1.5)
        return u * self.bounds, u

    def logp(self, obs, u):
        mu, _, _ = self._actor(self._norm(obs))
        std = np.exp(self.logstd)
        return -0.5 * np.sum(((u - mu) / std) ** 2 + 2 * self.logstd + np.log(2 * np.pi), axis=1)

    def _adam(self, grads, lr):
        self.t_adam += 1
        for k, g in grads.items():
            m = self.m.get(k, np.zeros_like(g))
            v = self.v.get(k, np.zeros_like(g))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            self.m[k], self.v[k] = m, v
            mh = m / (1 - 0.9 ** self.t_adam)
            vh = v / (1 - 0.999 ** self.t_adam)
            setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8))

    def update(self, obs, u, adv, ret, old_logp, epochs=6, lr=3e-3, clip=0.2, vlr=5e-3,
               anchor=None, beta_kl=0.0):
        obs = np.asarray(obs, float)
        u = np.asarray(u, float)
        adv = np.asarray(adv, float)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        ret = np.asarray(ret, float)
        X = self._norm(obs)
        std = np.exp(self.logstd)
        for _ in range(epochs):
            mu, h1, h2 = self._actor(X)
            logp = -0.5 * np.sum(((u - mu) / std) ** 2 + 2 * self.logstd + np.log(2 * np.pi), axis=1)
            ratio = np.exp(np.clip(logp - old_logp, -10, 10))
            unclipped = ((adv >= 0) & (ratio < 1 + clip)) | ((adv < 0) & (ratio > 1 - clip))
            coef = np.where(unclipped, adv * ratio, 0.0) / len(adv)
            dpre = coef[:, None] * (u - mu) / std ** 2 * (1 - mu ** 2)
            g = {"W3": h2.T @ dpre, "b3": dpre.sum(0)}
            dh2 = dpre @ self.W3.T * (1 - h2 ** 2)
            g["W2"] = h1.T @ dh2
            g["b2"] = dh2.sum(0)
            dh1 = dh2 @ self.W2.T * (1 - h1 ** 2)
            g["W1"] = X.T @ dh1
            g["b1"] = dh1.sum(0)
            dlogstd = -(coef[:, None] * (((u - mu) / std) ** 2 - 1)).sum(0)
            g["logstd"] = -dlogstd * 0.3
            if anchor is not None and beta_kl > 0:
                # KL 锚：把均值拉向零残差（anchor=0）
                g["W3"] = g["W3"] + beta_kl * h2.T @ (mu * (1 - mu ** 2)) / len(adv)
                g["b3"] = g["b3"] + beta_kl * (mu * (1 - mu ** 2)).mean(0)
            self._adam({k: -val if k != "logstd" else val for k, val in g.items()}, lr)
            # critic
            c1 = np.tanh(X @ self.VW1 + self.Vb1)
            c2 = np.tanh(c1 @ self.VW2 + self.Vb2)
            val = (c2 @ self.VW3 + self.Vb3).ravel()
            dv = (val - ret) / len(ret)
            gv = {"VW3": c2.T @ dv[:, None], "Vb3": dv.sum()[None]}
            dc2 = dv[:, None] @ self.VW3.T * (1 - c2 ** 2)
            gv["VW2"] = c1.T @ dc2
            gv["Vb2"] = dc2.sum(0)
            dc1 = dc2 @ self.VW2.T * (1 - c1 ** 2)
            gv["VW1"] = X.T @ dc1
            gv["Vb1"] = dc1.sum(0)
            self._adam(gv, vlr)


# ============================================================ controller
class HoldV09(S2.CerebellumV072):
    """v0.9 第三只手闭环控制器。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.policy = None
        self.zero_residual = True
        self.policy_rng = np.random.default_rng(0)
        self.deterministic = True
        self.rl_log = []
        self.vision_rng = np.random.default_rng(123)
        self.use_vision = True
        self.last_vision = None
        self.q5_contact_meas = None
        self.clamp_ref_q5 = None
        self.allow_retry = False

    search_observe = deterministic_search_observe

    # ---------------------------------------------------------- RL hooks
    def _rl(self, phase, obs):
        if self.policy is None or self.zero_residual:
            a = np.zeros(HOLD_ACT_DIM)
            u = np.zeros(HOLD_ACT_DIM)
        else:
            a, u = self.policy.act(obs, self.policy_rng, self.deterministic)
        self.rl_log.append({"phase": phase, "obs": np.asarray(obs, float).tolist(),
                            "u": np.asarray(u, float).tolist()})
        return a

    def _phase_obs(self, phase, extra):
        q = E.DATA.qpos[:6]
        o = np.zeros(HOLD_OBS_DIM)
        o[0:3] = np.eye(3)[phase]
        o[3:8] = q[:5]
        o[8] = q[5]
        o[9] = self.q_des[5] - q[5]
        o[10] = E.DATA.qvel[5]
        vis = self.last_vision
        if vis is not None:
            o[11:14] = np.clip(np.asarray(vis["delta_m"]) / 0.005, -3, 3)
            o[14] = min(vis["err_px"], 5.0) / 5.0
            o[15] = 1.0
        o[16:] = extra[:2]
        return o

    # ---------------------------------------------------------- vision alignment
    def vision_board_local(self, spec, frames=3):
        ests = []
        R_nom = S2.board_frame(spec["center"], spec["pitch_deg"])
        errs = []
        for _ in range(frames):
            img = render_board_image(self.vision_rng)
            c, err, npix = estimate_board_center_world(img, spec["size_mm"], R_nom)
            if c is None or err > 3.0:
                continue
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            ests.append(R.T @ (c - E.tip_pos()))
            errs.append(err)
        if not ests:
            return None
        return np.median(np.array(ests), axis=0), float(np.median(errs)), len(ests)

    # ---------------------------------------------------------- board grasp
    def grasp_board_air(self, spec, presenter=None, rng=None, timeout_steps=620):
        t0, tw = self.step_count, time.time()
        long_mm, short_mm, thick_mm = spec["size_mm"]
        S2.set_board_mode(long_mm, short_mm, thick_mm)
        self.board_mode = True
        self.board_spec = spec
        self.presenter = presenter
        center = np.asarray(spec["center"], float)
        pitch_deg = spec["pitch_deg"]
        R = S2.board_frame(center, pitch_deg)
        local = self.board_expected_local(spec)
        clearance = spec.get("clearance_mm", 0.8) / 1000.0
        local_adv = local + np.array([-EXTRA_INSERT_M, 0, clearance])
        tip_goal = center - R @ local_adv
        radial = center[:2] / max(np.linalg.norm(center[:2]), 1e-6)
        pre_goal = tip_goal - np.array([radial[0] * 0.07, radial[1] * 0.07, -0.02])
        q_contact_nom = S2.q5_for_thickness(thick_mm)
        q_open = 0.45

        self.search_observe()
        q_pre, _ = self.solve_q_for_tip(pre_goal, pitch_deg)
        self.drive_q(q_pre, q_open, 90, "board_approach")

        # --- 视觉对准（预备位，板完整可见）
        corr = np.zeros(3)
        vis_info = {"used": False}
        if self.use_vision:
            est = self.vision_board_local(spec, frames=3)
            if est is not None:
                loc_est, err, nfr = est
                Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                nom_local = Rg.T @ (center - E.tip_pos()) + local_adv - Rg.T @ (center - tip_goal)
                delta = loc_est - nom_local   # 板相对名义位姿的偏差（gripperframe，当前预备位）
                if np.linalg.norm(delta) > VISION_MAX_DELTA_M or nfr < 2:
                    delta = np.zeros(3)
                self.last_vision = {"delta_m": delta, "err_px": err}
                a = self._rl(0, self._phase_obs(0, [thick_mm / 3.2, short_mm / 100.0]))
                gain = float(np.clip(0.85 + a[0], 0.0, 1.2))
                corr = np.clip(gain * delta, -0.008, 0.008)
                # 插入深度方向：只允许更深（负 x），避免退出
                corr[0] = min(corr[0], 0.0)
                if nfr < 2:
                    corr *= 0.5
                vis_info = {"used": True, "delta_mm": (delta * 1000).round(2).tolist(),
                            "corr_mm": (corr * 1000).round(2).tolist(), "err_px": err, "frames": nfr}
        tip_goal_c = tip_goal + R @ corr
        q_final, ik_err = self.solve_q_for_tip(tip_goal_c, pitch_deg, q_ref=q_pre)
        retreat_goal = tip_goal_c - R[:, 0] * 0.05 + np.array([0, 0, 0.04])
        q_retreat, _ = self.solve_q_for_tip(retreat_goal, pitch_deg, q_ref=q_final)
        self.drive_q(q_final, q_open, 90, "board_advance", max_dq=0.035)

        retries = 0
        while True:
            res = self._close_and_clamp(spec, q_final, q_contact_nom, clearance)
            holding = res["holding"]
            if holding or retries >= 1 or not self.allow_retry:
                break
            retries += 1
            # 空夹：张爪 -> 退回预备位 -> 重新视觉对准 -> 再插入
            self.drive_q(q_final, q_open, 30, "board_reopen")
            self.drive_q(q_pre, q_open, 60, "board_retry_back")
            if self.use_vision:
                est = self.vision_board_local(spec, frames=3)
                if est is not None:
                    loc_est, err, nfr = est
                    Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                    nom_local = Rg.T @ (center - E.tip_pos()) + local_adv - Rg.T @ (center - tip_goal)
                    delta = loc_est - nom_local
                    if np.linalg.norm(delta) > VISION_MAX_DELTA_M or nfr < 2:
                        delta = np.zeros(3)
                    self.last_vision = {"delta_m": delta, "err_px": err}
                    corr = np.clip(0.85 * delta, -0.008, 0.008)
                    corr[0] = min(corr[0], 0.0)
                    tip_goal_c = tip_goal + R @ corr
                    q_final, ik_err = self.solve_q_for_tip(tip_goal_c, pitch_deg, q_ref=q_pre)
                    retreat_goal = tip_goal_c - R[:, 0] * 0.05 + np.array([0, 0, 0.04])
                    q_retreat, _ = self.solve_q_for_tip(retreat_goal, pitch_deg, q_ref=q_final)
            self.drive_q(q_final, q_open, 80, "board_advance", max_dq=0.035)

        self.drive_q(q_retreat, None, 80, "board_retreat", max_dq=0.04)
        q5 = float(E.DATA.qpos[5])
        qc = self.q5_contact_meas if self.q5_contact_meas is not None else q_contact_nom
        holding = (q_contact_nom - 0.026 < q5 < q_contact_nom + 0.025)
        self.clamp_ref_q5 = q5
        self.presenter = None
        return self._result(
            "grasp_air", "success" if holding else "failed", t0, tw,
            reason=None if holding else "board_empty_grasp",
            object_type="pcb", q5=q5, q_contact=qc, retries=retries,
            vision=vis_info, contact_found=bool(res["contact_found"]))

    def _close_and_clamp(self, spec, q_final, q_contact_nom, clearance):
        thick_mm = spec["size_mm"][2]
        if self.presenter is not None:
            self.presenter.set_compliant()
        # 慢闭合 + 接触检测：q5 速度停滞 或 指令-实际滞后增大
        stall = 0
        prev_q5 = float(E.DATA.qpos[5])
        contact_found = False
        q_floor = q_contact_nom - 0.012
        for t in range(170):
            dq = np.zeros(6)
            dq[:5] = np.clip((q_final - E.DATA.qpos[:5]) * 0.5, -0.02, 0.02)
            dq[5] = -0.004 if self.q_des[5] > max(q_floor, float(E.DATA.qpos[5]) - 0.003) else 0.0
            self.current_skill, self.current_stage = "grasp_air", "board_close"
            self._execute(dq, "board_close")
            q5 = float(E.DATA.qpos[5])
            lag = float(self.q_des[5] - q5)
            if t > 20 and q5 < q_contact_nom + 0.035 and abs(q5 - prev_q5) < 0.0008:
                stall += 1
                if stall > 8:
                    contact_found = True
                    break
            else:
                stall = 0
            if q5 <= q_floor + 0.001:
                break
            prev_q5 = q5
        q5_touch = float(E.DATA.qpos[5])
        reached_floor = q5_touch <= q_floor + 0.0025
        if contact_found:
            self.q5_contact_meas = q5_touch
        elif reached_floor:
            # 闭合到下限仍未停滞：以名义厚度接触角为接触参考
            contact_found = True
            self.q5_contact_meas = max(q_contact_nom, q5_touch)
        else:
            self.q5_contact_meas = q_contact_nom
        a = self._rl(1, self._phase_obs(1, [thick_mm / 3.2, float(contact_found)]))
        preload = float(np.clip(S2.GRIP_PRELOAD_RAD + a[1], 0.0008, 0.004))
        base = q5_touch if contact_found else q_contact_nom
        grip_start = float(self.q_des[5])
        grip_final = base - preload
        for t in range(1, 81):
            if t == 31 and self.presenter is not None:
                self.presenter.release()
            u = min(t / 30.0, 1.0)
            self.grip_ctrl_target = grip_start + u * (grip_final - grip_start)
            dq = np.zeros(6)
            dq[:5] = np.clip((q_final - E.DATA.qpos[:5]) * 0.5, -0.02, 0.02)
            dq[5] = self._grip_dq()
            self.current_skill, self.current_stage = "grasp_air", "board_settle"
            self._execute(dq, "board_settle")
        q5 = float(E.DATA.qpos[5])
        # 本体空夹判据：接触后继续闭合到预紧目标以下很多 => 板不在垫间
        # 空夹时 q5 会继续闭到预紧目标以下；夹到板则停在接触角附近
        holding = q5 > q_contact_nom - preload - 0.006 and q5 < q_contact_nom + 0.030
        return {"holding": bool(holding), "contact_found": bool(contact_found), "q5": q5}

    # ---------------------------------------------------------- hold
    def _grip_hold_dq(self, cube_mode=False):
        if not cube_mode and self.grip_ctrl_target is not None:
            return self._grip_dq()
        return -0.03 if E.DATA.qpos[5] > E.GRIP_CLOSE else 0.0

    def compliant_teach(self, drag_to_q, cube_mode=False, max_steps=260, vel_limit=0.035):
        """速度阻尼柔顺手引导：低增益跟随人手目标并限速；人手停止（关节速度低且
        接近目标持续若干步）自动判定松手 -> 返回。"""
        drag_to_q = np.clip(np.asarray(drag_to_q, float), E.Q_MIN, E.Q_MAX)
        drag_to_q[5] = E.DATA.qpos[5]
        q_start = E.DATA.qpos[:6].copy()
        traj = []
        move_steps = 90
        still = 0
        prev = E.DATA.qpos[:5].copy()
        for t in range(1, max_steps + 1):
            if t <= move_steps:
                u = t / move_steps
                u = u * u * (3 - 2 * u)
                q_goal = (1 - u) * q_start + u * drag_to_q
            else:
                q_goal = drag_to_q
            dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.30, -vel_limit, vel_limit)
            # 速度阻尼：关节速度过大时反向阻尼
            dq[:5] -= 0.004 * np.clip(E.DATA.qvel[:5], -1.0, 1.0)  # 速度阻尼（按控制步长缩放）
            dq[5] = self._grip_hold_dq(cube_mode)
            self._act_dq(dq, "hold_teach", "hold")
            traj.append(E.DATA.qpos[:6].copy())
            speed = float(np.max(np.abs(E.DATA.qpos[:5] - prev)))
            prev = E.DATA.qpos[:5].copy()
            near = float(np.max(np.abs(drag_to_q[:5] - E.DATA.qpos[:5]))) < 0.02
            if t > move_steps and near and speed < 0.0015:
                still += 1
                if still >= 8:
                    break
            else:
                still = 0
        return traj

    def hold(self, drag_to_q=None, stiffness=0.6, hold_steps=120,
             disturb_force=None, disturb_steps=30, disturb_torque=None,
             redrag_to_q=None, disturb_body=None):
        cube_mode = not self.board_mode
        t0, tw = self.step_count, time.time()
        teach_traj = []
        if drag_to_q is not None:
            teach_traj += self.compliant_teach(drag_to_q, cube_mode)
        if redrag_to_q is not None:
            # 再次掰动微调 -> 自动重新锁定
            teach_traj += self.compliant_teach(redrag_to_q, cube_mode)
        q_hold = E.DATA.qpos[:6].copy()
        self.q_hold = q_hold
        if disturb_body is None:
            disturb_body = E.MODEL.body("cube").id if not cube_mode else E.MODEL.body("gripper").id
        a = self._rl(2, self._phase_obs(2, [float(cube_mode), hold_steps / 300.0]))
        kp = float(np.clip(stiffness + a[2], 0.3, 1.0))
        ki = float(np.clip(0.08 + a[3], 0.0, 0.8))
        kd = 0.08
        deepen_max = float(np.clip(0.0015 + a[4], 0.0, 0.003))
        integ = np.zeros(5)
        prev_err = np.zeros(5)
        q5_lock = float(E.DATA.qpos[5])
        grip_target0 = self.grip_ctrl_target
        max_dev = 0.0
        drift = 0.0
        slip_events = 0
        for t in range(hold_steps):
            if disturb_force is not None and hold_steps // 3 <= t < hold_steps // 3 + disturb_steps:
                E.DATA.xfrc_applied[disturb_body, :3] = disturb_force
                if disturb_torque is not None:
                    E.DATA.xfrc_applied[disturb_body, 3:] = disturb_torque
            else:
                E.DATA.xfrc_applied[disturb_body] = 0.0
            err = q_hold[:5] - E.DATA.qpos[:5]
            integ = np.clip(integ + err, -0.05, 0.05)
            derr = err - prev_err
            prev_err = err.copy()
            dq = np.zeros(6)
            dq[:5] = np.clip(kp * err + ki * integ - kd * E.DATA.qvel[:5] * 0.05, -0.07, 0.07)
            # 防滑：板模式 q5 比锁定时更小（板滑出/变薄方向）或速度异常 -> 加深预紧
            if not cube_mode and self.grip_ctrl_target is not None:
                q5 = float(E.DATA.qpos[5])
                if q5 < q5_lock - 0.0015 or abs(float(E.DATA.qvel[5])) > 0.05:
                    slip_events += 1
                    self.grip_ctrl_target = max(self.grip_ctrl_target - 0.0003,
                                                (grip_target0 if grip_target0 is not None else q5_lock) - deepen_max)
            dq[5] = self._grip_hold_dq(cube_mode)
            self._act_dq(dq, "hold_lock", "hold")
            dev = float(np.max(np.abs(E.DATA.qpos[:5] - q_hold[:5])))
            max_dev = max(max_dev, dev)
            if disturb_force is None:
                drift = max(drift, dev)
        E.DATA.xfrc_applied[disturb_body] = 0.0
        for t in range(25):
            err = q_hold[:5] - E.DATA.qpos[:5]
            integ = np.clip(integ + err, -0.05, 0.05)
            dq = np.zeros(6)
            dq[:5] = np.clip(kp * err + ki * integ, -0.07, 0.07)
            dq[5] = self._grip_hold_dq(cube_mode)
            self._act_dq(dq, "hold_lock", "hold")
        recovery_err = float(np.max(np.abs(E.DATA.qpos[:5] - q_hold[:5])))
        ok = recovery_err < 0.03
        return self._result(
            "hold", "success" if ok else "failed", t0, tw,
            q_hold=[float(v) for v in q_hold],
            drift_rad=round(float(drift), 4),
            max_deviation_rad=round(float(max_dev), 4),
            recovery_err_rad=round(recovery_err, 4),
            slip_events=slip_events,
            teach_trajectory_len=len(teach_traj))


# ============================================================ v1.0 deep residual Actor-Critic PPO
class HoldActorCriticPPO:
    """64x64 tanh actor & critic, running observation normalization, Gaussian residual policy.
    Output layer zero-initialized => iteration 0 mean action = zero residual = closed-loop baseline."""

    def __init__(self, obs_dim=HOLD_OBS_DIM, act_dim=HOLD_ACT_DIM, bounds=HOLD_BOUNDS,
                 hidden=64, sigma0=0.30, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, hidden
        self.bounds = np.asarray(bounds, float)
        self.W1 = rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = np.zeros((hidden, act_dim))
        self.b3 = np.zeros(act_dim)
        self.logstd = np.full(act_dim, np.log(sigma0))
        self.VW1 = rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, hidden))
        self.Vb1 = np.zeros(hidden)
        self.VW2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden))
        self.Vb2 = np.zeros(hidden)
        self.VW3 = np.zeros((hidden, 1))
        self.Vb3 = np.zeros(1)
        self.obs_mean = np.zeros(obs_dim)
        self.obs_var = np.ones(obs_dim)
        self.obs_count = 1e-4
        self.m = {}
        self.v = {}
        self.t_adam = 0

    KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "logstd", "VW1", "Vb1", "VW2", "Vb2",
            "VW3", "Vb3", "obs_mean", "obs_var", "obs_count", "bounds")

    def params(self):
        return {k: np.asarray(getattr(self, k)).copy() for k in self.KEYS}

    def load(self, d):
        for k in self.KEYS:
            if k in d:
                setattr(self, k, np.asarray(d[k], float).copy())
        return self

    def save(self, path):
        tmp = str(path) + ".tmp.npz"
        np.savez(tmp, **self.params())
        os.replace(tmp, path)

    @classmethod
    def from_file(cls, path):
        d = np.load(path)
        p = cls(obs_dim=d["W1"].shape[0], act_dim=d["W3"].shape[1], bounds=d["bounds"],
                hidden=d["W1"].shape[1])
        return p.load(d)

    def update_obs_stats(self, obs):
        """Welford-style running mean/variance over all observations seen so far."""
        obs = np.asarray(obs, float)
        if len(obs) == 0:
            return
        b_mean = obs.mean(0)
        b_var = obs.var(0)
        b_n = len(obs)
        delta = b_mean - self.obs_mean
        tot = self.obs_count + b_n
        self.obs_mean = self.obs_mean + delta * b_n / tot
        m_a = self.obs_var * self.obs_count
        m_b = b_var * b_n
        self.obs_var = (m_a + m_b + delta ** 2 * self.obs_count * b_n / tot) / tot
        self.obs_count = tot

    def _norm(self, o):
        std = np.sqrt(np.maximum(self.obs_var, 1e-6))
        return np.clip((np.asarray(o, float) - self.obs_mean) / std, -8, 8)

    def _actor(self, X):
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        return np.tanh(h2 @ self.W3 + self.b3), h1, h2

    def value(self, obs):
        X = np.atleast_2d(self._norm(obs))
        h1 = np.tanh(X @ self.VW1 + self.Vb1)
        h2 = np.tanh(h1 @ self.VW2 + self.Vb2)
        return (h2 @ self.VW3 + self.Vb3).ravel()

    def act(self, obs, rng=None, deterministic=False):
        mu, _, _ = self._actor(self._norm(obs)[None])
        mu = mu[0]
        if deterministic:
            u = mu
        else:
            rng = rng or np.random.default_rng()
            u = mu + np.exp(self.logstd) * rng.normal(size=self.act_dim)
        u = np.clip(u, -1.5, 1.5)
        return u * self.bounds, u

    def logp(self, obs, u):
        mu, _, _ = self._actor(self._norm(obs))
        std = np.exp(self.logstd)
        return -0.5 * np.sum(((u - mu) / std) ** 2 + 2 * self.logstd + np.log(2 * np.pi), axis=1)

    def kl_to(self, obs, old_mu, old_logstd):
        mu, _, _ = self._actor(self._norm(obs))
        std = np.exp(self.logstd)
        ostd = np.exp(old_logstd)
        kl = old_logstd - self.logstd + (ostd ** 2 + (old_mu - mu) ** 2) / (2 * std ** 2) - 0.5
        return float(np.mean(np.sum(kl, axis=1)))

    def mean_action(self, obs):
        mu, _, _ = self._actor(self._norm(obs))
        return mu

    def _adam(self, grads, lr):
        self.t_adam += 1
        for k, g in grads.items():
            m = self.m.get(k, np.zeros_like(g))
            v = self.v.get(k, np.zeros_like(g))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            self.m[k], self.v[k] = m, v
            mh = m / (1 - 0.9 ** self.t_adam)
            vh = v / (1 - 0.999 ** self.t_adam)
            setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8))

    def update(self, obs, u, adv, ret, old_logp, epochs=8, lr=3e-4, clip=0.2, vlr=1e-3,
               ent_coef=0.002, target_kl=0.02, minibatch=256, rng=None):
        """Clipped PPO with entropy bonus, minibatch SGD and KL early-stop guard."""
        obs = np.asarray(obs, float)
        u = np.asarray(u, float)
        adv = np.asarray(adv, float)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        ret = np.asarray(ret, float)
        old_logp = np.asarray(old_logp, float)
        rng = rng or np.random.default_rng(0)
        old_mu = self.mean_action(obs)
        old_logstd = self.logstd.copy()
        n = len(adv)
        info = {"epochs_done": 0, "kl": 0.0, "entropy": float(np.sum(self.logstd + 0.5 * np.log(2 * np.pi * np.e))),
                "clip_frac": 0.0, "early_stop": False}
        mb = min(minibatch, n)
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, mb):
                j = idx[s:s + mb]
                X = self._norm(obs[j])
                uj, advj, retj, lpj = u[j], adv[j], ret[j], old_logp[j]
                std = np.exp(self.logstd)
                mu, h1, h2 = self._actor(X)
                logp = -0.5 * np.sum(((uj - mu) / std) ** 2 + 2 * self.logstd + np.log(2 * np.pi), axis=1)
                ratio = np.exp(np.clip(logp - lpj, -10, 10))
                unclipped = ((advj >= 0) & (ratio < 1 + clip)) | ((advj < 0) & (ratio > 1 - clip))
                coef = np.where(unclipped, advj * ratio, 0.0) / len(j)
                # ascent on surrogate
                dpre = coef[:, None] * (uj - mu) / std ** 2 * (1 - mu ** 2)
                g = {"W3": h2.T @ dpre, "b3": dpre.sum(0)}
                dh2 = dpre @ self.W3.T * (1 - h2 ** 2)
                g["W2"] = h1.T @ dh2
                g["b2"] = dh2.sum(0)
                dh1 = dh2 @ self.W2.T * (1 - h1 ** 2)
                g["W1"] = X.T @ dh1
                g["b1"] = dh1.sum(0)
                dlogstd = (coef[:, None] * (((uj - mu) / std) ** 2 - 1)).sum(0) + ent_coef
                g["logstd"] = dlogstd
                self._adam(g, lr)
                info["clip_frac"] = float(np.mean(~unclipped))
                # critic
                c1 = np.tanh(X @ self.VW1 + self.Vb1)
                c2 = np.tanh(c1 @ self.VW2 + self.Vb2)
                val = (c2 @ self.VW3 + self.Vb3).ravel()
                dv = (val - retj) / len(j)
                gv = {"VW3": c2.T @ dv[:, None], "Vb3": np.array([dv.sum()])}
                dc2 = dv[:, None] @ self.VW3.T * (1 - c2 ** 2)
                gv["VW2"] = c1.T @ dc2
                gv["Vb2"] = dc2.sum(0)
                dc1 = dc2 @ self.VW2.T * (1 - c1 ** 2)
                gv["VW1"] = X.T @ dc1
                gv["Vb1"] = dc1.sum(0)
                self._adam(gv, vlr)
            kl = self.kl_to(obs, old_mu, old_logstd)
            info["kl"] = kl
            info["epochs_done"] = ep + 1
            if kl > 1.5 * target_kl:
                info["early_stop"] = True
                break
        self.logstd = np.clip(self.logstd, np.log(0.05), np.log(0.6))
        return info


# ============================================================ controller
PHASE_ALIGN, PHASE_CLAMP, PHASE_TEACH, PHASE_LOCK = 0, 1, 2, 3
N_PHASES = 4
HOLD_DECIDE_EVERY = 20   # control steps between residual re-decisions in teach / lock


class HoldV10(HoldV09):
    """v1.0 第三只手：DR 夹爪偏置补偿闭环 + 宽幅多步残差 PPO。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.zero_residual = True
        self._gbias = None
        self._gbias_hist = []
        self.grip_phys_target = None
        self.q5_contact_nom_ref = None
        self.dense_log = []          # per-step physical signals for dense reward (training only)
        self.rl_log = []
        self._hold_phase_started = False
        self._prev_obs_err = None
        self._step_in_phase = 0
        self.collect_dense = False

    search_observe = deterministic_search_observe

    # ---------------------------------------------------------- bias estimation
    def _execute(self, dq, stage_name, obs=None):
        r = super()._execute(dq, stage_name, obs)
        # free-jaw proprioceptive estimate of the DR gripper command bias (q5 - q_des while open)
        if stage_name in ("board_approach", "board_advance") and float(E.DATA.qpos[5]) > 0.40:
            self._gbias_hist.append(float(E.DATA.qpos[5] - self.q_des[5]))
            self._gbias_hist = self._gbias_hist[-40:]
            self._gbias = float(np.median(self._gbias_hist))
        if self.collect_dense and stage_name in ("board_advance", "board_close", "board_settle",
                                                 "board_retreat", "hold_teach", "hold_lock"):
            self._dense_sample(stage_name)
        if stage_name in ("hold_teach", "hold_lock") and self.board_mode:
            self._hold_residual_step(stage_name)
        return r

    def _dense_sample(self, stage):
        try:
            spec = self.board_spec
            spec15 = dict(spec, insertion_mm=15.0)
            bl = self.board_local()
            exp = self.board_expected_local(spec15)
            err = bl - exp
            self.dense_log.append({"stage": stage, "err": [float(x) for x in err],
                                   "z": float(E.cube_pos()[2]),
                                   "q5": float(E.DATA.qpos[5])})
        except Exception:
            pass

    # ---------------------------------------------------------- RL hooks
    def _rl(self, phase, obs):
        if self.policy is None or self.zero_residual:
            a = np.zeros(HOLD_ACT_DIM)
            u = np.zeros(HOLD_ACT_DIM)
        else:
            a, u = self.policy.act(obs, self.policy_rng, self.deterministic)
        self.rl_log.append({"phase": int(phase), "obs": np.asarray(obs, float).tolist(),
                            "u": np.asarray(u, float).tolist(),
                            "a": np.asarray(a, float).tolist(),
                            "dense_idx": len(self.dense_log)})
        return np.asarray(a, float)

    def _obs(self, phase):
        """Rich closed-loop proprioceptive observation (no simulator object truth)."""
        q = E.DATA.qpos[:6].copy()
        dq_ = E.DATA.qvel[:6].copy()
        spec = self.board_spec or {"size_mm": (100, 70, 1.6), "pitch_deg": 45.0}
        long_mm, short_mm, thick_mm = spec["size_mm"]
        qcn = S2.q5_for_thickness(thick_mm)
        o = np.zeros(HOLD_OBS_DIM)
        o[phase] = 1.0                                   # 0:4 phase one-hot
        o[4:9] = q[:5]                                   # arm joints
        o[9] = q[5]                                      # jaw opening (measured)
        o[10:15] = np.clip(self.q_des[:5] - q[:5], -0.3, 0.3) * 10.0   # arm tracking error
        o[15] = np.clip(self.q_des[5] - q[5], -0.1, 0.1) * 50.0        # jaw command lag
        o[16:22] = np.clip(dq_, -3, 3) * 0.5              # joint velocities
        b = 0.0 if self._gbias is None else self._gbias
        o[22] = b * 100.0                                # estimated gripper bias
        o[23] = np.clip(q[5] - qcn, -0.6, 0.6) * 5.0      # jaw vs nominal contact angle
        if self.q5_contact_meas is not None:
            o[24] = np.clip(q[5] - self.q5_contact_meas, -0.1, 0.1) * 50.0
            o[25] = 1.0
        if self.grip_phys_target is not None:
            o[26] = np.clip(self.grip_phys_target - q[5], -0.05, 0.05) * 100.0
        vis = self.last_vision
        if vis is not None:
            o[27:30] = np.clip(np.asarray(vis["delta_m"]) / 0.005, -3, 3)
            o[30] = min(vis["err_px"], 5.0) / 5.0
            o[31] = 1.0
        o[32] = thick_mm / 3.2
        o[33] = short_mm / 100.0
        o[34] = long_mm / 100.0
        o[35] = float(spec.get("pitch_deg", 45.0)) / 55.0
        tip = E.tip_pos()
        o[36:39] = [tip[0] - 0.3, tip[1], tip[2] - 0.2]
        o[36:39] *= 5.0
        o[39] = min(self._step_in_phase / 300.0, 1.5)
        o[40] = 1.0 if self.dr is not None else 0.0
        # error delta (velocity of tracking error) -- filled by caller difference
        err_now = np.concatenate([self.q_des[:5] - q[:5], [self.q_des[5] - q[5]]])
        if self._prev_obs_err is not None:
            o[41:47] = np.clip(err_now - self._prev_obs_err, -0.05, 0.05) * 100.0
        self._prev_obs_err = err_now
        o[47] = float(E.DATA.ctrl[5] - self.q_des[5]) * 100.0   # applied ctrl offset (bias+backlash)
        return o

    # ---------------------------------------------------------- gripper servo (measured-angle)
    def _grip_servo(self):
        tgt = self.grip_phys_target
        q5 = float(E.DATA.qpos[5])
        step = float(np.clip(tgt - q5, -0.006, 0.006))
        new_des = self.q_des[5] + step
        lo = q5 - GRIP_FORCE_MARGIN
        if new_des < lo:
            new_des = lo
        return float(np.clip(new_des - self.q_des[5], -0.01, 0.01))

    def _grip_dq(self):
        if getattr(self, "board_mode", False) and self.grip_phys_target is not None:
            return self._grip_servo()
        return super()._grip_dq()

    def _grip_hold_dq(self, cube_mode=False):
        if not cube_mode and self.grip_phys_target is not None:
            return self._grip_servo()
        return super()._grip_hold_dq(cube_mode)

    # ---------------------------------------------------------- board grasp
    def grasp_board_air(self, spec, presenter=None, rng=None, timeout_steps=620):
        t0, tw = self.step_count, time.time()
        long_mm, short_mm, thick_mm = spec["size_mm"]
        S2.set_board_mode(long_mm, short_mm, thick_mm)
        self.board_mode = True
        self.board_spec = spec
        self.presenter = presenter
        self.grip_phys_target = None
        self.q5_contact_meas = None
        center = np.asarray(spec["center"], float)
        pitch_deg = spec["pitch_deg"]
        R = S2.board_frame(center, pitch_deg)
        local = self.board_expected_local(spec)
        clearance = spec.get("clearance_mm", 0.8) / 1000.0
        local_adv = local + np.array([-EXTRA_INSERT_M, 0, clearance])
        tip_goal = center - R @ local_adv
        radial = center[:2] / max(np.linalg.norm(center[:2]), 1e-6)
        pre_goal = tip_goal - np.array([radial[0] * 0.07, radial[1] * 0.07, -0.02])
        q_contact_nom = S2.q5_for_thickness(thick_mm)
        self.q5_contact_nom_ref = q_contact_nom
        q_open = 0.45

        self.search_observe()
        q_pre, _ = self.solve_q_for_tip(pre_goal, pitch_deg)
        self.drive_q(q_pre, q_open, 90, "board_approach")

        corr = np.zeros(3)
        vis_info = {"used": False}
        if self.use_vision:
            est = self.vision_board_local(spec, frames=3)
            if est is not None:
                loc_est, err, nfr = est
                Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
                nom_local = Rg.T @ (center - E.tip_pos()) + local_adv - Rg.T @ (center - tip_goal)
                delta = loc_est - nom_local
                if np.linalg.norm(delta) > VISION_MAX_DELTA_M or nfr < 2:
                    delta = np.zeros(3)
                self.last_vision = {"delta_m": delta, "err_px": err}
                corr = np.clip(0.85 * delta, -0.008, 0.008)
                corr[0] = min(corr[0], 0.0)
                if nfr < 2:
                    corr *= 0.5
                vis_info = {"used": True, "delta_mm": (delta * 1000).round(2).tolist(),
                            "corr_mm": (corr * 1000).round(2).tolist(), "err_px": err, "frames": nfr}
        # residual decision 0 (align): XYZ insertion offset + wrist pitch offset
        a = self._rl(PHASE_ALIGN, self._obs(PHASE_ALIGN))
        res_xyz = np.array([a[0], a[1], a[2]])
        res_pitch = float(a[3])
        tip_goal_c = tip_goal + R @ (corr + res_xyz)
        pitch_c = float(np.clip(pitch_deg + np.degrees(res_pitch), 15.0, 70.0))
        q_final, ik_err = self.solve_q_for_tip(tip_goal_c, pitch_c, q_ref=q_pre)
        retreat_goal = tip_goal_c - R[:, 0] * 0.05 + np.array([0, 0, 0.04])
        q_retreat, _ = self.solve_q_for_tip(retreat_goal, pitch_c, q_ref=q_final)
        self.drive_q(q_final, q_open, 90, "board_advance", max_dq=0.035)

        res = self._close_and_clamp(spec, q_final, q_contact_nom, clearance)
        self.drive_q(q_retreat, None, 80, "board_retreat", max_dq=0.04)
        q5 = float(E.DATA.qpos[5])
        qc = self.q5_contact_meas if self.q5_contact_meas is not None else q_contact_nom
        holding = (q_contact_nom - 0.026 < q5 < q_contact_nom + 0.025)
        self.clamp_ref_q5 = q5
        self.presenter = None
        return self._result(
            "grasp_air", "success" if holding else "failed", t0, tw,
            reason=None if holding else "board_empty_grasp",
            object_type="pcb", q5=q5, q_contact=qc, retries=0,
            vision=vis_info, contact_found=bool(res["contact_found"]))

    def _close_and_clamp(self, spec, q_final, q_contact_nom, clearance):
        thick_mm = spec["size_mm"][2]
        if self.presenter is not None:
            self.presenter.set_compliant()
        stall = 0
        prev_q5 = float(E.DATA.qpos[5])
        contact_found = False
        q_floor = q_contact_nom - 0.012
        for t in range(240):
            dq = np.zeros(6)
            dq[:5] = np.clip((q_final - E.DATA.qpos[:5]) * 0.5, -0.02, 0.02)
            q5 = float(E.DATA.qpos[5])
            # v1.0: keep closing on the MEASURED jaw angle until it stalls on the board or
            # reaches the floor. v0.9 compared q_des with q5, so a positive DR gripper bias
            # (ctrl = q_des + bias) stopped the close while the jaw was still open.
            if q5 > q_floor + 0.001:
                if q5 > q_contact_nom + 0.03 or self.q_des[5] > q5 - GRIP_FORCE_MARGIN:
                    dq[5] = -0.004
                else:
                    dq[5] = 0.0
            self.current_skill, self.current_stage = "grasp_air", "board_close"
            self._execute(dq, "board_close")
            q5 = float(E.DATA.qpos[5])
            if t > 20 and q5 < q_contact_nom + 0.035 and abs(q5 - prev_q5) < 0.0008:
                stall += 1
                if stall > 8:
                    contact_found = True
                    break
            else:
                stall = 0
            if q5 <= q_floor + 0.001:
                break
            prev_q5 = q5
        q5_touch = float(E.DATA.qpos[5])
        reached_floor = q5_touch <= q_floor + 0.0025
        if contact_found:
            self.q5_contact_meas = q5_touch
        elif reached_floor:
            contact_found = True
            self.q5_contact_meas = max(q_contact_nom, q5_touch)
        else:
            self.q5_contact_meas = q_contact_nom
        # residual decision 1 (clamp): preload / jaw squeeze
        a = self._rl(PHASE_CLAMP, self._obs(PHASE_CLAMP))
        preload = float(np.clip(PRELOAD_V10 + a[4], 0.0005, 0.009))
        self.preload_used = preload
        base = q5_touch if contact_found else q_contact_nom
        grip_final_phys = base - preload
        start_phys = float(E.DATA.qpos[5])
        for t in range(1, 81):
            if t == 31 and self.presenter is not None:
                self.presenter.release()
            u = min(t / 30.0, 1.0)
            self.grip_phys_target = start_phys + u * (grip_final_phys - start_phys)
            dq = np.zeros(6)
            dq[:5] = np.clip((q_final - E.DATA.qpos[:5]) * 0.5, -0.02, 0.02)
            dq[5] = self._grip_servo()
            self.current_skill, self.current_stage = "grasp_air", "board_settle"
            self._execute(dq, "board_settle")
        q5 = float(E.DATA.qpos[5])
        holding = q5 > q_contact_nom - preload - 0.006 and q5 < q_contact_nom + 0.030
        return {"holding": bool(holding), "contact_found": bool(contact_found), "q5": q5}

    # ---------------------------------------------------------- hold
    def _hold_residual_step(self, stage):
        """Every HOLD_DECIDE_EVERY steps in teach/lock, let the policy re-decide jaw squeeze,
        lock stiffness and anti-slip deepen (multi-step residual for disturbance rejection)."""
        self._step_in_phase += 1
        if self._hold_counter % HOLD_DECIDE_EVERY == 0:
            phase = PHASE_TEACH if stage == "hold_teach" else PHASE_LOCK
            a = self._rl(phase, self._obs(phase))
            self._hold_a = a
            if self.grip_phys_target is not None and self.q5_contact_meas is not None:
                base_t = self.q5_contact_meas - getattr(self, "preload_used", PRELOAD_V10)
                deepen = float(np.clip(a[5], -HOLD_BOUNDS[5], HOLD_BOUNDS[5]))
                self.grip_phys_target = float(np.clip(base_t - max(deepen, 0.0) - self._slip_deepen,
                                                      base_t - 0.008, base_t + 0.002))
        self._hold_counter += 1

    def compliant_teach(self, drag_to_q, cube_mode=False, max_steps=260, vel_limit=0.035):
        drag_to_q = np.clip(np.asarray(drag_to_q, float), E.Q_MIN, E.Q_MAX)
        drag_to_q[5] = E.DATA.qpos[5]
        q_start = E.DATA.qpos[:6].copy()
        traj = []
        move_steps = 90
        still = 0
        prev = E.DATA.qpos[:5].copy()
        for t in range(1, max_steps + 1):
            if t <= move_steps:
                u = t / move_steps
                u = u * u * (3 - 2 * u)
                q_goal = (1 - u) * q_start + u * drag_to_q
            else:
                q_goal = drag_to_q
            dq = np.clip((q_goal - E.DATA.qpos[:6]) * 0.30, -vel_limit, vel_limit)
            dq[:5] -= 0.004 * np.clip(E.DATA.qvel[:5], -1.0, 1.0)
            dq[5] = self._grip_hold_dq(cube_mode)
            self._act_dq(dq, "hold_teach", "hold")
            traj.append(E.DATA.qpos[:6].copy())
            speed = float(np.max(np.abs(E.DATA.qpos[:5] - prev)))
            prev = E.DATA.qpos[:5].copy()
            near = float(np.max(np.abs(drag_to_q[:5] - E.DATA.qpos[:5]))) < 0.02
            if t > move_steps and near and speed < 0.0015:
                still += 1
                if still >= 8:
                    break
            else:
                still = 0
        return traj

    def hold(self, drag_to_q=None, stiffness=0.6, hold_steps=120,
             disturb_force=None, disturb_steps=30, disturb_torque=None,
             redrag_to_q=None, disturb_body=None):
        cube_mode = not self.board_mode
        t0, tw = self.step_count, time.time()
        self._hold_counter = 0
        self._hold_a = np.zeros(HOLD_ACT_DIM)
        self._slip_deepen = 0.0
        teach_traj = []
        if drag_to_q is not None:
            teach_traj += self.compliant_teach(drag_to_q, cube_mode)
        if redrag_to_q is not None:
            teach_traj += self.compliant_teach(redrag_to_q, cube_mode)
        q_hold = E.DATA.qpos[:6].copy()
        self.q_hold = q_hold
        if disturb_body is None:
            disturb_body = E.MODEL.body("cube").id if not cube_mode else E.MODEL.body("gripper").id
        integ = np.zeros(5)
        q5_lock = float(E.DATA.qpos[5])
        max_dev = 0.0
        drift = 0.0
        slip_events = 0
        kd = 0.08
        for t in range(hold_steps):
            if disturb_force is not None and hold_steps // 3 <= t < hold_steps // 3 + disturb_steps:
                E.DATA.xfrc_applied[disturb_body, :3] = disturb_force
                if disturb_torque is not None:
                    E.DATA.xfrc_applied[disturb_body, 3:] = disturb_torque
            else:
                E.DATA.xfrc_applied[disturb_body] = 0.0
            a = self._hold_a
            kp = float(np.clip(stiffness + a[6], 0.3, 1.2))
            ki = float(np.clip(0.08 + 0.5 * a[6], 0.0, 0.8))
            err = q_hold[:5] - E.DATA.qpos[:5]
            integ = np.clip(integ + err, -0.05, 0.05)
            dq = np.zeros(6)
            dq[:5] = np.clip(kp * err + ki * integ - kd * E.DATA.qvel[:5] * 0.05, -0.07, 0.07)
            if not cube_mode and self.grip_phys_target is not None:
                q5 = float(E.DATA.qpos[5])
                if q5 < q5_lock - 0.0015 or abs(float(E.DATA.qvel[5])) > 0.05:
                    slip_events += 1
                    deepen_max = float(np.clip(0.0025 + a[7], 0.0, 0.007))
                    self._slip_deepen = min(self._slip_deepen + 0.0003, deepen_max)
                    base_t = (self.q5_contact_meas if self.q5_contact_meas is not None else q5_lock) \
                        - getattr(self, "preload_used", PRELOAD_V10)
                    self.grip_phys_target = base_t - max(float(a[5]), 0.0) - self._slip_deepen
            dq[5] = self._grip_hold_dq(cube_mode)
            self._act_dq(dq, "hold_lock", "hold")
            dev = float(np.max(np.abs(E.DATA.qpos[:5] - q_hold[:5])))
            max_dev = max(max_dev, dev)
            if disturb_force is None:
                drift = max(drift, dev)
        E.DATA.xfrc_applied[disturb_body] = 0.0
        for t in range(25):
            a = self._hold_a
            kp = float(np.clip(stiffness + a[6], 0.3, 1.2))
            ki = float(np.clip(0.08 + 0.5 * a[6], 0.0, 0.8))
            err = q_hold[:5] - E.DATA.qpos[:5]
            integ = np.clip(integ + err, -0.05, 0.05)
            dq = np.zeros(6)
            dq[:5] = np.clip(kp * err + ki * integ, -0.07, 0.07)
            dq[5] = self._grip_hold_dq(cube_mode)
            self._act_dq(dq, "hold_lock", "hold")
        recovery_err = float(np.max(np.abs(E.DATA.qpos[:5] - q_hold[:5])))
        ok = recovery_err < 0.03
        return self._result(
            "hold", "success" if ok else "failed", t0, tw,
            q_hold=[float(v) for v in q_hold],
            drift_rad=round(float(drift), 4),
            max_deviation_rad=round(float(max_dev), 4),
            recovery_err_rad=round(recovery_err, 4),
            slip_events=slip_events,
            teach_trajectory_len=len(teach_traj))


HoldV09 = HoldV10  # eval compatibility alias
