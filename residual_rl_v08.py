"""笨笨 v0.8 残差强化学习核心：KL 约束残差策略（NumPy）。

方法定版（用户与 Gemini 讨论）：Residual RL + KL 约束。
- 冻结骨干：模仿学习 MLP / 视觉伺服原样不动（skills_v079），
  残差策略只输出小幅 Δa（tanh 有界），叠加在骨干的伺服
  目标/抓取参数上。禁止普通 PPO 直接冲模仿权重——骨干
  权重在本版从不更新。
- 算法：episodic KL-PPO。决策点为每集技能关键节点
  （grasp_air 首次 advance 目标、grasp_ground 开始、
  异形抓取候选确定时），观测为低维状态（视觉估计+
  本体感知+形状编码），动作 Δa 一次采样、整集生效，
  终局奖励。PPO clipped surrogate + KL 锚定先验
  N(0, sigma_prior)（零残差=骨干原行为），防止残差
  漂移成另一套开环控制。选 KL-PPO 而非 IQL/AWAC 的
  理由：仿真可在线采样、无需离线数据集的价值外推；
  残差维度低（3-5 维）、奖励终局明确，on-policy
  样本量在 CPU 上可行；KL 锚直接对应「不许冲掉
  模仿骨干」的约束。
- CPU 可行性：低维状态、无像素渲染进训练环（视觉估计
  为合成投影，与既有管线一致），单集约 3-6s，4 进程
  并行 rollout。训练步数/时长在 metrics 如实记录。

奖励防 reward hacking（各技能 reward 函数在 train_v08.py）：
成功/持物为主项，座位深度只做有界 shaping 且仅在持物
时给分（防「顶深座位但滑脱」投机），手部接触/穿透/
障碍接触/终点误差为惩罚；残差 tanh 有界 + KL 锚双重
限制幅度。消融与投机检查见 metrics_v0.8.json。
"""
import numpy as np


class ResidualPolicy:
    """小 MLP 高斯残差策略：obs -> tanh 隐藏 -> 均值（归一化
    动作空间 u，实际 Δa = tanh(u)*bounds）。"""

    def __init__(self, obs_dim, act_dim, bounds, hidden=32,
                 sigma0=0.45, seed=0):
        rng = np.random.default_rng(seed)
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.bounds = np.asarray(bounds, dtype=float)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(obs_dim),
                             (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        # 输出层小初始化：初始残差≈0，等于骨干原行为
        self.W2 = rng.normal(0, 0.01, (hidden, act_dim))
        self.b2 = np.zeros(act_dim)
        self.logstd = np.full(act_dim, np.log(sigma0))
        self.obs_mean = np.zeros(obs_dim)
        self.obs_std = np.ones(obs_dim)

    # ------------------------------------------------ 参数打包
    def params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2,
                "b2": self.b2, "logstd": self.logstd,
                "obs_mean": self.obs_mean, "obs_std": self.obs_std,
                "bounds": self.bounds}

    def load(self, d):
        for k in ("W1", "b1", "W2", "b2", "logstd",
                  "obs_mean", "obs_std", "bounds"):
            setattr(self, k, np.asarray(d[k], dtype=float))
        self.obs_dim = self.W1.shape[0]
        self.act_dim = self.W2.shape[1]
        return self

    def set_obs_stats(self, obs_batch):
        self.obs_mean = obs_batch.mean(0)
        self.obs_std = np.maximum(obs_batch.std(0), 1e-3)

    # ------------------------------------------------ 前向
    def mean(self, obs):
        o = (np.asarray(obs, float) - self.obs_mean) / self.obs_std
        h = np.tanh(o @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def act(self, obs, rng=None, deterministic=False):
        """返回 (delta_a 实际残差, u 归一化采样, logprob)。"""
        mu = self.mean(obs)
        std = np.exp(self.logstd)
        if deterministic:
            u = mu.copy()
        else:
            u = mu + std * rng.standard_normal(self.act_dim)
        logp = float(-0.5 * np.sum(((u - mu) / std) ** 2)
                     - np.sum(self.logstd)
                     - 0.5 * self.act_dim * np.log(2 * np.pi))
        return np.tanh(u) * self.bounds, u, logp

    # ------------------------------------------------ KL-PPO 更新
    def update(self, obs, u, adv, old_logp, lr=3e-3, epochs=4,
               clip=0.2, beta_kl=0.05, sigma_prior=0.5,
               adam_state=None, grad_clip=1.0):
        """一轮 PPO 更新。obs/u/adv/old_logp 为 batch 数组。
        返回 (info dict, adam_state)。KL 锚：惩罚均值偏离
        零残差先验，KL(mu||0) 近似 0.5*||mu/sigma_prior||^2
        （方差项在 sigma 接近先验时近似常数，另加 sigma
        向先验的弱锚）。"""
        obs = np.asarray(obs, float)
        u = np.asarray(u, float)
        adv = np.asarray(adv, float)
        old_logp = np.asarray(old_logp, float)
        n = len(obs)
        o = (obs - self.obs_mean) / self.obs_std
        names = ["W1", "b1", "W2", "b2", "logstd"]
        if adam_state is None:
            adam_state = {k: [np.zeros_like(getattr(self, k)),
                              np.zeros_like(getattr(self, k)), 0]
                          for k in names}
        info = {}
        for ep in range(epochs):
            h_pre = o @ self.W1 + self.b1
            h = np.tanh(h_pre)
            mu = h @ self.W2 + self.b2
            std = np.exp(self.logstd)
            z = (u - mu) / std
            logp = -0.5 * np.sum(z ** 2, 1) - np.sum(self.logstd) \
                - 0.5 * self.act_dim * np.log(2 * np.pi)
            ratio = np.exp(logp - old_logp)
            clipped = np.clip(ratio, 1 - clip, 1 + clip)
            # 哪些样本走未截断分支
            use_ratio = (ratio * adv) <= (clipped * adv)
            # d(-surrogate)/dlogp
            dlogp = -np.where(use_ratio, ratio * adv, 0.0) / n
            # logp 对 mu / logstd 的梯度
            dmu = dlogp[:, None] * (z / std)
            dlogstd = np.sum(dlogp[:, None] * (z ** 2 - 1), 0)
            # KL 锚梯度
            dmu = dmu + beta_kl * mu / sigma_prior ** 2 / n
            dlogstd = dlogstd + beta_kl * (
                np.exp(2 * self.logstd) / sigma_prior ** 2 - 1) \
                * 0.1
            grads = {}
            grads["W2"] = h.T @ dmu
            grads["b2"] = dmu.sum(0)
            dh = dmu @ self.W2.T
            dh_pre = dh * (1 - h ** 2)
            grads["W1"] = o.T @ dh_pre
            grads["b1"] = dh_pre.sum(0)
            grads["logstd"] = dlogstd
            # 梯度裁剪
            gn = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
            if gn > grad_clip:
                for k in grads:
                    grads[k] *= grad_clip / gn
            # Adam
            for k in names:
                m, v, t = adam_state[k]
                t += 1
                m[:] = 0.9 * m + 0.1 * grads[k]
                v[:] = 0.999 * v + 0.001 * grads[k] ** 2
                mh = m / (1 - 0.9 ** t)
                vh = v / (1 - 0.999 ** t)
                p = getattr(self, k)
                p -= lr * mh / (np.sqrt(vh) + 1e-8)
                adam_state[k][2] = t
            self.logstd[:] = np.clip(self.logstd,
                                      np.log(0.08), np.log(0.8))
            if ep == 0:
                kl_prior = float(np.mean(
                    0.5 * np.sum((mu / sigma_prior) ** 2, 1)))
                info = {"ratio_mean": float(ratio.mean()),
                        "clip_frac": float(np.mean(~use_ratio)),
                        "kl_to_prior": kl_prior,
                        "mu_abs_mean": float(np.mean(np.abs(mu))),
                        "std_mean": float(std.mean())}
        return info, adam_state
