"""笨笨 v0.4 视觉状态估计器：俯视图像 -> 方块位置/速度 + 目标区位置。

融合策略（模拟真机上合理的状态估计）：
- 分割置信度高（蓝色面积接近预期）：用分割质心（亚像素，最准）
- 遮挡且未抓取（下探阶段臂挡住方块）：保持上一估计（方块静止）
- 遮挡且已抓取（搬运阶段方块在夹爪下）：用末端位置 + 抓取时记录的
  相对偏移推算（本体感知，真实机器人同样可得）
- 滑脱后方块重新出现在桌面：分割重新捕获，StageTracker 触发重试
- 高度：表观面积反推；抓取中用末端高度推算
- 速度：估计位置差分 + 平滑
真值坐标只进入渲染器（相当于相机成像），估计器只看图像。
"""
import os
import pickle
import numpy as np

import expert_grasp as E
import vision_camera as V
from train_vision_v04 import arm_points, cube_yaw
from cnn_numpy import VisionCNN
from train_vision_cnn_v04 import cnn_features

HERE = os.path.dirname(os.path.abspath(__file__))


class VisionEstimator:
    def __init__(self, seed=777):
        with open(os.path.join(HERE, "vision_model_v0.4.pkl"), "rb") as f:
            b = pickle.load(f)
        self.net = VisionCNN(seed=0)
        self.net.load_state_dict(b["cnn_state"])
        self.y_mean, self.y_std = b["y_mean"], b["y_std"]
        self.rng = np.random.default_rng(seed)
        self.est = None          # (3,) 方块位置估计
        self.vel = np.zeros(3)
        self.target_est = None   # (2,)
        self.offset = np.zeros(3)  # 方块相对末端的偏移（抓取时记录）
        self.frame = 0
        self.last_img = None
        self.last_confident = False
        self.n_confident = 0
        self.n_updates = 0

    def _render(self, target_true):
        cube = E.cube_pos()
        return V.render_topdown(cube, cube_yaw(), target_true, arm_points(),
                                E.tip_pos(), rng=self.rng)

    def _mlp(self, img):
        x = cnn_features(img)[None]
        return (self.net.forward(x)[0] * self.y_std + self.y_mean).astype(float)

    def init_target(self, target_true, n=5):
        """开局多帧中位数估计目标区位置（之后目标区视为已知地标）。"""
        ests = []
        for _ in range(n):
            img = self._render(target_true)
            t = V.segment_target(img)
            if t is None:
                t = self._mlp(img)[3:]
            ests.append(t)
        self.target_est = np.median(ests, axis=0)
        return self.target_est

    def update(self, target_true, stage_name, grip_q):
        """每控制步调用（内部隔帧渲染）。返回 (cube_est, cube_vel_est)。"""
        self.frame += 1
        img = self._render(target_true)
        self.last_img = img
        self.n_updates += 1
        seg_xy, area = V.segment_cube(img)
        tip = E.tip_pos()
        grasped = stage_name in ("lift", "carry", "place") and grip_q < 0.25

        # MLP 兜底：首帧或分割面积异常时才跑（省算力）
        expected = V.expected_cube_area(self.est[2] if self.est is not None else 0.018)
        need_mlp = self.est is None or seg_xy is None or area < 0.45 * expected
        mlp_pred = self._mlp(img) if need_mlp else None

        confident = seg_xy is not None and area > 0.45 * expected
        self.last_confident = confident

        prev = self.est.copy() if self.est is not None else None
        if confident:
            self.n_confident += 1
            xy = seg_xy
            if grasped:
                z = max(0.018, tip[2] - 0.03)
                # 分割质心离末端太远说明方块已滑脱到桌面，按桌面高度处理
                if np.linalg.norm(xy - tip[:2]) > 0.07:
                    z = V.z_from_area(area)
            else:
                z = V.z_from_area(area)
            new_est = np.array([xy[0], xy[1], z])
            if prev is not None and np.linalg.norm(new_est[:2] - prev[:2]) < 0.04:
                # 时序平滑抑制分割抖动（大跳变视为滑脱重捕获，不平滑）
                new_est[:2] = 0.6 * new_est[:2] + 0.4 * prev[:2]
                new_est[2] = 0.5 * new_est[2] + 0.5 * prev[2]
            self.est = new_est
            self.offset = self.est - tip
        elif self.est is None:
            # 首帧就被遮挡：用 MLP
            p = mlp_pred
            self.est = np.array([p[0], p[1], max(0.018, p[2])])
            self.offset = self.est - tip
        elif grasped:
            # 搬运中被夹爪遮挡：本体感知推算
            self.est = tip + self.offset
            self.est[2] = max(0.018, tip[2] + self.offset[2])
        else:
            # 未抓取且被遮挡：保持上一估计（方块静止）
            pass

        if prev is not None:
            raw_vel = (self.est - prev) * E.CTRL_HZ
            self.vel = np.clip(0.8 * self.vel + 0.2 * raw_vel, -1.0, 1.0)
        return self.est, self.vel
