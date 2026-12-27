"""笨笨 v0.7.9 双目继续优化。

座位 1.4cm 不动、挂载锁定 v0.7.8 对称居中 3cm 基线（用户
验收，取消基线/倾角扫描）、RL 未启动。本版消融结论：
自适应融合与门控防抖均弱于固定0.5+硬切
（保留代码供复现，默认不用）；抓取 Z 偏置 +0.5cm 定版；
单目回退眼几何修正。挂载锁定 v0.7.8（用户验收），座位
1.4cm 不动。见 metrics_v0.7.9.json。
"""
import copy
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")

import numpy as np

import skills_v078 as SK8
import wrist_stereo_v079 as ST9


class CerebellumV079(SK8.CerebellumV078):
    AIR_SEAT_DEPTH = 0.014
    AIR_SEAT_Z = 0.005
    AIR_SEAT_ACTION = "none"
    STEREO_CENTER = ST9.CENTER_LOCAL
    STEREO_TILT_DEG = ST9.TILT_DEG
    STEREO_BASELINE = ST9.BASELINE_M
    # 融合/跟踪参数（消融扫描覆盖，定版回填）
    FUSE_MODE = "fixed"  # 消融定版：自适应44/32、fuse03 40/36 均弱于固定0.5
    FUSE_WEIGHT = 0.5
    MONO_EYE = "left"
    EMA_ALPHA = 0.55
    STEREO_MAX_BBOX_W = 45
    GATE_MODE = "hard"
    # 抓取 Z 偏置（m）：加到 advance/close 目标世界 z，
    # 扫描旧闭合高度是否补偿过单目旧偏差
    AIR_Z_BIAS = 0.005  # 消融定版：+0.5cm std50/DR40（0cm 46/38）

    def _vision_update(self):
        if hasattr(self.vision, "current_stage"):
            self.vision.current_stage = self.current_stage
        super()._vision_update()

    def _air_goal(self, cube0, pitch0):
        goal = super()._air_goal(cube0, pitch0)
        return goal + np.array([0.0, 0.0, self.AIR_Z_BIAS])

    def reset(self, cube_xy, rng=None):
        # 跳过 v078.reset 的跟踪器构造，换 v079 跟踪器
        super(SK8.CerebellumV078, self).reset(cube_xy, rng=rng)
        self.vision = ST9.VisionTrackerStereoV079(
            self.target, self.obstacles, dr=self.dr,
            center=np.asarray(self.STEREO_CENTER, dtype=float),
            tilt_deg=self.STEREO_TILT_DEG,
            baseline=self.STEREO_BASELINE,
            fuse_mode=self.FUSE_MODE,
            gate_mode=self.GATE_MODE,
            fuse_weight=self.FUSE_WEIGHT,
            mono_eye=self.MONO_EYE,
            ema_alpha=self.EMA_ALPHA,
            stereo_max_bbox_w=self.STEREO_MAX_BBOX_W)
        return self


SKILL_SPECS_V079 = copy.deepcopy(SK8.SKILL_SPECS_V078)
SKILL_SPECS_V079["grasp_air"]["description"] += \
    "；v0.7.9 抓取Z偏置+0.5cm"
