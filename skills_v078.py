"""笨笨 v0.7.8 双目返工：对称居中挂载 + 小基线。

用户审查 v0.7.7 静态图指出左右目不对称/6cm 基线共同视野
差/验证漏检夹爪遮挡。返工后双目相对夹爪中心轴对称
±b/2，中心/倾角/基线由 scan_mount_v078.py 扫描 +
grasp_air 对比定版（见 metrics_v0.7.8.json）。座位参数
depth 1.4cm / seat_z 0.5cm 保持不动（用户确认）。
真机 BOM：双目相机模块居中横杆支架（基线见定版值），
采购等用户确认，不下单。RL 未启动。
"""
import copy
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")

import numpy as np

import expert_grasp as E
import grasp_v07 as G

import skills_v076 as SK6
import wrist_stereo_v078 as ST


class CerebellumV078(SK6.CerebellumV076):
    AIR_SEAT_DEPTH = 0.014
    AIR_SEAT_Z = 0.005
    AIR_SEAT_ACTION = "none"
    STEREO_CENTER = ST.CENTER_LOCAL
    STEREO_TILT_DEG = ST.TILT_DEG
    STEREO_BASELINE = ST.BASELINE_M

    def _act(self, stage_name, skill=None, end_pose=None):
        # approach 改伺服到 standoff（MLP approach 对相机挂载
        # 估计分布偏移敏感：B 挂载 MLP 30% -> 伺服 45%，
        # 双目/单目融合后 65%，n=20；单目伺服 70% vs MLP 65%）
        if stage_name == "approach":
            if self.step_count % 2 == 0:
                self._vision_update()
            cube0 = self._cube()
            pitch0 = self._air_pitch(cube0)
            Rd = E.desired_frame(cube0, pitch0)
            goal = E.grasp_tip(cube0, pitch0) - Rd[:, 0] * 0.10
            self._servo_step(goal, pitch0, "approach", "grasp_air",
                             gain=0.5, max_dq=0.05, grip="open")
        else:
            super()._act(stage_name, skill=skill, end_pose=end_pose)

    def reset(self, cube_xy, rng=None):
        super().reset(cube_xy, rng=rng)
        self.vision = ST.VisionTrackerStereoV078(
            self.target, self.obstacles, dr=self.dr,
            center=np.asarray(self.STEREO_CENTER, dtype=float),
            tilt_deg=self.STEREO_TILT_DEG,
            baseline=self.STEREO_BASELINE)
        return self


SKILL_SPECS_V078 = copy.deepcopy(SK6.SKILL_SPECS_V076)
SKILL_SPECS_V078["grasp_air"]["description"] += \
    "；v0.7.8 对称居中双目测距替代面积反推高度"
