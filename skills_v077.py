"""笨笨 v0.7.7 双目腕部相机（用户决定做双目）+ v0.7.6 座位参数。

双目：基线 6cm 沿夹爪切向，左目 local [-8.5,-8,+3]cm、
右目 [-8.5,-8,-3]cm，光轴平行刚性倾 28°（数值/静态图
验证见 validate_stereo_v077.py / render_stereo_v077.py）。
方块位置走双目三角化（截断/遮挡门控失效回退单目 v4），
空中高度不再用面积反推。真机 BOM：双目相机模块（两个
便宜 USB 相机模组或双目一体模块 + 6cm 横杆支架），
采购等用户确认，不下单。RL 未启动。
"""
import copy
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")

import skills_v076 as SK6
import wrist_stereo_v077 as ST


class CerebellumV077(SK6.CerebellumV076):
    AIR_SEAT_DEPTH = 0.014
    AIR_SEAT_Z = 0.005
    AIR_SEAT_ACTION = "none"
    STEREO_BASELINE = 0.06

    def reset(self, cube_xy, rng=None):
        super().reset(cube_xy, rng=rng)
        self.vision = ST.VisionTrackerStereo(
            self.target, self.obstacles, dr=self.dr,
            baseline=self.STEREO_BASELINE)
        return self


SKILL_SPECS_V077 = copy.deepcopy(SK6.SKILL_SPECS_V076)
SKILL_SPECS_V077["grasp_air"]["description"] += \
    "；v0.7.7 双目测距（基线6cm）替代面积反推高度"
