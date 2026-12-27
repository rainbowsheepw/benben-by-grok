"""笨笨 v0.7.9 双目继续优化：自适应融合 + 单目眼几何修正。

v0.7.8 现状：grasp_air 标准持物 46%（单目 52%）、DR 38%
（单目 28%），测距 z MAE 1.05cm。固定融合权重 0.5 对所有
距离/置信度一视同仁不合理：
- 近距（<~25cm）双目视差大、测距最准，应多信双目；
- 远距视差变小、量化/匹配噪声占比升，多信单目；
- 左右 mask 面积比低（遮挡不对称）或双目/单目估计分歧
  大时，双目置信度降，权重收缩；
- 触边帧已由门控回退单目（同 v0.7.8）。

另修 v0.7.8 潜在几何不一致：mono_eye="right" 时单目图像
来自右目，但 estimate_v4 几何仍按左目 local 计算，估计会
带基线量级的横向偏移。v0.7.9 单目估计按实际用眼 local
设置几何。座位 1.4cm、挂载对称居中不变（参数可扫描）。
RL 未启动。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np

import expert_grasp as E
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4
import wrist_stereo_v078 as ST8

CENTER_LOCAL = ST8.CENTER_LOCAL
TILT_DEG = ST8.TILT_DEG
BASELINE_M = ST8.BASELINE_M


def adaptive_weight(dist_m, area_ratio=1.0, disagree_m=0.0):
    """双目融合权重：近距高、远距低，遮挡/分歧时收缩。

    dist 0.15m->0.80，0.25->0.63，0.35->0.46，>=0.44->0.30。
    """
    w = float(np.clip(1.05 - 1.7 * dist_m, 0.30, 0.80))
    w *= 0.70 + 0.30 * float(np.clip(area_ratio, 0.0, 1.0))
    if disagree_m > 0.06:
        w *= max(0.5, 1.0 - (disagree_m - 0.06) * 4.0)
    return float(np.clip(w, 0.15, 0.85))


class VisionTrackerStereoV079(ST8.VisionTrackerStereoV078):
    """v0.7.8 跟踪器 + 自适应融合（fuse_mode）+ 单目眼几何修正。"""

    def __init__(self, *a, fuse_mode="adaptive", gate_mode="hard",
                 **kw):
        super().__init__(*a, **kw)
        self.fuse_mode = fuse_mode
        # 门控回退模式：hard=硬切单目（v0.7.8）；hold=门控失败
        # 短时保持上一帧双目估计（<=5 次更新）；smooth=来源切换
        # 时与上一帧融合估计加权平滑过渡（3 步衰减）
        self.gate_mode = gate_mode
        self.fuse_w_sum = 0.0
        self.fuse_w_n = 0
        self.current_stage = None
        self.last_source = None
        self._prev_raw = None
        self._prev_cube_est = None
        self._last_stereo_est = None
        self._stereo_age = 999
        self._blend_left = 0
        self.jump_log = []

    @property
    def fuse_w_mean(self):
        return self.fuse_w_sum / self.fuse_w_n if self.fuse_w_n else None

    def _update_inner(self, gripper_closed=False):
        # 与 v0.7.8 相同管线，仅三处不同：
        # 1) 单目估计几何按实际用眼 local 设置；
        # 2) 融合权重 fixed/adaptive；
        # 3) 记录实际融合权重均值供消融汇报。
        left_local, right_local = ST8.eye_locals(
            self.center, self.baseline)
        mono_local = right_local if self.mono_eye == "right" \
            else left_local
        if self.dr is not None:
            import domain_randomization_v3 as DR3
            nom = DR3._nominal()
            center_r = self.center + self.dr["cam_pos_err"]
            tilt_r = self.tilt_deg + self.dr["cam_tilt_err"]
            W3.CAM_LOCAL_V3 = mono_local + self.dr["cam_pos_err"]
            W3.EXTRA_TILT_DEG = tilt_r
            W3.F_PX = (W3.IMG / 2) / np.tan(
                np.radians(self.dr["fov"] / 2))
            W3.COLORS = {k: tuple(np.clip(
                np.array(v) * self.dr["color_gain"], 0, 1))
                for k, v in nom["colors"].items()}
            W4.COLORS = W3.COLORS
            try:
                (cam_l, Rc), (cam_r, _) = ST8.stereo_poses(
                    center_r, tilt_r, self.baseline)
                img_l = ST8._render_res(
                    cam_l, Rc, self.target_zone, self.obstacles,
                    self.rng)
                img_r = ST8._render_res(
                    cam_r, Rc, self.target_zone, self.obstacles,
                    self.rng)
                cam_mono = cam_r if self.mono_eye == "right" else cam_l
                img_mono = ST8._render_res(
                    cam_mono, Rc, self.target_zone, self.obstacles,
                    self.rng, res=96) if self.mono_native else None
            finally:
                W3.CAM_LOCAL_V3 = mono_local.copy()
                W3.EXTRA_TILT_DEG = self.tilt_deg
                W3.F_PX = nom["f_px"]
                W3.COLORS = dict(nom["colors"])
                W4.COLORS = W3.COLORS
            img_l = DR3._distort(img_l, self.dr["k1"])
            img_r = DR3._distort(img_r, self.dr["k1"])
            if img_mono is not None:
                img_mono = DR3._distort(img_mono, self.dr["k1"])
            if self.calib is None:
                self.calib = ST8.sample_stereo_calib(self.rng)
        else:
            W3.CAM_LOCAL_V3 = mono_local.copy()
            W3.EXTRA_TILT_DEG = self.tilt_deg
            (cam_l, Rc), (cam_r, _) = ST8.stereo_poses(
                self.center, self.tilt_deg, self.baseline)
            img_l = ST8._render_res(cam_l, Rc, self.target_zone,
                                    self.obstacles, self.rng)
            img_r = ST8._render_res(cam_r, Rc, self.target_zone,
                                    self.obstacles, self.rng)
            cam_mono = cam_r if self.mono_eye == "right" else cam_l
            img_mono = ST8._render_res(
                cam_mono, Rc, self.target_zone, self.obstacles,
                self.rng, res=96) if self.mono_native else None
        self.last_img, self.last_img_r = img_l, img_r
        est_mono = W4.estimate_v4(
            img_mono if img_mono is not None
            else ST8._downsample96(img_l),
            plane_fusion=self.plane_fusion)
        if self.plane_fusion or gripper_closed \
                or not self.stereo_enabled:
            est_st, info = None, {"gate": "ground/closed"}
        else:
            est_st, info = ST8.estimate_stereo(
                img_l, img_r, center=self.center,
                tilt_deg=self.tilt_deg, baseline=self.baseline,
                rng=self.rng,
                calib=self.calib if self.dr is not None else None,
                max_bbox_w=self.stereo_max_bbox_w)
            g = info.get("gate", "?")
            self.gate_counts[g] = self.gate_counts.get(g, 0) + 1
        cube = None
        source = "mono"
        self._stereo_age += 1
        if est_st is not None and 0.0 < est_st[2] < 0.45:
            self._last_stereo_est = np.asarray(est_st, float).copy()
            self._stereo_age = 0
            if est_mono["cube"] is None:
                cube = est_st
                source = "stereo_only"
                self.stereo_ok += 1
                self.fuse_w_sum += 1.0
                self.fuse_w_n += 1
            elif np.linalg.norm(est_st - est_mono["cube"]) < 0.12:
                if self.fuse_mode == "adaptive":
                    cam_c = (cam_l + cam_r) / 2
                    dist = float(np.linalg.norm(est_st - cam_c))
                    n_l, n_r = info.get("n_l", 1), info.get("n_r", 1)
                    ratio = min(n_l, n_r) / max(n_l, n_r, 1)
                    w = adaptive_weight(
                        dist, ratio,
                        float(np.linalg.norm(
                            est_st - est_mono["cube"])))
                else:
                    w = self.fuse_weight
                cube = w * est_st + (1 - w) * est_mono["cube"]
                source = "stereo_fused"
                self.stereo_ok += 1
                self.fuse_w_sum += w
                self.fuse_w_n += 1
            else:
                self.gate_counts["sanity"] = \
                    self.gate_counts.get("sanity", 0) + 1
        if cube is None:
            cube = est_mono["cube"]
            if not self.plane_fusion and not gripper_closed:
                self.stereo_fail += 1
                # 门控失败防抖（仅空中未持物段）
                if self.gate_mode == "hold" \
                        and self._last_stereo_est is not None \
                        and self._stereo_age <= 5:
                    cube = self._last_stereo_est.copy()
                    source = "mono_hold_stereo"
                elif self.gate_mode == "smooth" \
                        and cube is not None \
                        and self._prev_raw is not None \
                        and self.last_source in (
                            "stereo_fused", "stereo_only",
                            "mono_smooth"):
                    if self.last_source != "mono_smooth":
                        self._blend_left = 3
                    if self._blend_left > 0:
                        a = 0.5 * self._blend_left / 3
                        cube = a * self._prev_raw + (1 - a) * cube
                        source = "mono_smooth"
                        self._blend_left -= 1
        if cube is None:
            source = "seat_model" if gripper_closed else "none"
        # 跳变记录：原始融合估计与平滑后估计的帧间位移
        raw_jump = None
        if cube is not None and self._prev_raw is not None:
            raw_jump = float(np.linalg.norm(
                np.asarray(cube) - self._prev_raw) * 100)
        self.jump_log.append({
            "stage": self.current_stage, "source": source,
            "gate": info.get("gate"), "raw_jump_cm": raw_jump,
            "switch": bool(self.last_source is not None
                           and source != self.last_source)})
        if cube is not None:
            self._prev_raw = np.asarray(cube, float).copy()
        self.last_source = source
        prev = self.cube_est
        if cube is not None:
            self._raw_buf.append(cube)
            self._raw_buf = self._raw_buf[-5:]
            med = np.median(np.array(self._raw_buf), axis=0)
            self.cube_est = med if self.cube_est is None \
                else self.ema_alpha * med \
                + (1 - self.ema_alpha) * self.cube_est
        elif gripper_closed:
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            self.cube_est = E.tip_pos() + R @ E.GRASP_LOCAL
        if prev is not None and self.cube_est is not None:
            v = (self.cube_est - prev) * 20.0
            self.cube_vel = 0.7 * self.cube_vel + 0.3 * np.clip(
                v, -0.5, 0.5)
        if est_mono["target"] is not None:
            self.target_est = est_mono["target"] \
                if self.target_est is None else \
                0.5 * est_mono["target"] + 0.5 * self.target_est
        if est_mono["obstacles"]:
            self.obs_est = est_mono["obstacles"][:4]
        return self.cube_est, self.target_est, self.obs_est
