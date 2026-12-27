"""笨笨 Sim2Real 域随机化（相机 v3 版，参数范围同 v2 版）（用户 2026-12-25 要求：贴近现实、最终真机部署）。

按真实 SO-101 / 桌面环境参数范围随机化，训练与扰动评估共用：
物理：方块边长 30-42mm、质量 20-60g、方块摩擦 1.5-4.0
  （4.0 为橡胶垫等效上限）、桌面摩擦 0.6-1.4、障碍摩擦 0.5-1.2、
  舵机 kp 增益 0.8-1.2x（STS3215 个体/电压差异）、关节阻尼 0.7-1.4x。
控制：指令延迟 0-2 个控制步（0-100ms，USB+舵机响应）、
  动作噪声 sigma=0.002 rad、关节标定偏置 +-0.01 rad、
  齿轮回差近似 0-0.008 rad（换向死区）。
视觉（渲染扰动、估计器保持名义标定，模拟真实标定误差）：
  相机位姿平移 +-5mm、倾角 +-3deg、FOV 70-86deg（名义 78）、
  径向畸变 k1 -0.15..0.05、颜色/光照通道增益 0.75-1.15、
  图像噪声由渲染器自带。分辨率 96x96 为合成降采样，
  真机相机（常见 640x480/1280x720）需真实图像重训估计器。
观测只用腕部视觉估计+本体感知，无仿真特权信息（专家标签除外，
DAgger 标准做法）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import numpy as np
import mujoco
import expert_grasp as E
import wrist_camera_v3 as W2

DR_RANGES = {
    "cube_size_mm": [30, 42], "cube_mass_g": [20, 60],
    "cube_friction": [1.5, 4.0], "floor_friction": [0.6, 1.4],
    "obstacle_friction": [0.5, 1.2], "servo_kp_scale": [0.8, 1.2],
    "joint_damping_scale": [0.7, 1.4],
    "ctrl_delay_steps_20hz": [0, 2], "action_noise_rad": 0.002,
    "joint_bias_rad": 0.01, "backlash_rad": [0, 0.008],
    "camera_pos_err_mm": 5, "camera_tilt_err_deg": 3,
    "camera_fov_deg": [70, 86], "camera_k1": [-0.15, 0.05],
    "color_gain": [0.75, 1.15],
}

_NOMINAL = None


def _nominal():
    global _NOMINAL
    if _NOMINAL is None:
        m = E.MODEL
        cube_gid = m.geom("cube_geom").id
        _NOMINAL = {
            "cube_gid": cube_gid,
            "cube_size": m.geom_size[cube_gid].copy(),
            "cube_body": m.body("cube").id,
            "cube_mass": float(m.body_mass[m.body("cube").id]),
            "cube_friction": m.geom_friction[cube_gid].copy(),
            "floor_friction": m.geom_friction[0].copy(),
            "gainprm": m.actuator_gainprm.copy(),
            "biasprm": m.actuator_biasprm.copy(),
            "damping": m.dof_damping.copy(),
            "cam_local": W2.CAM_LOCAL_V3.copy(),
            "tilt": W2.EXTRA_TILT_DEG, "f_px": W2.F_PX,
            "colors": dict(W2.COLORS),
        }
    return _NOMINAL


def sample_dr(rng):
    return {
        "cube_half": rng.uniform(0.015, 0.021),
        "cube_mass": rng.uniform(0.020, 0.060),
        "cube_friction": rng.uniform(1.5, 4.0),
        "floor_friction": rng.uniform(0.6, 1.4),
        "obstacle_friction": rng.uniform(0.5, 1.2),
        "kp_scale": rng.uniform(0.8, 1.2),
        "damping_scale": rng.uniform(0.7, 1.4),
        "delay": int(rng.integers(0, 3)),
        "joint_bias": rng.uniform(-0.01, 0.01, 6),
        "backlash": rng.uniform(0, 0.008),
        "cam_pos_err": rng.uniform(-0.005, 0.005, 3),
        "cam_tilt_err": rng.uniform(-3, 3),
        "fov": rng.uniform(70, 86),
        "k1": rng.uniform(-0.15, 0.05),
        "color_gain": rng.uniform(0.75, 1.15, 3),
    }


def apply_physics(dr):
    nom, m = _nominal(), E.MODEL
    gid = nom["cube_gid"]
    m.geom_size[gid] = dr["cube_half"]
    m.body_mass[nom["cube_body"]] = dr["cube_mass"]
    m.geom_friction[gid] = [dr["cube_friction"], 0.1, 0.005]
    m.geom_friction[0] = [dr["floor_friction"], 0.05, 0.001]
    for i in range(4):
        og = m.geom(f"obstacle_{i}").id
        m.geom_friction[og] = [dr["obstacle_friction"], 0.05, 0.001]
    m.actuator_gainprm[:] = nom["gainprm"]
    m.actuator_biasprm[:] = nom["biasprm"]
    m.actuator_gainprm[:, 0] *= dr["kp_scale"]
    m.actuator_biasprm[:, 1] *= dr["kp_scale"]
    m.dof_damping[:] = nom["damping"] * dr["damping_scale"]
    mujoco.mj_setConst(m, E.DATA)


def restore_physics():
    nom, m = _nominal(), E.MODEL
    gid = nom["cube_gid"]
    m.geom_size[gid] = nom["cube_size"]
    m.body_mass[nom["cube_body"]] = nom["cube_mass"]
    m.geom_friction[gid] = nom["cube_friction"]
    m.geom_friction[0] = nom["floor_friction"]
    m.actuator_gainprm[:] = nom["gainprm"]
    m.actuator_biasprm[:] = nom["biasprm"]
    m.dof_damping[:] = nom["damping"]
    mujoco.mj_setConst(m, E.DATA)


def _distort(img, k1):
    if abs(k1) < 1e-3:
        return img
    from scipy import ndimage
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    xn, yn = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    r2 = xn ** 2 + yn ** 2
    scale = 1 + k1 * r2
    src_x = w / 2 + xn * scale * (w / 2)
    src_y = h / 2 + yn * scale * (h / 2)
    out = np.empty_like(img)
    for ch in range(3):
        out[:, :, ch] = ndimage.map_coordinates(
            img[:, :, ch].astype(float), [src_y, src_x],
            order=1, mode="nearest")
    return out.astype(np.uint8)


class VisionTrackerDR:
    """腕部视觉跟踪 + 域随机化：渲染用扰动参数，估计用名义标定。"""

    def __init__(self, target_zone, obstacles, dr=None):
        self.target_zone = np.asarray(target_zone, dtype=float)
        self.obstacles = obstacles
        self.dr = dr
        self.cube_est = None
        self.target_est = None
        self.obs_est = []
        self.cube_vel = np.zeros(3)
        self.rng = np.random.default_rng(7)
        self.last_img = None

    def update(self, gripper_closed=False):
        nom = _nominal()
        if self.dr is not None:
            W2.CAM_LOCAL_V3 = nom["cam_local"] + self.dr["cam_pos_err"]
            W2.EXTRA_TILT_DEG = nom["tilt"] + self.dr["cam_tilt_err"]
            W2.F_PX = (W2.IMG / 2) / np.tan(np.radians(self.dr["fov"] / 2))
            W2.COLORS = {k: tuple(np.clip(np.array(v) * self.dr["color_gain"],
                                           0, 1))
                         for k, v in nom["colors"].items()}
        try:
            img = W2.render_v3(self.target_zone, self.obstacles, rng=self.rng)
        finally:
            W2.CAM_LOCAL_V3 = nom["cam_local"]
            W2.EXTRA_TILT_DEG = nom["tilt"]
            W2.F_PX = nom["f_px"]
            W2.COLORS = dict(nom["colors"])
        if self.dr is not None:
            img = _distort(img, self.dr["k1"])
        self.last_img = img
        est = W2.estimate_v3(img)
        prev = self.cube_est
        if est["cube"] is not None:
            self.cube_est = est["cube"] if self.cube_est is None else \
                0.55 * est["cube"] + 0.45 * self.cube_est
        elif gripper_closed:
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            self.cube_est = E.tip_pos() + R @ E.GRASP_LOCAL
        if prev is not None and self.cube_est is not None:
            v = (self.cube_est - prev) * 20.0
            self.cube_vel = 0.7 * self.cube_vel + 0.3 * np.clip(v, -0.5, 0.5)
        if est["target"] is not None:
            self.target_est = est["target"] if self.target_est is None else \
                0.5 * est["target"] + 0.5 * self.target_est
        if est["obstacles"]:
            self.obs_est = est["obstacles"][:4]
        return self.cube_est, self.target_est, self.obs_est
