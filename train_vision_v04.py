"""笨笨 v0.4 视觉模型训练：合成俯视图像 -> 方块/目标区位置。

方案（PyTorch CPU 因网络无法下载，改用 sklearn）：
- MLP 神经网络：40×40×3 降采样图像 -> [cube_x, cube_y, cube_z, target_x, target_y]
- 颜色分割：蓝色方块/绿色目标区质心（亚像素），表观面积反推高度
- 融合：分割置信度高时用分割（更准），遮挡时用 MLP 兜底
训练数据为合成俯视图（见 vision_camera.py 的局限说明），
机械臂姿态取自 MuJoCo 仿真真实关节构型。
"""
import json
import os
import pickle
import time
import numpy as np
import mujoco
from PIL import Image
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import expert_grasp as E
import vision_camera as V

HERE = os.path.dirname(os.path.abspath(__file__))
ARM_BODIES = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]
DOWN = 40  # MLP 输入降采样边长


def arm_points():
    pts = [(0.0, 0.0, 0.03)]
    for n in ARM_BODIES:
        p = E.DATA.body(n).xpos
        pts.append((float(p[0]), float(p[1]), float(p[2])))
    return pts


def cube_yaw():
    q = E.DATA.qpos[9:13]  # wxyz
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                            1 - 2 * (q[2] ** 2 + q[3] ** 2)))


def sample_scene(rng):
    """随机场景：关节构型 + 方块 + 目标区，渲染俯视图。返回 (img, label, meta)。"""
    cube_xy, target = E.random_layout(rng)
    # 偶尔扩大方块范围，增强泛化
    if rng.random() < 0.25:
        cube_xy = np.array([rng.uniform(0.16, 0.38), rng.uniform(-0.20, 0.20)])
    mode = rng.random()
    if mode < 0.4:
        q = E.HOME + rng.normal(0, 0.28, 6)
    elif mode < 0.7:
        q = rng.uniform(E.Q_MIN, E.Q_MAX) * 0.65
        q[5] = rng.uniform(-0.1, 0.9)
    else:  # 臂伸向方块上方（抓取构型附近，遮挡最严重）
        q = np.array([np.arctan2(cube_xy[1], cube_xy[0]),
                      rng.uniform(-0.5, 0.2), rng.uniform(0.5, 1.3),
                      rng.uniform(-1.1, -0.2), rng.uniform(1.2, 1.9),
                      rng.uniform(-0.15, 0.85)])
    q = np.clip(q, E.Q_MIN, E.Q_MAX)
    E.reset_episode(cube_xy, rng=None)
    E.DATA.qpos[:6] = q
    E.DATA.ctrl[:6] = q
    mujoco.mj_forward(E.MODEL, E.DATA)
    tip = E.tip_pos()
    held = rng.random() < 0.30
    if held:  # 方块被夹起：位于末端附近，高度随末端
        cube = np.array([tip[0] + rng.normal(0, 0.012),
                         tip[1] + rng.normal(0, 0.012),
                         max(0.05, tip[2] - rng.uniform(0.03, 0.07))])
    else:
        cube = np.array([cube_xy[0], cube_xy[1], 0.018])
    yaw = rng.uniform(-0.8, 0.8)
    img = V.render_topdown(cube, yaw, target, arm_points(), tip, rng=rng)
    label = np.array([cube[0], cube[1], cube[2], target[0], target[1]])
    return img, label, held


def img_features(img):
    small = Image.fromarray(img).resize((DOWN, DOWN), Image.BILINEAR)
    return np.asarray(small, dtype=np.float32).ravel() / 255.0


def gen_dataset(n, seed):
    rng = np.random.default_rng(seed)
    X, Y, seg_xy, seg_area, seg_target, held = [], [], [], [], [], []
    for i in range(n):
        img, label, is_held = sample_scene(rng)
        X.append(img_features(img))
        Y.append(label)
        est, area = V.segment_cube(img)
        seg_xy.append(est if est is not None else np.array([np.nan, np.nan]))
        seg_area.append(area)
        test = V.segment_target(img)
        seg_target.append(test if test is not None else np.array([np.nan, np.nan]))
        held.append(is_held)
        if (i + 1) % 2000 == 0:
            print(f"生成 {i+1}/{n}", flush=True)
    return (np.array(X), np.array(Y), np.array(seg_xy), np.array(seg_area),
            np.array(seg_target), np.array(held))


def fuse(seg_xy, seg_area, mlp_pred):
    """分割置信度高用分割，否则用 MLP。返回融合 cube_xy 与是否用分割。"""
    expected = V.expected_cube_area(mlp_pred[2])
    ratio = seg_area / max(expected, 1)
    # 分割面积可信时直接信任分割（MLP 原始像素定位误差大，不做一致性否决）
    use_seg = (not np.isnan(seg_xy[0])) and ratio > 0.45
    return (seg_xy if use_seg else mlp_pred[:2]), use_seg


def evaluate(Y, seg_xy, seg_area, seg_target, mlp_pred, held):
    cube_true, target_true = Y[:, :2], Y[:, 3:]
    seg_err = np.linalg.norm(seg_xy - cube_true, axis=1)
    mlp_err = np.linalg.norm(mlp_pred[:, :2] - cube_true, axis=1)
    fused = np.array([fuse(seg_xy[i], seg_area[i], mlp_pred[i])[0]
                      for i in range(len(Y))])
    fused_err = np.linalg.norm(fused - cube_true, axis=1)
    tgt_seg_err = np.linalg.norm(seg_target - target_true, axis=1)
    tgt_mlp_err = np.linalg.norm(mlp_pred[:, 3:] - target_true, axis=1)
    z_err = np.abs(mlp_pred[:, 2] - Y[:, 2])
    # 遮挡子集：分割面积远小于预期
    expected = np.array([V.expected_cube_area(z) for z in Y[:, 2]])
    occluded = seg_area < 0.45 * expected
    cm = lambda a: float(np.nanmean(a) * 100)
    return {
        "cube_seg_mean_cm": cm(seg_err),
        "cube_mlp_mean_cm": cm(mlp_err),
        "cube_fused_mean_cm": cm(fused_err),
        "cube_fused_median_cm": float(np.median(fused_err) * 100),
        "cube_fused_p90_cm": float(np.percentile(fused_err, 90) * 100),
        "cube_z_mlp_mean_cm": cm(z_err),
        "target_seg_mean_cm": cm(tgt_seg_err),
        "target_mlp_mean_cm": cm(tgt_mlp_err),
        "occluded_frac": float(occluded.mean()),
        "cube_fused_occluded_mean_cm": cm(fused_err[occluded]) if occluded.any() else None,
        "cube_fused_visible_mean_cm": cm(fused_err[~occluded]),
        "held_frac": float(held.mean()),
        "cube_fused_held_mean_cm": cm(fused_err[held]),
        "cube_fused_table_mean_cm": cm(fused_err[~held]),
    }


def main():
    t0 = time.time()
    print("生成训练集 7000 张合成俯视图...", flush=True)
    Xtr, Ytr, *_ = gen_dataset(7000, seed=40)
    print("生成测试集 1500 张...", flush=True)
    Xte, Yte, seg_xy, seg_area, seg_target, held = gen_dataset(1500, seed=41)

    sx, sy = StandardScaler(), StandardScaler()
    print("训练 MLP 视觉模型 (256,128)...", flush=True)
    model = MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu",
                         solver="adam", learning_rate_init=1e-3,
                         max_iter=90, random_state=0, early_stopping=True,
                         batch_size=256)
    model.fit(sx.fit_transform(Xtr), sy.fit_transform(Ytr))
    pred = sy.inverse_transform(model.predict(sx.transform(Xte)))
    metrics = evaluate(Yte, seg_xy, seg_area, seg_target, pred, held)
    metrics.update({"train_n": 7000, "test_n": 1500,
                    "mlp_iters": int(model.n_iter_),
                    "train_seconds": round(time.time() - t0, 1)})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    with open(os.path.join(HERE, "vision_model_v0.4.pkl"), "wb") as f:
        pickle.dump({"model": model, "scaler_x": sx, "scaler_y": sy,
                     "down": DOWN}, f)
    with open(os.path.join(HERE, "vision_metrics_v0.4.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("已保存 vision_model_v0.4.pkl / vision_metrics_v0.4.json")


if __name__ == "__main__":
    main()
