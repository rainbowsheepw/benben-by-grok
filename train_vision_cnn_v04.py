"""笨笨 v0.4 视觉 CNN 训练（自写 NumPy CNN，见 cnn_numpy.py）。

输入 48×48×5（RGB + 蓝/绿掩码先验），输出 cube xyz + target xy。
与颜色分割融合：分割可信时用分割，遮挡时用 CNN。
"""
import json
import os
import pickle
import time
import numpy as np
from PIL import Image

import vision_camera as V
from cnn_numpy import VisionCNN, Adam
from train_vision_v04 import sample_scene, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 48


def cnn_features(img):
    small = np.asarray(Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR),
                       dtype=np.float32)
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    blue = ((b > 110) & (b - r > 55) & (b - g > 25)).astype(np.float32)
    green = ((g > 115) & (g - r > 45) & (g - b > 25)).astype(np.float32)
    x = np.stack([r / 255, g / 255, b / 255, blue, green])
    return x.astype(np.float32)


def gen(n, seed):
    rng = np.random.default_rng(seed)
    X, Y, seg_xy, seg_area, seg_target, held = [], [], [], [], [], []
    for i in range(n):
        img, label, is_held = sample_scene(rng)
        X.append(cnn_features(img))
        Y.append(label)
        est, area = V.segment_cube(img)
        seg_xy.append(est if est is not None else np.array([np.nan, np.nan]))
        seg_area.append(area)
        test = V.segment_target(img)
        seg_target.append(test if test is not None else np.array([np.nan, np.nan]))
        held.append(is_held)
        if (i + 1) % 2000 == 0:
            print(f"生成 {i+1}/{n}", flush=True)
    return (np.array(X), np.array(Y, dtype=np.float32), np.array(seg_xy),
            np.array(seg_area), np.array(seg_target), np.array(held))


def predict(net, X, y_mean, y_std, batch=256):
    outs = []
    for i in range(0, len(X), batch):
        outs.append(net.forward(X[i:i + batch]) * y_std + y_mean)
    return np.vstack(outs)


def main():
    t0 = time.time()
    cache = os.path.join(HERE, "vision_dataset_v0.4.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        Xtr, Ytr = d["Xtr"], d["Ytr"]
        Xte, Yte, seg_xy, seg_area, seg_target, held = \
            d["Xte"], d["Yte"], d["seg_xy"], d["seg_area"], d["seg_target"], d["held"]
        print("使用缓存数据集", flush=True)
    else:
        print("生成训练集 7000 / 测试集 1500...", flush=True)
        Xtr, Ytr, *_ = gen(7000, seed=40)
        Xte, Yte, seg_xy, seg_area, seg_target, held = gen(1500, seed=41)
        np.savez_compressed(cache, Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte,
                            seg_xy=seg_xy, seg_area=seg_area,
                            seg_target=seg_target, held=held)
    y_mean, y_std = Ytr.mean(axis=0), Ytr.std(axis=0)
    Ys = (Ytr - y_mean) / y_std

    net = VisionCNN(seed=0)
    opt = Adam(net.params(), lr=1.2e-3, wd=1e-4)
    rng = np.random.default_rng(0)
    best = None
    for epoch in range(20):
        if epoch == 14:
            opt.lr = 4e-4
        perm = rng.permutation(len(Xtr))
        losses = []
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]
            out = net.forward(Xtr[idx])
            err = out - Ys[idx]
            losses.append(float(np.mean(err ** 2)))
            net.backward((2 * err / err.size).astype(np.float32))
            grads = []
            for layer in net.layers:
                grads += [layer.dW, layer.db]
            opt.step(grads)
        if epoch % 2 == 1 or epoch == 19:
            pred = predict(net, Xte, y_mean, y_std)
            m = evaluate(Yte, seg_xy, seg_area, seg_target, pred, held)
            print(f"epoch {epoch+1} loss {np.mean(losses):.4f} "
                  f"CNN cube {m['cube_mlp_mean_cm']:.2f}cm "
                  f"fused {m['cube_fused_mean_cm']:.2f}cm "
                  f"occluded {m['cube_fused_occluded_mean_cm']:.2f}cm",
                  flush=True)
            if best is None or m["cube_fused_mean_cm"] < best[0]:
                best = (m["cube_fused_mean_cm"], net.state_dict(), m)
    _, state, metrics = best
    metrics.update({"train_n": 7000, "test_n": 1500, "model": "numpy_cnn",
                    "train_seconds": round(time.time() - t0, 1),
                    "note": "cube_mlp_* 字段为 CNN 指标（复用评估函数命名）"})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    with open(os.path.join(HERE, "vision_model_v0.4.pkl"), "wb") as f:
        pickle.dump({"cnn_state": state, "y_mean": y_mean, "y_std": y_std,
                     "size": SIZE}, f)
    with open(os.path.join(HERE, "vision_metrics_v0.4.json"), "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("已保存 vision_model_v0.4.pkl (CNN) / vision_metrics_v0.4.json")


if __name__ == "__main__":
    main()
