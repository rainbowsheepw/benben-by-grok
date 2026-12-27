"""v0.5 断点续训：服务重启中断了 DAgger，从 BC 检查点继续。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import json
import pickle
import time
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import train_v05 as T

HERE = os.path.dirname(os.path.abspath(__file__))


def train_fast(X, Y):
    sx, sy = StandardScaler(), StandardScaler()
    Xs, Ys = sx.fit_transform(X), sy.fit_transform(Y)
    policy = MLPRegressor(hidden_layer_sizes=(256, 256), activation="relu",
                          solver="adam", learning_rate_init=1e-3,
                          max_iter=130, random_state=0, early_stopping=True,
                          batch_size=512)
    policy.fit(Xs, Ys)
    return policy, sx, sy


def main():
    t0 = time.time()
    data = np.load(os.path.join(HERE, "bc_dataset_v0.5.npz"))
    X, Y = data["X"], data["Y"]
    with open(os.path.join(HERE, "bc_policy_v0.5.pkl"), "rb") as f:
        b = pickle.load(f)
    policy, sx, sy = b["policy"], b["scaler_x"], b["scaler_y"]
    with open(os.path.join(HERE, "metrics_v0.5.json")) as f:
        metrics = json.load(f)
    best = (policy, sx, sy, metrics["bc"])
    print(f"从 BC 检查点续训，数据集 {X.shape[0]} 条", flush=True)
    for rnd in range(2):
        print(f"DAgger 第 {rnd+1} 轮采集...", flush=True)
        Xd, Yd = T.dagger_collect(policy, sx, sy, n=50, seed=240 + rnd)
        # DAgger 样本隔行下采样，控制重训规模
        Xd, Yd = Xd[::2], Yd[::2]
        X = np.vstack([X, Xd]); Y = np.vstack([Y, Yd])
        print(f"聚合 {X.shape[0]} 条，重训...", flush=True)
        policy, sx, sy = train_fast(X, Y)
        s = T.summary(T.evaluate(policy, sx, sy))
        print(f"DAgger 第 {rnd+1} 轮后: {s}", flush=True)
        metrics[f"dagger{rnd+1}"] = s
        metrics["dataset_size_after_dagger"] = int(X.shape[0])
        if s["place_rate"] >= best[3]["place_rate"]:
            best = (policy, sx, sy, s)
            metrics["best_round"] = rnd + 1
        T.save(best[0], best[1], best[2], metrics)
        np.savez(os.path.join(HERE, "bc_dataset_v0.5_dagger.npz"), X=X, Y=Y)
    print("消融：无安全滤波...", flush=True)
    metrics["ablation_no_safety"] = T.summary(
        T.evaluate(best[0], best[1], best[2], use_safety=False))
    print("泛化 seed=2027...", flush=True)
    metrics["generalization_seed2027"] = T.summary(
        T.evaluate(best[0], best[1], best[2], seed=2027))
    metrics["resume_minutes"] = (time.time() - t0) / 60
    T.save(best[0], best[1], best[2], metrics)
    print("最终指标:", json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
