"""笨笨 v0.5 演示：腕部视觉 + 避障策略自主抓取搬运（3D + 腕部画面）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05.xml")
import pickle
import numpy as np
import mujoco
import imageio.v2 as imageio
import expert_grasp as E
import env_v05 as V
from train_v05 import run_policy

HERE = os.path.dirname(os.path.abspath(__file__))


def render(frames_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(10, 4.8), dpi=100)
    ax = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.5, 8), np.linspace(-0.35, 0.35, 8))
    out = []
    for s in frames_data:
        ax.clear(); ax2.clear()
        ax.plot_surface(gx, gy, np.zeros_like(gx), color="#dfe3e8", alpha=0.5,
                        linewidth=0.3, edgecolor="#b9c0c9")
        # 障碍物
        for o in s["obstacles"]:
            c = np.array([o["xy"][0], o["xy"][1], o["h"] / 2])
            h = np.array([o["r"], o["r"] * 0.85, o["h"] / 2])
            v = np.array([[c[0]+dx*h[0], c[1]+dy*h[1], c[2]+dz*h[2]]
                          for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)])
            faces = [[v[j] for j in idx] for idx in
                     [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]]
            ax.add_collection3d(Poly3DCollection(
                faces, facecolors="#f2731a", edgecolors="#8a3d05", alpha=0.85))
        # 目标区 + 方块
        th = np.linspace(0, 2*np.pi, 40)
        ax.plot(s["target"][0] + 0.045*np.cos(th), s["target"][1] + 0.045*np.sin(th),
                np.full_like(th, 0.004), color="#1faa4d", lw=3)
        c, hh = s["cube"], 0.018
        v = np.array([[c[0]+dx, c[1]+dy, c[2]+dz] for dx in (-hh, hh)
                      for dy in (-hh, hh) for dz in (-hh, hh)])
        faces = [[v[j] for j in idx] for idx in
                 [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]]
        ax.add_collection3d(Poly3DCollection(faces, facecolors="#1a9be0",
                                             edgecolors="#0d5a82", alpha=0.95))
        chain = np.vstack([[0, 0, 0.02], s["chain"], s["tip"]])
        ax.plot(chain[:, 0], chain[:, 1], chain[:, 2], color="#333333", lw=5,
                solid_capstyle="round")
        ax.scatter(chain[:, 0], chain[:, 1], chain[:, 2], s=36, color="#f2c20d",
                   edgecolors="#333333", zorder=5)
        ax.set_title(f"Benben v0.5 obstacle scene  stage={s['stage']}", fontsize=11)
        ax.set_xlim(-0.05, 0.5); ax.set_ylim(-0.35, 0.35); ax.set_zlim(0, 0.4)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.view_init(elev=22, azim=-55)
        ax.set_box_aspect((0.55, 0.7, 0.4))
        if s["img"] is not None:
            ax2.imshow(s["img"])
        ax2.set_title("wrist camera (only camera)", fontsize=11)
        ax2.axis("off")
        fig.tight_layout()
        fig.canvas.draw()
        out.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return out


def main():
    with open(os.path.join(HERE, "bc_policy_v0.5.pkl"), "rb") as f:
        b = pickle.load(f)
    policy, sx, sy = b["policy"], b["scaler_x"], b["scaler_y"]
    rng = np.random.default_rng(999)
    layouts = [V.random_layout_v05(rng) for _ in range(50)]
    frames = []
    # 挑前 2 个布局完整演示（如实，不挑成功集之外的修饰）
    for ep in range(2):
        cube_xy, target, obstacles = layouts[ep]
        def record(step, stage, dq, tracker, vision, o):
            if step % 3 == 0:
                frames.append({
                    "stage": V.ExpertV05.STAGES[stage],
                    "obstacles": obstacles, "target": target,
                    "cube": E.cube_pos(),
                    "chain": np.array([E.DATA.body(n).xpos.copy() for n in
                                       ("shoulder", "upper_arm", "lower_arm",
                                        "wrist", "gripper")]),
                    "tip": E.tip_pos(),
                    "img": vision.last_img,
                })
        r = run_policy(policy, sx, sy, cube_xy, target, obstacles,
                       rng=np.random.default_rng(5000 + ep), record=record)
        print(f"演示集 {ep}: 抓取={r['lifted']} 搬运={r['placed']} "
              f"放置误差={r['place_err']*100:.1f}cm 碰撞步={r['collision_steps']}")
    imgs = render(frames)
    out = os.path.join(HERE, "benben_v0.5_demo.mp4")
    imageio.mimsave(out, imgs, fps=15, macro_block_size=16)
    print(f"输出 {out} ({len(imgs)} 帧)")


if __name__ == "__main__":
    main()
