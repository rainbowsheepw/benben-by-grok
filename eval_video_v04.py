"""笨笨 v0.4 演示视频：左=3D 仿真视角，右=俯视相机画面。

右图红叉 = 视觉估计的方块位置，白圈 = 真值（仅演示标注，
策略本身只用红叉的估计值）。两次自主抓取搬运，策略为 v0.3
模型不变，观测中的方块/目标坐标全部来自视觉。
"""
import os
import pickle
import numpy as np
import mujoco
import imageio.v2 as imageio

import expert_grasp as E
import vision_camera as V
from eval_v04 import run_policy_v04

HERE = os.path.dirname(os.path.abspath(__file__))


def mesh_points():
    rng = np.random.default_rng(0)
    geoms = []
    for i in range(E.MODEL.ngeom):
        if E.MODEL.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = E.MODEL.geom_dataid[i]
        start, num = E.MODEL.mesh_vertadr[mid], E.MODEL.mesh_vertnum[mid]
        verts = E.MODEL.mesh_vert[start:start + num]
        if len(verts) > 500:
            verts = verts[rng.choice(len(verts), 500, replace=False)]
        mat = E.MODEL.geom_matid[i]
        color = E.MODEL.mat_rgba[mat][:3] if mat >= 0 else np.array([0.6] * 3)
        geoms.append((i, verts, color))
    return geoms


def render(states, geoms, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10, 4.8), dpi=90)
    ax = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)
    gx, gy = np.meshgrid(np.linspace(-0.1, 0.45, 8), np.linspace(-0.35, 0.35, 8))
    frames = []
    for s in states:
        ax.clear()
        ax.plot_surface(gx, gy, np.zeros_like(gx), color="#dfe3e8", alpha=0.5,
                        linewidth=0.3, edgecolor="#b9c0c9")
        th = np.linspace(0, 2 * np.pi, 40)
        ax.plot(target[0] + 0.045 * np.cos(th), target[1] + 0.045 * np.sin(th),
                np.full_like(th, 0.003), color="#22aa55", lw=3)
        for gi, verts, color in geoms:
            world = verts @ s["geom_xmat"][gi].reshape(3, 3).T + s["geom_xpos"][gi]
            ax.scatter(world[:, 0], world[:, 1], world[:, 2], s=2.0,
                       color=color, alpha=0.9, linewidths=0)
        c, h = s["cube"], 0.018
        v = np.array([[c[0] + dx, c[1] + dy, c[2] + dz] for dx in (-h, h)
                      for dy in (-h, h) for dz in (-h, h)])
        faces = [[v[j] for j in idx] for idx in
                 [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                  (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]]
        ax.add_collection3d(Poly3DCollection(faces, facecolors="#1a9be0",
                                             edgecolors="#0d5a82", alpha=0.95))
        ax.set_title(f"Benben v0.4 vision policy  stage={s['stage_name']}",
                     fontsize=10)
        ax.set_xlim(-0.1, 0.45); ax.set_ylim(-0.35, 0.35); ax.set_zlim(0, 0.38)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.view_init(elev=20, azim=-55)
        ax.set_box_aspect((0.55, 0.7, 0.38))

        ax2.clear()
        ax2.imshow(s["img"], extent=[V.X_MIN, V.X_MAX, V.Y_MIN, V.Y_MAX],
                   origin="upper", aspect="equal")
        # imshow extent with origin upper flips y; draw markers in data coords
        ax2.plot(s["cube"][0], s["cube"][1], "wo", ms=11, mfc="none", mew=1.6,
                 label="true (demo only)")
        ax2.plot(s["est"][0], s["est"][1], "rx", ms=11, mew=2.2,
                 label="vision estimate")
        ax2.set_xlim(V.X_MIN, V.X_MAX)
        ax2.set_ylim(V.Y_MAX, V.Y_MIN)
        ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)")
        ax2.set_title("top-down camera (synthetic)", fontsize=10)
        ax2.legend(loc="lower left", fontsize=7)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return frames


def main():
    with open(os.path.join(HERE, "bc_policy_v0.3.pkl"), "rb") as f:
        b = pickle.load(f)
    layouts = [(np.array([0.27, -0.06]), np.array([0.27, 0.13])),
               (np.array([0.25, 0.10]), np.array([0.30, -0.12]))]
    all_frames = []
    geoms = mesh_points()
    for cube_xy, target in layouts:
        states = []

        def record(step, stage, dq, est, cube_est):
            if step % 3 == 0 and est.last_img is not None:
                states.append({
                    "stage_name": E.Expert.STAGES[stage],
                    "cube": E.cube_pos(),
                    "est": cube_est.copy(),
                    "img": est.last_img.copy(),
                    "geom_xpos": E.DATA.geom_xpos.copy(),
                    "geom_xmat": E.DATA.geom_xmat.copy(),
                })

        r = run_policy_v04(b["policy"], b["scaler_x"], b["scaler_y"],
                           cube_xy, target, rng=np.random.default_rng(5),
                           record=record, vision_seed=888)
        print(f"cube={cube_xy} target={target} lifted={r['lifted']} "
              f"placed={r['placed']} err={r['place_err']:.3f} "
              f"est_err={r['cube_est_err_mean']*100:.2f}cm")
        all_frames.extend(render(states, geoms, target))
    out = os.path.join(HERE, "benben_v0.4_demo.mp4")
    imageio.mimsave(out, all_frames, fps=20, macro_block_size=16)
    print(f"输出 {out} ({len(all_frames)} 帧)")


if __name__ == "__main__":
    main()
