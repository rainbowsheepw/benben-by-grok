"""v4 估计器标定：空中+桌面样本，包围盒/面积测距常数与偏差。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4
import layout_simple as L


def collect(mode, n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for ep in range(n):
        if mode == "air":
            ac = G.sample_air_cube(rng)
            cube_xy, target, obs = ac["pos"][:2], \
                np.array([0.30, 0.10]), []
        else:
            cube_xy, target, obs = L.simple_layout(rng)
            ac = None
        q = V.reset_v05(cube_xy, target, obs,
                        rng=np.random.default_rng(seed + ep))
        hold = G.AirHold(ac) if ac else None
        for _ in range(80):
            if hold:
                hold.apply()
            dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH)
            q = np.clip(q + dq, E.Q_MIN, E.Q_MAX)
            E.DATA.ctrl[:6] = q
            for _ in range(E.STEPS_PER_CTRL):
                if hold:
                    hold.apply(dt=E.MODEL.opt.timestep)
                mujoco.mj_step(E.MODEL, E.DATA)
        true = E.cube_pos()
        img = W4.render_v4(target, obs,
                           rng=np.random.default_rng(ep))
        m = W3._mask(img, "cube")
        nn = int(m.sum())
        cam, Rc = W3.camera_pose_v3()
        if nn >= 6:
            vs, us = np.nonzero(m)
            w = us.max() - us.min() + 1
            h = vs.max() - vs.min() + 1
            td = np.linalg.norm(true - cam)
            edge = us.min() <= 1 or vs.min() <= 1 \
                or us.max() >= 94 or vs.max() >= 94
            est4 = W4.estimate_v4(img, plane_fusion=False)["cube"]
            est3 = W3.estimate_v3(img, plane_fusion=False)["cube"]
            rows.append(dict(
                td=td, n=nn, w=w, h=h, edge=bool(edge),
                Smax=td * max(w, h) / W3.F_PX,
                Smean=td * (w + h) / 2 / W3.F_PX,
                K=td * np.sqrt(nn), fill=nn / (w * h),
                err4=(est4 - true) * 100 if est4 is not None
                else None,
                err3=(est3 - true) * 100 if est3 is not None
                else None))
        if hold:
            hold.release()
    return rows


if __name__ == "__main__":
    for mode, seed in (("air", 33000), ("table", 34000)):
        rows = collect(mode, 60, seed)
        for label, sel in (("all", rows),
                           ("noedge",
                            [r for r in rows if not r["edge"]])):
            print(mode, label, len(sel))
            for k in ("Smax", "Smean", "K", "fill"):
                a = np.array([r[k] for r in sel])
                print(" ", k, "med", round(float(np.median(a)), 4),
                      "p10/90", np.round(np.percentile(a, [10, 90]),
                                         4),
                      "cv", round(float(a.std() / a.mean()), 3))
            for k in ("err3", "err4"):
                e = np.array([r[k] for r in sel
                              if r[k] is not None])
                print(" ", k, "bias cm", np.round(e.mean(0), 2),
                      "mae", np.round(np.abs(e).mean(0), 2))
