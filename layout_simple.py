"""笨笨简单可解避障场景生成（用户 2026-12-25 要求）。

原则：避障场景不能生成无法避开的布局；现阶段先简单，避障能力
适中即可，优先恢复搬运与低接触率。

可解性约束（几何层）：
- 障碍 1-3 个（课程式），高度 5-12cm，半径 2-3cm；
- 距方块/目标区 >=15cm，不封死下探/放置接近通道；
- 障碍间距 >=12cm，留机械臂+方块通过净空；
- 不压在方块->目标区搬运走廊中心线上（投影段内距线段 >=7.5cm），
  保证存在直达/微绕可行路径，不把工作区隔断；
- 距基座 >=15cm。
验证层：评估布局生成后用避障专家实跑，专家放置成功且接触步
<25 才保留，记录尝试数/不可解剔除比例。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import numpy as np
import expert_grasp as E
import env_v05 as V

# 课程难度：(障碍数范围, 高度上限)
DIFFICULTY = {
    1: ((1, 2), 0.10),
    2: ((1, 3), 0.12),
    3: ((2, 3), 0.12),
    4: ((2, 3), 0.12),
    5: ((2, 3), 0.12),
}
_current = {"level": 2}


def set_level(level):
    _current["level"] = level


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return np.linalg.norm(a + t * ab - p), t


def simple_layout(rng, n_obstacles=None, level=None):
    (n_lo, n_hi), h_max = DIFFICULTY[level or _current["level"]]
    cube_xy, target = E.random_layout(rng)
    if n_obstacles is None:
        n_obstacles = int(rng.integers(n_lo, n_hi + 1))
    obstacles, tries = [], 0
    while len(obstacles) < n_obstacles and tries < 500:
        tries += 1
        c = np.array([rng.uniform(0.14, 0.40), rng.uniform(-0.22, 0.22)])
        if np.linalg.norm(c) < 0.15 or np.linalg.norm(c) > 0.42:
            continue
        if np.linalg.norm(c - cube_xy) < 0.15:
            continue
        if np.linalg.norm(c - target) < 0.15:
            continue
        d_seg, t = _seg_dist(c, cube_xy, target)
        if 0.08 < t < 0.92 and d_seg < 0.075:
            continue  # 不封死搬运走廊
        if any(np.linalg.norm(c - o["xy"]) < 0.12 for o in obstacles):
            continue
        h = float(rng.uniform(0.05, h_max))
        r = float(rng.uniform(0.020, 0.030))
        obstacles.append({"xy": c, "h": h, "r": r,
                          "type": V.OBS_TYPES[len(obstacles)]})
    return cube_xy, target, obstacles


def verified_layouts(seed, n=50, level=3, expert_params=None):
    """生成专家验证可解的评估布局，返回 (layouts, 尝试数)。"""
    rng = np.random.default_rng(seed)
    layouts, attempts = [], 0
    while len(layouts) < n and attempts < n * 4:
        attempts += 1
        c, t, o = simple_layout(rng, level=level)
        r = V.run_expert_v05(c, t, o,
                             rng=np.random.default_rng(31000 + attempts),
                             avoid=True, params=expert_params)
        if r["placed"] and r["collision_steps"] < 25:
            layouts.append((c, t, o))
    return layouts, attempts
