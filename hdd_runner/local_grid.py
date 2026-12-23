"""局部地面估计。投影只描述相对位置，不假定相机内参和游戏世界坐标。"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

import cv2
import numpy as np

from .ground import TOP, measure
from .schema import Passage

# 近似平地的逆透视采样。格子离角色越远，画面占用越小。
# 以脚下为原点，保留左右各 13 格、前方 16 格。墙后的区域仍属未知。
_Z, _X = np.mgrid[0:17, -13:14]
_SCALE = 7 / (7 + _Z)
# 限制近处视野在真实画幅内。保留实际采样坐标来追溯遮挡，边界不复制成虚假道路。
_SPACING = np.minimum(900 / 13, 100 * _SCALE)
_U = 960 + _SPACING * _X
_V = 300 + 590 * _SCALE
_V[:3] = np.array([942, 875, 783])[:, None]
_SAMPLE = ((_V / 6).round().astype(int) - TOP, (_U / 6).round().astype(int))
_OUT = (_U < 45) | (_U > 1875)
# 只用于比较两侧开口，不再把中央或两个下角从模型里删掉。
_SHOULDERS = abs(_U - 960) < 180
_RAY_Z = np.arange(17)[:, None, None]
_RAY_X = np.clip(
    np.rint(13 + (_U - 960)[None, :, :] / _SPACING[:, None, :1]), 0, 26
).astype(int)


@dataclass(frozen=True)
class LocalMap:
    passage: Passage
    # 从下往上按深度排列。显示时第 0 行在下方。
    # 0 未知、1 估计可走、2 疑似障碍、3 边界不明、4 推断地面、5 不可直达
    state: np.ndarray
    left: tuple
    right: tuple
    # 同一帧的透视代价与边缘，仅用于画线。不会保存原始截图。
    front: np.ndarray | None
    # 只向路面评分传递遮挡位置，避免它另行裁掉一块正常路面。
    excluded: np.ndarray | None = None
    # 脚边连通地面。无论是否打开悬浮窗，近路、远路和绕障都使用这一份结果。
    reachable: np.ndarray | None = None


def _occluded(grid, mask=None):
    if mask is None:
        mask = _OUT
    solid = (grid >= 0.77) & ~(mask | _OUT) & (_Z >= 2)
    seen = solid[_RAY_Z, _RAY_X] & (_RAY_Z < _Z)
    # 至少两格连续高风险，避免单个路面接缝把远处都遮掉。
    return (seen[:-1] & seen[1:]).any(axis=0)


def _structure(gray):
    """分离纵向立面与斜向护栏。仅接受在人物外侧且有多条边支撑的走势。"""
    walls = np.zeros_like(gray)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(gray)[0]
    if lines is None:
        return walls, 0, False
    slopes = [[], []]
    for a, b, c, d in np.rint(lines.reshape(-1, 4)).astype(int).tolist():
        if a > c:
            a, b, c, d = c, d, a, b
        x, y, u, v = a * 3, b * 3 + 309, c * 3, d * 3 + 309
        cx = (x + u) // 2
        # 悬浮窗没有原始像素时，忽略遮罩造成的人工边界。
        if (
            gray[
                max(0, (b + d) // 2 - 2) : (b + d) // 2 + 3,
                max(0, (a + c) // 2 - 2) : (a + c) // 2 + 3,
            ]
            < 3
        ).mean() > 0.14:
            continue
        if abs(cx - 960) < 154:
            continue
        if abs(v - y) >= 100 and u - x < 0.25 * abs(v - y) and max(y, v) > 525:
            # 延伸至立面底部。垂直边可把与地板颜色相同的墙从地面中分开。
            cv2.line(walls, (a, b), (c, d), 255, 17)
        if u - x < 108 or min(y, v) < 470 or max(y, v) > 850:
            continue
        m = (v - y) / (u - x)
        cross = y + m * (960 - x)
        if 0.075 <= abs(m) <= 0.56 and 520 <= cross <= 820:
            slopes[int(m > 0)].append((cx, cross, min(380, u - x)))

    # 比较斜边在两侧的延伸。仅在一侧出现的纹理、对称箱沿不当作跨屏斜栏。
    def support(group):
        return max(
            (sum(w for _, y, w in group if abs(y - h) < 88) for _, h, _ in group),
            default=0,
        )

    neg, pos = map(support, slopes)
    rail = 0
    for sign, group, own, other in (
        (-1, slopes[0], neg, pos),
        (1, slopes[1], pos, neg),
    ):
        if (
            own >= 440
            and own > 1.75 * other
            and any(
                (x - 960) * (u - 960) < 0 and abs(h - k) < 88
                for x, h, _ in group
                for u, k, _ in group
            )
        ):
            rail = -sign  # 向右下倾斜时，向左前走
    # 左右各有数道向外下倾的短边，可能是可破坏箱体。
    box = (
        min(neg, pos) >= 165
        and any(x < 960 for x, _, _ in slopes[0])
        and any(x > 960 for x, _, _ in slopes[1])
    )
    return walls, rail, bool(box)


def _terrain(rgb, history, stamp):
    small = cv2.resize(rgb[309:918], (640, 203), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if gray.std() < 3:
        return None
    walls, rail, box = _structure(gray)
    walls = cv2.resize(walls, (320, 102), interpolation=cv2.INTER_AREA)
    g = measure(rgb, walls, history, stamp)
    if g is None:
        return None
    u, v = (_U / 6).astype("f"), (_V / 6 - TOP).astype("f")
    raw = cv2.remap(g.risk, u, v, cv2.INTER_LINEAR)
    source = cv2.remap(g.source, u, v, cv2.INTER_NEAREST)
    # 人物有宽度。膨胀前方的风险，避免把窄缝当入口。
    grid = 0.60 * raw + 0.40 * cv2.dilate(raw, np.ones((3, 5), np.uint8))
    grid[_OUT] = 1.0
    return g, grid, source, rail, box


def _path(grid, sign, trace=None, reachable=None):
    """在假设中心已碰壁的前提下，找一条绕出人物遮挡区、通向可见远地的低代价路径。"""
    # 用 Dijkstra 算法在每侧独立求解，允许先纯侧移，给窄口和贴边留出角色宽度。
    half = grid[:, 13::sign]
    # 角色转弯需要空间。窄缝中间的一根低代价细线并不能保证能走进去。
    near = float(half[2:8, 3:10].mean())
    cost = (1 + 9 * half**2).tolist()
    allowed = reachable[:, 13::sign].tolist() if reachable is not None else None
    best = {(0, 0): 0.0}
    came = {}
    queue = [(0.0, 0, 0)]
    while queue:
        d, z, x = heappop(queue)
        if d != best[z, x]:
            continue
        if z == 16:
            break
        for dz, dx in ((1, 0), (1, 1), (0, 1), (1, -1)):
            r, k = z + dz, x + dx
            if k < 0 or k > 13 or (r >= 3 and k < 3) or (r >= 7 and k < 5):
                continue
            # 不穿过不可达格。对角移动至少要能从一边绕过格角。
            if allowed is not None and (
                not allowed[r][k]
                or (dz and dx and not (allowed[z][k] or allowed[r][x]))
            ):
                continue
            new = d + cost[r][k] * (1.414 if dx and dz else 1)
            if new < best.get((r, k), 1e6):
                best[r, k] = new
                came[r, k] = z, x
                heappush(queue, (new, r, k))
    else:
        # 画面只看到半条路时，在连通区内止步。未探明的距离计入成本，不画穿墙路线。
        z, x = min(best, key=lambda point: (-point[0], best[point]))
        d = best[z, x] + (16 - z) * 8
    route = []
    while z or x:
        route.append((z, x))
        z, x = came[z, x]
    route.reverse()
    if trace is not None:
        trace.extend((13 + sign * x, z) for z, x in route)
    return (
        round(d + 46 * near, 2),
        sum(z == 0 for z, x in route),
        round(near * 100),
    )


def _near_opening(grid, mask=_SHOULDERS) -> int:
    """只比较紧邻人物的可见空隙。要求从脚旁到中段能连续通过至少两格宽。"""

    # 每行只允许向相邻列偏移一格。用全程最窄处计费，防止越过挡板选到墙后的空地。
    def bottleneck(sign):
        cost = None
        for z in range(2, 7):
            row = grid[z, 13::sign]
            visible = ~mask[z, 13::sign]
            risk = np.maximum(row[:-1], row[1:])
            allowed = visible[:-1] & visible[1:]
            first = int(np.argmax(visible))
            allowed[first + (2 if z == 2 else 4) :] = False
            risk = np.where(allowed, risk, 1.0)
            if cost is not None:
                prev = np.pad(cost, 1, constant_values=1.0)
                reach = np.minimum(np.minimum(prev[:-2], prev[1:-1]), prev[2:])
                risk = np.maximum(reach, risk)
            cost = risk
        return float(cost.min())

    left, right = bottleneck(-1), bottleneck(1)
    if min(left, right) > 0.56 or abs(left - right) < 0.13:
        return 0
    return round((left - right) * 100)


def _classes(risk, source):
    state = np.where(risk >= 0.69, 2, np.where(risk <= 0.46, 1, 3)).astype("uint8")
    state[(source >= 2) & (state == 1)] = 4
    state[(source >= 2) & (state == 2)] = 5
    state[source == 0] = 0
    return state


def _surface(g, risk, source, sample=...):
    layer = _classes(risk, source)
    if g.floor is not None:
        reachable = g.floor.reachable[sample]
        hard = g.floor.boundary[sample]
        # 断开的同色区域不等于实际墙体。斜纹红表示暂不可达，实色红表示观测到障碍。
        layer[(source > 0) & ~reachable & ~hard] = 5
        layer[(source == 3) & ~reachable & ~hard] = 0
        layer[hard] = 2
        layer[reachable] = np.where(source[reachable] == 1, 1, 4)
    return layer


def _front(g):
    layer = _surface(g, g.risk, g.source)
    edges = cv2.Canny(cv2.GaussianBlur(g.gray, (3, 3), 0), 19, 46)
    edges[g.source != 1] = 0
    if g.stop_y:
        y = g.stop_y - TOP
        layer[:y][layer[:y] != 2] = 5
        layer[y - 2 : y + 1] = 2
    return np.stack(
        [
            cv2.resize(layer, (320, 102), interpolation=cv2.INTER_NEAREST),
            cv2.resize(edges, (320, 102), interpolation=cv2.INTER_AREA),
        ],
        axis=2,
    )


def local_map(rgb, *, draw=False, history=None, stamp=None) -> LocalMap | None:
    scene = _terrain(rgb, history, stamp)
    if scene is None:
        if history is not None:
            history.clear()
        return None
    g, grid, source, rail, box = scene
    hidden = _occluded(grid, source != 1)
    grid[hidden] = np.maximum(grid[hidden], 0.62)
    state = _surface(g, grid, source, _SAMPLE)
    state[hidden & (state != 2)] = 5
    state[_OUT] = 0
    paths = [], []
    if g.stop_y:
        # 横挡前的两侧仍可试走。后面即使有同色地面也不能从当前位置直接到达。
        beyond = _V / 6 <= g.stop_y
        state[beyond & (state != 2)] = 5
        state[np.flatnonzero(beyond[:, 13])[0], :] = 2
        grid[beyond] = 1.0
        left, right = [
            (round(100 + float(grid[:2, 13::sign].mean()) * 40, 2), 2, 100)
            for sign in (-1, 1)
        ]
        opening = 0
    else:
        allowed = np.isin(state, (1, 4))
        if g.floor is not None:
            grid[~allowed] = np.maximum(grid[~allowed], 0.74)
        left, right = [
            _path(grid, sign, trace, allowed) for sign, trace in zip((-1, 1), paths)
        ]
        opening = _near_opening(grid, _SHOULDERS | (source == 0))
    passage = Passage(
        left[0],
        right[0],
        left[1],
        right[1],
        left[2],
        right[2],
        rail,
        box,
        opening,
        bool(g.stop_y),
        g.escape,
    )
    excluded = np.zeros((180, 320), bool)
    excluded[TOP : TOP + len(g.source)] = g.source != 1
    return LocalMap(
        passage,
        state,
        tuple(paths[0]),
        tuple(paths[1]),
        _front(g) if draw else None,
        excluded,
        g.floor.reachable if g.floor is not None else None,
    )


def passages(rgb) -> Passage | None:
    scene = local_map(rgb)
    return scene.passage if scene else None
