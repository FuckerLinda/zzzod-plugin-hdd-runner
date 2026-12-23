"""从角色两侧的地面向外找连续路面。输入为一条龙的 1920×1080 RGB 画面。"""

from __future__ import annotations

import cv2
import numpy as np

from .reachability import TOP
from .screen_regions import hud_mask


def _masked(rgb, start, end, skip):
    if skip is None:
        thumb = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
        skip = hud_mask(rgb) | (thumb.max(axis=2) < 5)
    return skip[start:end].reshape(-1, 4, 80, 4).mean((1, 3)) > 0.22


def road_scores(rgb, excluded=None) -> tuple[int, int, int]:
    """左前、正前、右前的路面覆盖评分，0 表示无可靠通路。"""
    # 每格对应原画面 24×24 像素。只看下半屏，不让远处天色参与取样。
    crop = cv2.resize(rgb[540:1020], (480, 120), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    cells = lab.reshape(20, 6, 80, 6, 3)
    mean = cells.mean(axis=(1, 3))
    rough = cells[..., 0].std(axis=(1, 3))
    light = mean[..., 0]
    if light.std() < 3:
        return (0, 0, 0)

    # 日照、阴影可能分居道路两侧，分别取样。过滤脚、武器特效和复杂纹理。
    valid = (light > 14) & (light < 241) & (rough < 15)
    valid &= ~_masked(rgb, 90, 170, excluded)
    seeds = np.zeros_like(valid)
    seeds[13:19, 24:33] = True
    seeds[13:19, 47:56] = True
    seeds &= valid & (rough < 10)
    underfoot = np.zeros_like(valid)
    underfoot[17:, 34:46] = True
    underfoot &= valid & (rough < 10)
    possible = np.zeros_like(valid)
    for columns in (slice(24, 33), slice(47, 56)):
        sample = mean[:, columns][seeds[:, columns]]
        if len(sample) < 12:
            continue
        reference = np.median(sample, axis=0)
        delta = mean - reference
        # 明暗允许变化，色度差异过大的木箱、墙体不并入地面。
        distance = (delta[..., 0] / 44) ** 2 + (delta[..., 1:] ** 2).sum(axis=2) / 130
        # 一侧采样区可能正顶着墙。脚下清晰时，候选颜色也应在脚下出现。
        if underfoot.sum() >= 14 and (distance[underfoot] < 1.15).sum() < 6:
            continue
        if np.count_nonzero((distance[:, columns] < 0.55) & seeds[:, columns]) >= 10:
            possible |= distance < 1.0
    if not possible.any():
        return (0, 0, 0)

    # 填补窄路缝和地面标线，保留与脚边连通、且宽度足够的区域。
    floor = (valid & possible).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, kernel)
    floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, kernel)
    _, labels = cv2.connectedComponents(floor, connectivity=4)
    counts = np.bincount(labels[seeds], minlength=1)
    roots = np.flatnonzero(counts >= 10)
    connected = np.isin(labels, roots[roots > 0])
    if not connected.any():
        return (0, 0, 0)

    # 近、中、远三段都要通。中央被角色遮挡，取左右肩外两条带，降低单侧空地的影响。
    def lane(side):
        bands = []
        for near, far in ((10, 14), (6, 10), (2, 6)):
            if side:
                x = 40 + side * (27 - (near + far) // 2)
                bands.append(connected[near:far, x - 5 : x + 5].mean())
            else:
                a = connected[near:far, 27:34].mean()
                b = connected[near:far, 46:53].mean()
                bands.append(0.65 * min(a, b) + 0.35 * max(a, b))
        if bands[0] < 0.45 or bands[1] < 0.30:
            return 0
        return int(round(30 * bands[0] + 42 * bands[1] + 28 * bands[2]))

    return lane(-1), lane(0), lane(1)


def corridor_scores(rgb, excluded=None) -> tuple[int, ...]:
    """估计向远处延伸的路面。五个方向依次为较左、略左、中间、略右、较右。"""
    # 每格 24 像素。保留到高于旧路面采样区 300 像素的位置。
    crop = cv2.resize(rgb[240:960], (480, 180), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    cells = lab.reshape(30, 6, 80, 6, 3)
    avg = cells.mean((1, 3))
    if avg[..., 0].std() < 4:
        return (0,) * 5
    noise = cells[..., 0].std((1, 3))
    refs = []
    # 支持角色跨在阴影边界，避免从远处墙壁反推地面颜色。
    for rows, cols in (
        (slice(25, 30), slice(29, 51)),
        (slice(20, 26), slice(23, 33)),
        (slice(20, 26), slice(47, 57)),
    ):
        good = (
            (noise[rows, cols] < 9)
            & (avg[rows, cols, 0] > 20)
            & (avg[rows, cols, 0] < 221)
        )
        if good.sum() < 12:
            continue
        ref = np.median(avg[rows, cols][good], axis=0)
        delta = avg - ref
        refs.append((delta[..., 0] / 35) ** 2 + (delta[..., 1:] ** 2).sum(axis=2) / 53)
    if not refs:
        return (0,) * 5
    # 平滑的颜色和纹理变化可通过。宽条纹、杂物、垂直表面降低连续性。
    dist = np.minimum.reduce(refs)
    fit = np.exp(-0.88 * dist) * np.clip((15 - noise) / 11, 0, 1)
    fit *= np.clip((avg[:, :, 0] - 26) / 28, 0, 1)
    fit[_masked(rgb, 40, 160, excluded)] = 0
    fit = cv2.blur(fit, (3, 3))
    scores = []
    for offset in (-20, -11, 0, 11, 20):
        # 人物正后方不可见，正前方向取左右肩外两条带。
        sections = []
        for a, b in ((2, 7), (7, 12), (12, 18), (18, 23)):
            if offset:
                x = 40 + round(
                    offset * (1.0 if a <= 7 else (0.89 if a == 12 else 0.72))
                )
                width = 5 if a >= 12 else 4
                band = fit[a:b, x - width : x + width]
            else:
                band = np.hstack((fit[a:b, 27:33], fit[a:b, 47:53]))
            groups = cv2.blur(band, (4, 1)).mean(axis=0)
            sections.append(0.65 * float(band.mean()) + 0.35 * float(max(groups)))
        scores.append(
            round(
                100
                * (
                    0.44 * min(sections[:2])
                    + 0.40 * np.mean(sections[:3])
                    + 0.16 * sections[-1]
                )
            )
        )
    return tuple(map(int, scores))


def accessible_scores(reachable, road, lanes):
    """用脚边连通率约束旧版的路面颜色分。远端同色墙不能单独充当引路目标。"""
    if reachable is None:
        return (0, 0, 0), (0,) * len(lanes)

    def band(side, offset, y, h):
        rows = reachable[y - TOP : y + h - TOP]
        if side:
            x = 160 + side * offset
            return float(rows[:, x - 18 : x + 18].mean())
        # 正前方看两肩，单侧开口只作为侧向路线。
        left, right = float(rows[:, 103:131].mean()), float(rows[:, 189:217].mean())
        return 0.70 * min(left, right) + 0.30 * max(left, right)

    close, deep = [], []
    for side, score in zip((-1, 0, 1), road):
        near = band(side, 49, 128, 19)
        mid = band(side, 68, 110, 16)
        far = band(side, 95, 84, 25)
        # 候选路线须有一定宽度。保留近处可横移的区域，不把短平台当成直路。
        supported = near >= 0.32 and mid >= 0.23
        if not supported:
            close.append(0)
            deep.append(0.0)
            continue
        local = 100 * (0.3 * near + 0.42 * mid + 0.28 * far)
        close.append(round(0.45 * score + 0.55 * local))
        deep.append(min(1.0, far * 1.35, mid * 1.9))
    if not lanes:
        return tuple(close), lanes
    l, c, r = deep
    evidence = (l, 0.6 * l + 0.4 * c, c, 0.6 * r + 0.4 * c, r)
    # 连通性只提供有限加分。远处确有纹理延伸，才允许直接起跑。
    distant = tuple(
        round(min(0.65 * old + 35 * support, 100 * support))
        for old, support in zip(lanes, evidence)
    )
    return tuple(close), distant
