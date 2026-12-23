"""可见地面、短时遮挡和近处横挡。所有几何量均为缩小后的相对坐标。"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from .reachability import BOTTOM, TOP, Floor, from_feet
from .screen_regions import hud_mask

_Y, _X = np.mgrid[TOP:BOTTOM, :320]


@dataclass(frozen=True)
class Ground:
    risk: np.ndarray
    source: np.ndarray  # 0 不明，1 直接观察，2 新近帧，3 横向推断
    stop_y: int
    escape: int
    gray: np.ndarray
    floor: Floor | None = None


class GroundHistory:
    """只使用上一张直接看见的地面。大转镜、停顿、画面不一致时拒绝配准。"""

    def __init__(self):
        self.clear()

    def clear(self):
        self.last = None

    def remember_cost(self, stamp, risk, source):
        """更新本帧直接可见点的最终代价。不可达墙面不能在下一帧变成低风险历史地面。"""
        if self.last is not None and self.last[0] == stamp:
            _, _, stored, direct = self.last
            direct &= source == 1
            np.copyto(stored, risk, where=direct)

    def update(self, stamp, gray, risk, visible):
        previous = self.last
        if stamp is None:
            self.clear()
            return None
        if previous is not None and stamp <= previous[0]:
            return None
        self.last = stamp, gray, risk.copy(), visible.copy()
        if previous is None or stamp - previous[0] > 0.75:
            return None
        _, old, old_risk, valid = previous
        # 忽略人物、按键和强特效。要求左右两侧和近地面同时支持同一变换。
        mask = (valid & (abs(_X - 160) > 36)).astype("uint8")
        points = cv2.goodFeaturesToTrack(old, 110, 0.014, 6, mask=mask)
        if points is None or len(points) < 12:
            return None
        dest, ok, err = cv2.calcOpticalFlowPyrLK(
            old, gray, points, None, winSize=(13, 13), maxLevel=2
        )
        if dest is None:
            return None
        use = ((ok == 1) & (err < 15)).ravel()
        a, b = points[use, 0], dest[use, 0]
        if len(a) < 12:
            return None
        xy = np.rint(b).astype(int)
        ii = (
            (xy[:, 0] >= 0)
            & (xy[:, 0] < 320)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < gray.shape[0])
        )
        ii[ii] = visible[xy[ii, 1], xy[ii, 0]]
        a, b = a[ii], b[ii]
        if len(a) < 12:
            return None
        transform, fit = cv2.estimateAffinePartial2D(
            a, b, method=cv2.RANSAC, ransacReprojThreshold=1.9, maxIters=250
        )
        if transform is None or fit.mean() < 0.64:
            return None
        support = b[fit.ravel().astype(bool)]
        if (
            len(support) < 11
            or (support[:, 0] < 128).sum() < 3
            or (support[:, 0] > 192).sum() < 3
            or (support[:, 1] > 65).sum() < 3
            or abs(transform[1, 0]) > 0.08
            or not 0.88 < transform[0, 0] < 1.13
            or np.linalg.norm(transform[:, 2]) > 55
        ):
            return None

        def warp(v):
            return cv2.warpAffine(
                v, transform, (320, gray.shape[0]), flags=cv2.INTER_NEAREST
            )

        old_valid = warp(
            cv2.erode(valid.astype("uint8"), np.ones((3, 3), np.uint8))
        ).astype(bool)
        overlap = old_valid & visible
        if (
            overlap.sum() < 4000
            or np.mean(cv2.absdiff(warp(old), gray)[overlap] < 22) < 0.74
        ):
            return None
        return warp(old_risk), old_valid


def _barrier(avg, gray, visible, risk, source):
    """从脚旁参考面向上查找横跨左右两带的立面。远方的同色块不能跨越这个断面。"""
    # 路沿、车辆阴影会使两侧明暗不同，按列估计脚边地面颜色。
    base = avg[152 - TOP : 168 - TOP]
    foot = visible[152 - TOP : 168 - TOP]
    good = foot.sum(0) >= 9
    if good.sum() < 90:
        return 0, 0
    delta = avg - np.median(base, axis=0)
    diff = delta[..., 0] ** 2 + 6 * np.sum(delta[..., 1:] ** 2, axis=2)
    diff = cv2.blur(((diff > 18**2) & visible).astype("f"), (7, 7)) > 0.51
    g = gray.astype("f")
    dy = abs(g[2:] - g[:-2]) * 0.5
    ends = []
    for cols in (slice(54, 137), slice(183, 266)):
        keep = good[cols] & (visible[110 - TOP : 151 - TOP, cols].mean(0) > 0.8)
        # 日志确实遮住左下角时，只依赖剩下的可见列，并提高一致性要求。
        n = int(keep.sum())
        if n < 34:
            return 0, 0
        band = diff[110 - TOP : 152 - TOP, cols][:, keep]
        edges = dy[112 - TOP : 151 - TOP, cols][:, keep]
        # 多层边缘或一个清晰的台阶。细地面标线、单侧立柱不能挡住整条路。
        textured = ((edges > 3).sum(0) >= 4) | (edges.max(0) > 13)
        thick = (band[5:31].sum(0) >= 13) & textured
        required = 0.88 if n < 43 else 0.73
        if thick.mean() < required or band[14:28].mean() < required - 0.03:
            return 0, 0
        if np.convolve((~thick).astype("i"), np.ones(19, "i"), "valid").max() >= 16:
            return 0, 0
        ends.append(float(np.median(151 - np.argmax(band[::-1, thick], axis=0))))
    if min(ends) < 135 or abs(ends[0] - ends[1]) > 13:
        return 0, 0
    # 两侧是墙但中间有门时，保留一条从近处连续向前的通路。
    # 只接受直接观测或经过配准的地面，左右插值不能单独推翻横挡。
    edge = round(min(ends))
    center = np.s_[109 - TOP : edge + 1 - TOP, 128:192]
    clear = ((visible & ~diff) | ((source == 2) & (risk < 0.37)))[center]
    lane = cv2.blur(clear.astype("f"), (17, 7))
    if int((lane.max(axis=1) > 0.80).sum()) >= len(lane) * 0.83:
        return 0, 0

    # 分开记录立面与脚边可横移的区域。后方不在画内，只能短退探测。
    def side(cols):
        roi = np.s_[edge + 2 - TOP : 164 - TOP, cols]
        values = risk[roi][visible[roi]]
        return float(values.mean()) if values.size > 220 else 1.0

    l, r = side(slice(35, 132)), side(slice(188, 285))
    return edge, (0 if min(l, r) > 0.59 else (-1 if l <= r else 1))


def _occluder(avg, rough):
    # 用角色附近真实的高对比、色彩与轮廓确定范围，保留头顶和脚边的可见背景。
    dx = abs(_X - 160)
    chroma = np.linalg.norm(avg[..., 1:] - 128, axis=2)
    cue = ((rough > 8) | (chroma > 37) | (avg[..., 0] > 183)) & (dx < 33) & (_Y < 157)
    cue = cv2.dilate(cue.astype("uint8"), np.ones((7, 7), np.uint8))
    strong = (cue[:, 146:175].sum(1) >= 4).astype("uint8")
    rows = cv2.dilate(strong[:, None], np.ones((13, 1), np.uint8))
    width = np.interp(_Y, [50, 65, 88, 120, 150, 159], [8, 14, 22, 23, 12, 5])
    return ((dx < width) & (rows > 0) & (_Y < 157)) | ((cue > 0) & (dx < width + 10))


def _bridge(risk, source, person):
    # 两侧可见带有一致证据才推断。禁止把单边绿色延伸到墙后。
    for row in np.flatnonzero(person.any(1)):
        col = np.flatnonzero(person[row])
        a, b = int(col[0]), int(col[-1])
        window = np.s_[max(0, row - 2) : row + 3]

        def flank(lo, hi, window=window):
            sl = np.s_[window, lo:hi]
            values = risk[sl][source[sl] == 1]
            return float(np.median(values)) if len(values) >= 14 else None

        l, r = flank(a - 12, a), flank(b + 1, b + 13)
        if l is None or r is None or abs(l - r) > 0.28:
            continue
        fill = person[row] & (source[row] == 0)
        source[row, fill] = 3
        risk[row, fill] = max(l, r) * 0.86 + 0.095


def measure(rgb, walls, history=None, stamp=None):
    thumb = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
    small = thumb[TOP:BOTTOM]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    ignore = hud_mask(rgb)[TOP:BOTTOM] | (small.max(2) < 5)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype("f")
    # 对有效像素归一化，避免把按钮黑边、遮罩边缘计入地面纹理。
    valid = (~ignore).astype("f")
    denom = np.maximum(0.01, cv2.blur(valid, (5, 5)))
    avg = cv2.blur(lab * valid[..., None], (5, 5)) / denom[..., None]
    rough = np.sqrt(
        np.maximum(
            0, cv2.blur(lab[..., 0] ** 2 * valid, (5, 5)) / denom - avg[..., 0] ** 2
        )
    )
    person = _occluder(avg, rough)
    visible = ~(ignore | person)
    floors = []
    for area in (slice(89, 128), slice(192, 231)):
        ix = np.s_[148 - TOP : 168 - TOP, area]
        patch = avg[ix]
        ok = (
            visible[ix]
            & (rough[ix] < 10)
            & (patch[..., 0] > 13)
            & (patch[..., 0] < 233)
        )
        if ok.sum() < 65:
            continue
        d = avg - np.median(patch[ok], axis=0)
        floors.append((d[..., 0] / 42) ** 2 + (d[..., 1:] ** 2).sum(2) / 158)
    if not floors:
        if history is not None:
            history.clear()
        return None
    risk = 0.48 * np.minimum(np.minimum.reduce(floors), 1.35) + 0.62 * np.clip(
        (rough - 2) / 9, 0, 1
    )
    risk[2:104] = np.maximum(risk[2:104], walls.astype("f") / 255)
    # 无效像素不参与邻域估计，避免绘图边界和 UI 黑边污染通行判断。
    weight = cv2.blur(visible.astype("f"), (7, 5))
    risk = cv2.blur(np.minimum(1.0, risk) * visible, (7, 5)) / np.maximum(0.01, weight)
    risk[~visible] = 0.62
    source = visible.astype("uint8")
    previous = history.last if history is not None else None
    if history is not None:
        prior = history.update(stamp, gray, risk, visible)
        if prior is not None:
            old, ok = prior
            take = ok & ~visible
            risk[take] = old[take] * 0.9 + 0.065
            source[take] = 2
    stop, escape = _barrier(avg, gray, visible, risk, source)
    _bridge(risk, source, person & ~ignore)
    # 小面积 HUD 遮挡只在周围有足够直接观察时估计，大片日志保留未知。
    if ignore.any():
        kernel = (23, 27)
        support = cv2.blur(visible.astype("f"), kernel)
        take = ignore & (source == 0) & (support > 0.32)
        risk[take] = cv2.blur(risk * visible, kernel)[take] / support[take]
        source[take] = 3
    floor = from_feet(lab, rough, person, source, risk, walls, stop)
    if floor is None:
        # 看不见脚边时不能靠远处一片同色区域画出一条路。
        np.maximum(risk, 0.55, out=risk)
    if history is not None and history.last is not previous:
        history.remember_cost(stamp, risk, source)
    return Ground(risk, source, stop, escape, gray, floor)
