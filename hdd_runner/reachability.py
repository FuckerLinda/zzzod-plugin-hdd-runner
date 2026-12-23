"""脚边种子与有边界约束的四邻域扩展。输入是 320 像素宽、纵向从第 50 行开始的地面观测。"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

TOP, BOTTOM = 50, 172
_Y, _X = np.mgrid[TOP:BOTTOM, :320]
_SMALL = np.ones((3, 3), np.uint8)
_WIDTH = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


@dataclass(frozen=True)
class Floor:
    reachable: np.ndarray
    boundary: np.ndarray


def _stripes(light: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """辨别邻近成组、明暗交替的斜向漆线，排除孤立边、竖棱和单个亮斑。"""
    x = cv2.Sobel(light, cv2.CV_32F, 1, 0, scale=0.125)
    y = cv2.Sobel(light, cv2.CV_32F, 0, 1, scale=0.125)
    near = (_Y > 100) & visible
    slant = (
        near
        & (np.abs(x) > 5.0)
        & (np.abs(y) > 0.25 * np.abs(x))
        & (np.abs(y) < 2.6 * np.abs(x))
    )

    def density(mask):
        return cv2.blur(mask.astype("f"), (39, 21))

    slanted_density = density(slant)
    repeated = np.zeros_like(visible)
    for sign in (-1, 1):
        group = slant & (sign * x * y > 0)
        up = density(group & (x > 0))
        down = density(group & (x < 0))
        repeated |= (
            (np.minimum(up, down) > 0.048)
            & (up + down > 0.16)
            & (up + down > slanted_density * 0.67)
        )
    return (cv2.dilate(repeated.astype("uint8"), np.ones((25, 13), "uint8")) > 0) & near


def _flood(candidate: np.ndarray, anchor: np.ndarray) -> np.ndarray | None:
    # 先去掉小于落脚宽度的通道。不能靠对角接触或一两个像素的裂口穿墙。
    core = cv2.erode(candidate.astype("uint8"), _WIDTH)
    _, labels = cv2.connectedComponents(core, connectivity=4)
    roots = np.bincount(labels[anchor], minlength=1)
    roots[0] = 0
    if not roots.any():
        return None
    # 种子跨越多块时只选一块，不允许另一侧的孤岛独立长出一片路。
    component = (labels == int(roots.argmax())).astype("uint8")
    return (cv2.dilate(component, _WIDTH) > 0) & candidate


def _colors(filtered, base, rough, seen):
    """用脚边地面的亮度和色度限制扩展范围，抑制渐变带来的漂移。"""
    delta = filtered - base
    chroma = np.sum(delta[..., 1:] ** 2, axis=2)
    distance = (delta[..., 0] / 35) ** 2 + chroma / 125
    similar = (delta[..., 0] > -20) & (delta[..., 0] < 24) & (distance < 1.08)
    # 脚边可能跨在阴影分界线上。只接纳同色、在近处持续出现的第二种亮度。
    # 它只能扩充颜色候选，不能成为第二个独立的出发点。
    for side in (slice(88, 130), slice(190, 232)):
        patch = np.s_[145 - TOP : 168 - TOP, side]
        keep = seen[patch] & (rough[patch] < 10) & (chroma[patch] < 25)
        levels = filtered[patch][..., 0][keep]
        if len(levels) < 250:
            continue
        level = float(np.median(levels))
        if (
            20 < abs(level - base[0]) <= 42
            and np.count_nonzero(abs(levels - level) < 7) > 240
        ):
            alternate = ((filtered[..., 0] - level) / 23) ** 2 + chroma / 70
            distance = np.minimum(distance, alternate)
            similar |= alternate < 0.88
    return similar, distance, chroma, delta[..., 0]


def _edges(filtered, walls, seen, rough, stripe, distance):
    # 强边缘需要有一定厚度或连续立面支持，不能仅因地面有纹理就截断。
    sm = cv2.GaussianBlur(filtered, (5, 5), 1)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, scale=0.125)
    edge = gx * gx + gy * gy
    contrast = (edge[:, :, 0] + 3.5 * (edge[:, :, 1] + edge[:, :, 2])) > 95
    wall = np.zeros_like(seen)
    wall[2:104] = walls > 100
    # 竖向轮廓需要两边呈现持续的差异。细装饰线两侧颜色一致时不当作墙。
    side = np.zeros_like(seen)
    step = sm[:, :-8] - sm[:, 8:]
    side[:, 4:-4] = (
        cv2.blur(
            ((step[..., 0] ** 2 + 5 * (step[..., 1:] ** 2).sum(2)) > 20**2).astype("f"),
            (5, 13),
        )
        > 0.55
    )
    wall = wall & side
    # 如有持续同方向的竖向亮度跃迁，斜纹不能盖过这条立面边界。
    xpower = np.sum(gx * gx, axis=2)
    upright = (xpower > 25) & (xpower > 10 * np.sum(gy * gy, axis=2))
    vertical = np.zeros_like(upright)
    for sign in (-1, 1):
        polarity = upright & (sign * gx[..., 0] > 6)
        vertical |= cv2.blur(polarity.astype("f"), (3, 17)) > 0.52
    wall &= ~stripe | vertical
    hard = seen & (wall | (~stripe & ((distance > 1.65) | ((rough > 17) & contrast))))
    return hard, contrast, wall


def _bridge_body(person, possible, wall):
    # 先只在接近人物脚下、有双侧地面支持的行间桥接遮挡，不能向上填满人物所在列。
    paired = np.zeros_like(possible)
    # 仅跨过角色轮廓、衣摆边缘及紧挨脚边的遮挡，禁止用补全抹掉可见立面。
    body = cv2.dilate(person.astype("uint8"), np.ones((11, 19), "uint8")) > 0
    support = cv2.blur(possible.astype("f"), (11, 7)) > 0.56
    l = support[:, 104:133].any(1)
    r = support[:, 187:216].any(1)
    both = (l & r) & (_Y[:, 0] > 110)
    # 只从可见的两侧向中间补足，保留有证据的立面。
    for j in np.flatnonzero(both):
        a = 104 + np.flatnonzero(support[j, 104:133])[-1]
        b = 187 + np.flatnonzero(support[j, 187:216])[0]
        if wall[j, a:b].any() or person[j, a:b].sum() < 6:
            continue
        paired[j, a:b] = body[j, a:b]
    return paired, body


def from_feet(lab, rough, person, source, risk, walls, stop_y) -> Floor | None:
    """提取脚下连通面。有可靠种子时同步修正风险和观测来源，否则交由上层保留未知。"""
    seen = source == 1
    # 只取脚底附近的支持面。较远的平滑墙面不得自己生成种子。
    local = (abs(_X - 160) < 46) & (_Y >= 147) & (_Y <= 167)
    stable = local & seen & (rough < 14) & (lab[..., 0] > 13) & (lab[..., 0] < 222)
    if stable.sum() < 120:
        return None
    base = np.median(lab[stable], axis=0).astype("f")
    # 小范围中值消除单像素离群点。色度与亮度分开处理，允许地面明暗变化。
    filtered = cv2.medianBlur(lab.astype("uint8"), 5).astype("f")
    similar, distance, chroma, light = _colors(filtered, base, rough, seen)
    stripe = _stripes(filtered[..., 0], seen) & (chroma < 205) & (np.abs(light) < 88)
    hard, contrast, wall = _edges(filtered, walls, seen, rough, stripe, distance)
    possible = similar & ~contrast
    # 漆线放宽亮度约束，同时保留色度检查，避免相邻的异色障碍被吸入。
    possible |= stripe
    possible &= seen
    # 历史观测经过几何验证。推断值仅在原来已支持地面时才能作为连接。
    possible |= ((source == 2) | ((source == 3) & ~person)) & (risk < 0.43)
    possible = cv2.morphologyEx(possible.astype("uint8"), cv2.MORPH_CLOSE, _SMALL) > 0
    possible &= ~hard & (source != 0)
    paired, body = _bridge_body(person, possible, wall)
    before_fill = possible.copy()
    possible |= paired
    # 足底是一小块已占据的支持面。仅在局部有地面证据时跨过脚和衣摆。
    anchor = (abs(_X - 160) <= 11) & (_Y >= 154) & (_Y <= 161)
    if (possible & local).sum() < 95:
        return None
    possible |= anchor & (body | ~hard) & ~wall
    if stop_y:
        possible[_Y <= stop_y] = False
    reached = _flood(possible, anchor)
    if reached is None or (reached & local & seen & before_fill).sum() < 80:
        return None
    inferred = reached & ~before_fill
    source[inferred] = 3
    risk[reached] = np.minimum(
        risk[reached], np.where(source[reached] == 1, 0.24, 0.36)
    )
    disconnected = (~reached) & (source > 0)
    risk[disconnected] = np.maximum(risk[disconnected], 0.74)
    risk[hard & ~reached] = np.maximum(risk[hard & ~reached], 0.89)
    return Floor(reached, hard & ~reached)
