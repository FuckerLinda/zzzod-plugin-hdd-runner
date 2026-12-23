"""识别成组能量罐的发光端面。只在可普攻时做短距离清障。"""

from __future__ import annotations

import cv2
import numpy as np

from .schema import Action, Frame

# 按椭圆长短轴抽样，容忍斜视时的透视压缩。坐标按宿主的 1920×1080 截图。
_ANGLES = np.arange(24) * (np.pi / 12)
_RADII = np.array([0.25, 0.48, 0.75, 0.84, 0.93, 1.02, 1.11, 1.38, 1.68])[:, None]
_X = np.cos(_ANGLES) * _RADII
_Y = np.sin(_ANGLES) * _RADII
_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _caps(hsv):
    # 高亮外沿可能呈白色，必须有蓝紫或黄绿的有色弧段共同支持。
    mask = cv2.inRange(hsv, (77, 15, 151), (162, 255, 255))
    mask |= cv2.inRange(hsv, (24, 66, 146), (61, 255, 255))
    mask |= cv2.inRange(hsv, (0, 0, 196), (179, 76, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for outline in contours:
        x, y, w, h = cv2.boundingRect(outline)
        if not (14 <= h <= 116 and 0.52 * h <= w <= 1.40 * h):
            continue
        if not 0.44 <= cv2.contourArea(outline) / (w * h) <= 0.90:
            continue
        cx, cy = x + (w - 1) / 2, y + (h - 1) / 2
        if not (w < cx < hsv.shape[1] - w and h < cy < hsv.shape[0] - h):
            continue
        px = np.rint(cx + _X * w / 2).astype(np.int32)
        py = np.rint(cy + _Y * h / 2).astype(np.int32)
        hue, sat, val = hsv[py, px].astype(np.int16).transpose(2, 0, 1)
        center = val[:2].mean()
        peak = val[2:7].max(axis=0)
        shell = val[7:].mean()
        if np.count_nonzero(peak >= 168) < 15 or peak.mean() < max(
            center + 24, shell + 33
        ):
            continue
        # 蓝光照射下橙色罐盖会偏红紫。白色路标、蓝色技能圈不具备这种外沿。
        warm = ((hue[7:] <= 31) | (hue[7:] >= 148)) & (sat[7:] >= 40) & (val[7:] >= 58)
        if warm.sum() < 14:
            continue
        light = (val[2:7] >= 151) & (sat[2:7] >= 32)
        blue = ((hue[2:7] >= 79) & (hue[2:7] <= 154) & light).any(axis=0).sum()
        green = ((hue[2:7] >= 24) & (hue[2:7] <= 61) & light).any(axis=0).sum()
        if max(blue, green) >= 7:
            yield round(cx), round(cy), h, bool(blue > green)


def energy_packs(rgb) -> tuple[tuple[int, int, int], ...]:
    """按上下同色的两罐定位一列。合并并排罐列，返回中心及环高，便于跨帧跟踪。"""
    hsv = cv2.cvtColor(rgb[198:896], cv2.COLOR_RGB2HSV)
    caps = sorted(_caps(hsv), key=lambda item: item[1])
    columns = []
    for i, (x, y, h, blue) in enumerate(caps):
        for u, v, k, other in caps[i + 1 :]:
            d = (h + k) / 2
            if v - y > 3.45 * h:
                break
            if (
                other == blue
                and 0.70 * h <= k <= 1.36 * h
                and abs(x - u) < 0.72 * d
                and 1.62 * d <= v - y <= 3.02 * d
            ):
                columns.append(((x + u) // 2, 198 + (y + v) // 2, round(d)))
                break
    packs = []
    for x, y, d in sorted(columns):
        if packs:
            u, v, k = packs[-1]
            if (
                x - u <= 3.12 * max(d, k)
                and abs(y - v) < max(d, k)
                and 0.70 * k <= d <= 1.38 * k
            ):
                packs[-1] = ((x + u) // 2, (y + v) // 2, max(d, k))
                continue
        packs.append((x, y, d))
    return tuple(packs)


class ClearCanisters:
    """每组只短暂清障，使用普通攻击，不把能量罐计作敌人。"""

    def __init__(self):
        self.stamp = self.last_seen = self.cooldown = -10.0
        self.target = None
        self.started = None
        self.spent = False
        self.turns = self.hits = 0
        self.expected = 960
        self.stepped = False
        self.restore = self.yaw = 0.0
        self.had_marker = False

    def cancel(self):
        self.target = self.started = None
        self.turns = self.hits = 0
        self.stepped = False
        self.restore = self.yaw = 0.0
        self.had_marker = False

    def _finish(self, now):
        restore = -self.yaw if self.had_marker else 0.0
        self.cancel()
        self.restore = restore
        self.cooldown = now + 5.0
        self.spent = True
        self.last_seen = now

    def _hit(self, now):
        self.hits += 1
        note = f"普攻清理能量罐（第 {self.hits} 次）"
        if self.hits >= 2:
            self._finish(now)
        return Action("attack", note, wait=0.36)

    def tick(self, f: Frame, now: float, fixed: bool) -> Action | None:
        # 只处理可普攻的副本画面。已对齐的路口、近处交互、敌情和红色装置优先。
        if (
            not f.hud
            or f.road is None
            or (
                f.interact
                or f.activate
                or f.boss
                or f.bars
                or f.short_bars
                or f.indicators
                or f.alarm
                or f.notice
                or f.contact
                or f.machines
                or any(
                    t.kind != "距离" or (t.metres is not None and t.metres <= 3.5)
                    for t in f.targets
                )
            )
        ):
            self.cancel()
            return None
        stamp = f.stamp if f.stamp is not None else now
        if self.started is not None and (
            now - self.started >= 2.6 or stamp - self.stamp > 1.5
        ):
            self._finish(now)
            return None
        if stamp <= self.stamp:
            return Action("wait", "等待新的能量罐画面") if self.target else None
        gap = stamp - self.stamp
        self.stamp = stamp
        if self.restore:
            # 只在原本看得见的路标被清罐转镜带出视野时回正一次。
            angle, self.restore = self.restore, 0.0
            if not f.targets and not fixed and now < self.cooldown - 3.0:
                return Action(
                    "turn",
                    "清障后回看原路标",
                    value=round(max(-32, min(32, angle)), 2),
                    wait=0.18,
                )
        if self.spent:
            # 同一组一直留在画面里时不再抢镜。离开它之后才允许下一次清障。
            if now - self.last_seen >= 1.8 and now >= self.cooldown:
                self.spent = False
            else:
                if f.canisters:
                    self.last_seen = now
                return None

        # 近处成组的罐子允许小幅转镜。正在沿墙或登阶时绝不转镜或改道。
        if not self.target:
            candidates = [
                item
                for item in f.canisters
                if (item[2] >= 24 or abs(item[0] - 960) < 215)
                and (not fixed or (abs(item[0] - 960) <= 215 and item[2] >= 26))
            ]
            if not candidates:
                return None
            self.target = max(
                candidates, key=lambda item: item[2] - abs(item[0] - 960) * 0.025
            )
            self.had_marker = bool(f.targets)
            self.started = now
            self.expected = self.target[0]
            return Action("wait", "复核成组能量罐", wait=0.07)

        _, y, h = self.target
        match = min(
            (
                item
                for item in f.canisters
                if abs(item[0] - self.expected) < (320 if self.turns else 180)
                and abs(item[1] - y) < max(125, 3 * h)
                and 0.60 * h <= item[2] <= 1.95 * h
            ),
            key=lambda item: abs(item[0] - self.expected) + abs(item[1] - y),
            default=None,
        )
        if match is None:
            # 近身时人物可能遮住端面。只对已连续确认、刚对准的罐子补一次普攻。
            occluded = (
                not f.canisters
                and not self.hits
                and gap <= 0.85
                and abs(self.expected - 960) <= 172
                and (self.stepped or (self.turns and h >= 30))
            )
            if self.turns or self.stepped or self.hits:
                self._finish(now)
            else:
                self.cancel()
            if occluded:
                return Action("attack", "对已对准的近处能量罐普攻一次", wait=0.36)
            return None
        self.target = match
        x, _, h = match
        self.expected = x
        dx = x - 960
        if abs(dx) > 215:
            if fixed or self.turns >= 2 or self.hits:
                self._finish(now)
                return None
            self.turns += 1
            angle = round(max(-24, min(24, dx * 0.031)), 2)
            self.yaw += angle
            self.expected = round(x - angle / 0.035)
            return Action("turn", "对准附近能量罐", value=angle, wait=0.15)
        if not (fixed or self.stepped or self.hits) and h < 40:
            self.stepped = True
            return Action(
                "move",
                "短步靠近能量罐",
                key="w",
                value=round(min(0.36, 0.15 + (40 - h) * 0.011), 2),
                wait=0.05,
            )
        return self._hit(now)
