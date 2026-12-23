"""无俯视地图的局部脱困。固定镜头绕过墙沿，避免刚侧移就对准墙后的路标。"""

from __future__ import annotations

from .schema import Action, Target


class Breakable:
    """同一路标、同一朝向、连续直走仍未靠近时，先尝试破坏障碍物。"""

    def __init__(self):
        self.samples: list[tuple[float, Target]] = []
        self.hits = 0
        self.blocked_at: float | None = None

    def check(
        self, t: Target, stamp: float, straight: bool, *, flat: bool = False
    ) -> bool:
        d = t.metres
        if not straight or t.kind != "距离" or abs(t.x - 960) > 78:
            self.samples.clear()
            return False
        if d is None:
            # 偶尔只读到了圆标，先保留近几帧的证据。无米数时不出招。
            if self.samples and stamp - self.samples[-1][0] > 1.2:
                self.samples.clear()
            return False
        if d < 2.5:
            self.samples.clear()
            return False
        if self.blocked_at is not None and (
            d < self.blocked_at - 1.0 or d > self.blocked_at + 9
        ):
            self.hits = 0
            self.blocked_at = None
        if self.samples:
            last, _ = self.samples[-1]
            _, first = self.samples[0]
            if (
                not 0 < stamp - last <= 2.5
                or abs(t.x - first.x) > 32
                or abs(t.y - first.y) > 45
                or abs(d - first.metres) > 0.22
            ):
                self.samples.clear()
        self.samples.append((stamp, t))
        self.samples = self.samples[-12:]
        # 第一下之后已向前试过，且仍在原处时，缩短第二次出招前的复核。
        retry = (
            flat
            and self.hits == 1
            and self.blocked_at is not None
            and abs(d - self.blocked_at) <= 0.22
        )
        # 高处目标、台阶和缺少路面读数的场景继续采用更长的确认窗口。
        count, seconds = (3, 0.60) if flat else (4, 0.64)
        if retry:
            count, seconds = 2, 0.38
        if (
            self.hits >= 2
            or len(self.samples) < count
            or stamp - self.samples[0][0] < seconds
        ):
            return False
        self.hits += 1
        self.blocked_at = d
        self.samples.clear()
        return True


class Detour:
    """侧移后用新的距离作基线。只比较沿原方向试走前后的两张画面。"""

    def __init__(self, target: Target, prefer_right=False):
        self.side = "d" if prefer_right else "a"
        self.switched = False
        self.attempts = 0
        self.phase = "slide"
        self.base = target
        self.reversed = False
        self.still = 0
        self.probes = 0

    @staticmethod
    def _moved(before: Target, current: Target, changed: bool) -> bool:
        if before.metres is not None and current.metres is not None:
            return (
                abs(current.metres - before.metres) >= 0.32
                or abs(current.x - before.x) > 45
            )
        return changed or abs(current.x - before.x) > 45

    def _advance(self, target: Target, changed: bool) -> bool:
        if self.base.metres is not None and target.metres is not None:
            # 墙后终点很近时，绕行前进主要改变路标方位，距离变化可能较小。
            return target.metres < self.base.metres - 0.27 or (
                changed
                and abs(target.x - self.base.x) > 70
                and target.metres <= self.base.metres + 0.15
            )
        return changed

    def _slide(self, target: Target) -> Action:
        # 先沿同侧扩大范围。换边时须越过原撞墙位置，不能原路抵消后又折返。
        distances = (
            (0.44, 0.58, 0.72) if not self.switched else (0.72, 0.84, 0.84, 0.72, 0.65)
        )
        if self.attempts >= len(distances) or self.still >= 2:
            if self.switched:
                return Action(
                    "fail", "两侧绕行均无进展，已松开按键，请检查封闭道路或机关"
                )
            self.switched = True
            self.side = "d" if self.side == "a" else "a"
            self.attempts = self.still = 0
            self.reversed = True
            self.phase = "slide"
            return Action("move", "后退离开墙角，准备换侧", key="s", value=0.22)
        self.phase = "probe"
        self.base = target
        self.probes = 0
        seconds = distances[self.attempts]
        self.attempts += 1
        note = "沿墙向左绕行" if self.side == "a" else "沿墙向右绕行"
        return Action("move", note, key=self.side, value=seconds, wait=0.09)

    def tick(self, target: Target, changed: bool) -> Action | None:
        if target.metres is not None and target.metres <= 1.7:
            return None
        if self.phase == "slide":
            return self._slide(target)
        if self.phase == "probe":
            self.still = (
                0 if self._moved(self.base, target, changed) else self.still + 1
            )
            self.phase = "check"
        elif self.phase == "check":
            # 换边后第一步可能只补回了后退的距离，继续核查第二步。
            moved = self._advance(target, changed)
            if self.reversed:
                self.reversed = False
            elif not moved:
                return self._slide(target)
            elif self.probes >= 2:
                return None
        self.base = target
        self.probes += 1
        seconds = 0.34 if self.probes == 1 else 0.40
        if target.metres is not None:
            seconds = min(seconds, max(0.10, (target.metres - 1.35) / 8.5))
        return Action(
            "move",
            "保持原朝向试走" if self.probes == 1 else "沿墙边通过拐角",
            key="w",
            value=round(seconds, 2),
            wait=0.09,
        )
