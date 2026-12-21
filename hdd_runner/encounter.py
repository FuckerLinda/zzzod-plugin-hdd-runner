"""区分遇敌提示和可开战的证据。每次只消费一张新截图。"""

from __future__ import annotations

from .schema import Frame, Point


class Encounter:
    def __init__(self):
        self.guarded_until = -1.0
        self.empty_waves = 0
        self.best_distance: float | None = None
        self.clear()

    def clear(self):
        self.stamp: float | None = None
        self.after_turn = False
        self.holds = 0
        self._clear_evidence()

    def _clear_evidence(self):
        self.hit_at = -10.0
        self.boss_count = 0
        self.tracks: list[tuple[Point, int]] = []

    def end_wave(self, now: float, sustained: bool):
        self.clear()
        self.guarded_until = now + 2.5
        self.empty_waves = 0 if sustained else self.empty_waves + 1
        self.best_distance = None

    def turned(self, now: float):
        self.after_turn = True
        self.guarded_until = max(self.guarded_until, now + 0.9)

    def progress(self, distance: float | None):
        # 只有真正接近路标才重新放开缺少后续证据的触发源，原地转向不算。
        if distance is None:
            return
        if self.best_distance is None:
            self.best_distance = distance
        elif distance < self.best_distance - 0.8:
            self.empty_waves = 0
            self.best_distance = distance

    def _track(self, bars: tuple[Point, ...]) -> int:
        prior = self.tracks
        self.tracks = []
        for x, y in bars:
            # 一条旧血条最多匹配一个新位置，避免图像分裂时被计作多个敌人。
            nearest = min(
                (
                    (abs(x - px) + abs(y - py), idx)
                    for idx, ((px, py), _) in enumerate(prior)
                    if abs(x - px) <= 145 and abs(y - py) <= 94
                ),
                default=None,
            )
            age = prior.pop(nearest[1])[1] if nearest is not None else 0
            self.tracks.append(((x, y), age + 1))
        return max((n for _, n in self.tracks), default=0)

    def observe(self, f: Frame, now: float, fighting: bool) -> str:
        """返回本帧的确认依据。空串表示继续导航或按原战斗的静默时间退场。"""
        stamp = f.stamp if f.stamp is not None else now
        if self.stamp is not None:
            if stamp <= self.stamp:
                return ""
            if stamp - self.stamp > 1.8:
                self._clear_evidence()
        self.stamp = stamp
        protected = self.after_turn or now <= self.guarded_until
        self.after_turn = False
        count = self._track(f.bars + f.short_bars)
        self.boss_count = self.boss_count + 1 if f.boss else 0
        if f.contact == "旧记录":
            return "旧版判定"
        if self.boss_count >= 2:
            return "连续识别到首领血条"
        # 宿主只在寻路阶段探测。模糊 OCR、任务文字和单次红黄光均不可单独开战。
        hit = f.contact == "受击"
        if hit:
            repeat = 0.35 <= stamp - self.hit_at <= 1.8
            self.hit_at = stamp
            if f.bars or f.short_bars or f.boss:
                return "当前受击并发现血条"
            if not self.empty_waves and (
                repeat or not (protected or f.targets or f.advance)
            ):
                return "连续受击" if repeat else "当前受击"
        if count < 2:
            return ""
        if fighting:
            return "连续识别到敌方血条"
        if f.short_bars and not f.bars:
            # 远处的残血槽与地形更容易混淆。灰色方向标绝不参与确认。
            if self.empty_waves >= 2 and f.targets:
                return ""
            required = 4 if self.empty_waves >= 2 else 3
            return f"连续 {required} 帧确认残血槽" if count >= required else ""
        if f.contact in ("红光", "黄光"):
            return "连续血条与" + f.contact
        multiple = sum(n >= 2 for _, n in self.tracks) >= 2
        if multiple:
            return "连续识别到多条敌方血条"
        # 连续两次空打就先跟随路标。无路标时仍能通过持续血条发现落单的敌人。
        if self.empty_waves >= 2:
            return "无路标且连续 4 帧确认血条" if not f.targets and count >= 4 else ""
        required = 3 if protected or f.targets or self.empty_waves else 2
        if count >= required:
            return f"连续 {required} 帧定位到同一敌方血条"
        return ""

    def hold_camera(self, f: Frame) -> bool:
        # 残血槽需要三帧。给首次读图过慢的情况留一次补采机会，避免刚匹配两帧就转走。
        if not (f.bars or f.short_bars or f.boss):
            self.holds = 0
            return False
        if (
            self.holds >= (3 if self.empty_waves >= 2 or f.short_bars else 2)
            or f.interact
            or (
                f.targets
                and not f.boss
                and (
                    len(f.bars) == 1
                    or (f.short_bars and not any(n >= 2 for _, n in self.tracks))
                )
            )
        ):
            return False
        self.holds += 1
        return True
