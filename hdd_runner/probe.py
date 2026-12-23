"""固定镜头采样，一次只发一个动作。与战斗脚本和沿路清障分开。"""

from __future__ import annotations

from .schema import Action, Frame


def clear_to_probe(f: Frame) -> bool:
    return (
        f.hud
        and f.can_probe
        and not (
            f.targets
            or f.interact
            or f.advance
            or f.activate
            or f.boss
            or f.bars
            or f.short_bars
            or f.talk
            or f.loot
            or f.briefing
            or f.finish
            or f.blocked
            or f.failed
            or f.reward
            or f.loading
            or f.exit_battle
            or f.exit_confirm
        )
    )


class Probe:
    """一段连续搜索最多四组。按时间和新截图推进，攻击不会重置搜索期限。"""

    def __init__(self):
        self.attempts = 0
        self.next_at = -1.0
        self.spent_ultimate = False
        self.phase = ""
        self.stamp = -1.0

    def cancel(self, now: float):
        if self.phase:
            self.phase = ""
            self.next_at = now + 6.0

    def start(self, f: Frame, now: float) -> Action | None:
        stamp = f.stamp if f.stamp is not None else now
        if (
            now < self.next_at
            or self.attempts >= 4
            or stamp <= self.stamp
            or not clear_to_probe(f)
        ):
            return None
        self.phase = "watch"
        self.attempts += 1
        self.stamp = stamp
        self.began = now
        self.samples = self.special = self.ultimate = 0
        self.before: list[int | None] = []
        self.hidden = 0
        self.base: int | None = None
        self.rise: int | None = None
        return Action("wait", "原地停镜，观察是否有目标接近", wait=0.22)

    def _hit(self, value: int | None) -> str:
        # 遮挡和 OCR 漏读不计作 0。新出现的计分板必须先确认此前确实隐藏。
        if value is None:
            self.rise = None
            return ""
        if self.base is None:
            self.base = value
        if value <= self.base:
            self.rise = None
            return ""
        if self.rise is not None and value >= self.rise:
            return f"试探攻击后喧响值连续复核通过（{self.base} → {value} PTS）"
        self.rise = value
        return ""

    def tick(self, f: Frame, now: float) -> Action | None:
        if not self.phase:
            return None
        stamp = f.stamp if f.stamp is not None else now
        # 第一次采样前的耗时来自转镜后的整屏检测，此前没有光流或计分基线。
        first = self.phase == "watch" and not self.before
        if (
            not clear_to_probe(f)
            or (not first and stamp - self.stamp > 2.2)
            or (self.phase == "watch" and now - self.began > 7.0)
        ):
            self.cancel(now)
            return None
        if stamp <= self.stamp:
            if self.phase != "watch" and now - self.last_input > 2.8:
                self.cancel(now)
                return None
            return Action("wait", "等待新的寻敌画面", wait=0.15)
        self.stamp = stamp
        self.special = self.special + 1 if f.special_ready else 0
        self.ultimate = self.ultimate + 1 if f.ultimate_ready else 0
        if self.phase == "watch":
            self.before.append(f.points)
            self.hidden += int(f.score_hidden)
            if len(self.before) < 3:
                return Action("wait", "停镜观察局部移动和喧响值", wait=0.20)
            # 基线要稳定。已有分数自行上涨或读数矛盾时先等攻击后的新基线。
            known = [n for n in self.before if n is not None]
            if len(known) >= 2 and min(known) == max(known):
                self.base = known[0]
            elif not known and self.hidden >= 2:
                self.base = 0
            self.phase = "strike"
            self.last_input = now
            return Action("attack", "原地普攻试探", wait=0.30)

        elapsed = (f.sampled if f.sampled is not None else now) - self.last_input
        if not 0 < elapsed <= 2.8:
            self.cancel(now)
            return None
        if reason := self._hit(f.points):
            self.cancel(now)
            return Action("fight", reason)
        if self.phase == "strike":
            # 第一击已出现增长时先复核，不浪费特殊技。
            if self.rise is not None:
                return Action("wait", "复核试探攻击后的喧响值", wait=0.20)
            self.last_input = now
            self.phase = "follow"
            if self.special >= 2:
                return Action("special", "特殊技可用，追加一次试探", wait=0.40)
            return Action("attack", "再普攻一次，检查喧响值", wait=0.32)

        self.samples += 1
        if self.samples < 2 or elapsed < 0.85 or self.rise is not None:
            return Action("wait", "检查试探攻击是否命中", wait=0.24)
        if self.phase == "follow" and not self.spent_ultimate and self.ultimate >= 2:
            self.spent_ultimate = True
            self.phase = "ultimate"
            self.last_input = now
            self.samples = 0
            return Action(
                "ultimate", "未确认命中，终结技已就绪，尝试释放一次", wait=0.55
            )
        self.cancel(now)
        return None
