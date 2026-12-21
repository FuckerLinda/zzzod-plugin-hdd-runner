"""需要复核的按钮。只在连续两张截图都能定位时发送一次点击。"""

from __future__ import annotations

from .schema import Action, Point


def nearby(a: Point | None, b: Point) -> bool:
    return a is not None and abs(a[0] - b[0]) <= 32 and abs(a[1] - b[1]) <= 18


class VerifiedButton:
    def __init__(self, label: str):
        self.label = label
        self.previous: Point | None = None
        self.attempts = 0

    def clear(self):
        # 暂停、漏检和动画打断两帧复核，但不能借此无限重试。
        self.previous = None

    def tick(self, pos: Point) -> Action:
        if not nearby(self.previous, pos):
            self.previous = pos
            return Action("wait", "复核" + self.label, wait=0.35)
        self.clear()
        if self.attempts >= 4:
            return Action(
                "fail", f"{self.label}点击四次后仍可见，请检查前台窗口与输入设置"
            )
        self.attempts += 1
        # 第一次点击可能撞上入场动画。延长按压，最后一次用宿主 Alt 解锁光标。
        return Action(
            "click",
            f"点击{self.label}（第 {self.attempts} 次）",
            point=pos,
            value=(0.12, 0.22, 0.32, 0.20)[self.attempts - 1],
            key="alt" if self.attempts == 4 else "",
            wait=(1.05, 1.35, 1.55, 1.85)[self.attempts - 1],
        )
