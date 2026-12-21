"""只在开始选关之前处理上层页面。不会确认消费、登出或退出战斗。"""

from __future__ import annotations

from .prompts import VerifiedButton, nearby
from .schema import PREFIXES, Action, Menu, Options, clean, click


class Entry:
    def __init__(self):
        self.steps = self.escapes = 0
        self.last_click = None
        self.repetitions = 0
        self.finish = VerifiedButton("结算完成")
        self.clear()

    def clear(self):
        self.previous = None
        self.count = 0
        self.finish.clear()

    def tick(self, m: Menu, opt: Options, after_result: bool) -> Action | None:
        if m.victory:
            self.previous = None
            self.count = 0
            if m.finish:
                return self.finish.tick(m.finish)
            self.finish.clear()
            return Action("wait", "等待结算按钮出现", wait=0.45)
        self.finish.clear()
        # 只有列表行带战斗类型才直接进入选择。指定了章节时先回首页核实。
        if m.next_btn:
            combat_list = any(clean(r.text).startswith(PREFIXES) for r in m.rows)
            if combat_list and (not opt.chapter.strip() or after_result):
                self.clear()
                return None
        elif m.combat or m.world:
            self.clear()
            return None

        if m.dismiss:
            kind, point = "关闭弹窗", m.dismiss
        elif m.back:
            kind, point = "返回上级页面", m.back
        elif m.home:
            kind, point = "返回街区", m.home
        elif m.escape or m.next_btn:
            kind, point = "按 Esc 返回", (0, 0)
        else:
            self.clear()
            return Action("wait", "等待游戏画面加载或可返回的入口", wait=0.55)
        if (
            not self.previous
            or self.previous[0] != kind
            or not nearby(self.previous[1], point)
        ):
            self.count = 0
        self.previous = kind, point
        self.count += 1
        if self.count < (3 if kind == "按 Esc 返回" else 2):
            return Action("wait", "复核页面，准备" + kind, wait=0.38)
        self.clear()
        if self.steps >= 12:
            return Action("fail", "已尝试返回 12 次，仍未找到街区或 HDD")
        self.steps += 1
        if kind != "按 Esc 返回":
            self.repetitions = (
                self.repetitions + 1 if nearby(self.last_click, point) else 1
            )
            self.last_click = point
            if self.repetitions >= 3 and self.escapes < 3:
                # 点击返回没有推进时，先试街区快捷入口，再尝试按键。
                self.repetitions = 0
                if m.home and m.back and not m.dismiss and not m.next_btn:
                    return click("切换到街区入口", m.home, 1.2)
                self.escapes += 1
                return Action("escape", "改用 Esc 返回", wait=1.2)
        if kind == "按 Esc 返回":
            if self.escapes >= 3:
                return Action(
                    "fail", "返回键未能退出当前画面，请检查游戏窗口或强制剧情"
                )
            self.escapes += 1
            return Action("escape", kind, wait=1.2)
        return click(kind, point, 1.0)
