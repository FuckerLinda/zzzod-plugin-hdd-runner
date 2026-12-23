"""限时退出一个已确认卡住的副本，只有稳定回到列表才向 Plan 报告成功。"""

from __future__ import annotations

from .prompts import VerifiedButton, nearby
from .schema import Action, Frame


class Retreat:
    LIMIT = 20.0

    def __init__(self, start: float, reason: str):
        self.deadline = start + self.LIMIT
        self.reason = reason
        self.last_key = ""
        self.last_point = None
        self.next_esc = start
        self.submitted = False
        self.confirmed = False
        self.finish = VerifiedButton("退出后失败结算的完成")
        self.matching_list = False
        self.returning = False
        self.timed_out = False

    def reset_checks(self):
        # 暂停不能重置退出总时限，恢复后必须重新读图。
        self.last_key = ""
        self.last_point = None
        self.matching_list = False
        self.finish.clear()

    def expired(self, now: float) -> bool:
        return self.timed_out or now >= self.deadline

    def timeout(self) -> Action:
        self.timed_out = True
        return Action("fail", "退出战斗已达 20 秒，未确认返回 HDD 委托列表，停止运行")

    def tick(self, f: Frame, now: float) -> Action:
        if self.expired(now):
            return self.timeout()
        if f.blocked:
            return Action("fail", f.blocked)
        if f.failed or (self.confirmed and f.victory):
            # 点过退出后，统计页上的“完成”只关闭页面，不能计为通关。
            self.last_key = ""
            self.last_point = None
            self.matching_list = False
            self.returning = True
            if not self.submitted or not f.finish:
                self.finish.clear()
                return Action("wait", "等待核实退出后的结算按钮", wait=0.28)
            return self.finish.tick(f.finish)
        self.finish.clear()
        if f.returned == "HDD":
            # 读到列表后哪怕漏掉一帧也不再按 Esc，防止从列表退出。
            self.returning = True
            if self.matching_list:
                return Action("done", "已退出战斗，返回 HDD 委托列表")
            self.reset_checks()
            self.matching_list = True
            return Action("wait", "复核已返回 HDD 委托列表", wait=0.20)
        self.matching_list = False
        if f.returned == "HDD首页":
            self.returning = True
        if f.exit_confirm and not self.submitted:
            # 不接受来源不明的确认框，必须在本次退出中点过“退出战斗”。
            self.reset_checks()
            return Action("fail", "未由本次退出触发的确认框，停止操作")
        if f.exit_confirm:
            key, point = "确认退出战斗", f.exit_confirm
        elif f.exit_battle:
            key, point = "退出战斗", f.exit_battle
        elif f.returned == "HDD首页" and f.combat_entry:
            key, point = "进入战斗委托列表", f.combat_entry
        else:
            self.reset_checks()
            if (
                f.loading
                or f.returned
                or (self.returning and not f.hud)
                or now < self.next_esc
            ):
                return Action("wait", "等待退出并返回 HDD", wait=0.25)
            self.next_esc = now + 1.45
            return Action("escape", "按 Esc 寻找退出战斗按钮", wait=0.46)
        if self.last_key != key or not nearby(self.last_point, point):
            self.last_key, self.last_point = key, point
            return Action("wait", "复核" + key, wait=0.16)
        self.reset_checks()
        if f.exit_battle and not f.exit_confirm:
            self.submitted = True
        if f.exit_confirm:
            self.confirmed = True
            self.returning = True
        self.next_esc = now + 2
        return Action("click", "点击" + key, point=point, value=0.13, wait=0.55)
