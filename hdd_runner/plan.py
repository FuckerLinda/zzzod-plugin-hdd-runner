"""一组委托的入口、选关与结算衔接。与真实键鼠解耦，支持离线复现。"""

from __future__ import annotations

from .entry import Entry
from .navigation import Mission
from .retreat import Retreat
from .schema import Action, Frame, Menu, Options, clean
from .selection import Selector


class Plan:
    def __init__(self, opt: Options, now: float = 0.0):
        self.opt = opt
        self.completed = set()
        self.skipped: dict[str, str] = {}
        self.retreat: Retreat | None = None
        self.in_hdd = False
        self.selector = Selector(opt)
        self.entry = Entry()
        self.attached = False
        self.mission = Mission(opt, now) if opt.mode == "resume" else None
        self.menu_start = now
        self.world_frames = 0
        self.transported = False
        self.uses = 0
        self.return_start = None

    @property
    def can_travel(self):
        return (
            self.mission is None
            and not self.in_hdd
            and self.selector.step == "entry"
            and not self.selector.opened
        )

    def paused(self):
        if self.retreat:
            self.retreat.reset_checks()
        self.world_frames = 0
        self.entry.clear()
        self.selector.verified_y = None
        self.selector.verify_click = False
        if self.mission:
            self.mission.paused()

    def tick(self, reading: Menu | Frame, now: float):
        if isinstance(reading, Menu) and self.mission is None:
            return self._menu(reading, now)
        if isinstance(reading, Frame) and self.mission is not None:
            return self._field(reading, now)
        raise ValueError("画面类型与流程阶段不同")

    def _menu(self, m: Menu, now: float):
        if m.blocked:
            return Action("fail", m.blocked)
        if now - self.menu_start > (480 if self.opt.automatic else 180):
            return Action("fail", "HDD 选关超时")
        if self.can_travel:
            if m.briefing:
                # 运行时已经在挑战说明上，接管当前一关，不能冒充已选中某个标题。
                self.attached = True
                self.mission = Mission(self.opt, now)
                return self._field(Frame(briefing=m.briefing), now)
            recovery = self.entry.tick(m, self.opt, self.selector.after_result)
            if recovery is not None:
                self.world_frames = 0
                # 传送前与返回后均允许一段时间加载，避免在黑屏时盲按。
                if self.return_start is None:
                    self.return_start = now
                if now - self.return_start > 60:
                    return Action(
                        "fail", "等待返回街区或 HDD 超时，请检查加载、剧情或遮挡"
                    )
                return recovery
            self.return_start = None
        if (
            self.can_travel
            and m.world
            and not (m.street or m.next_btn or m.chapter or m.combat)
        ):
            self.world_frames += 1
            if self.world_frames < 2:
                return Action("wait", "确认处于街区", wait=0.4)
            if not self.transported:
                self.transported = True
                self.world_frames = 0
                self.selector.after_result = False
                return Action("transport", "前往录像店的 HDD 传送点", wait=1.0)
            if self.uses >= 3:
                return Action("fail", "传送后交互三次仍未打开 HDD，检查剧情或按键映射")
            self.uses += 1
            return Action("use", "与 HDD 交互", wait=1.7)
        self.world_frames = 0
        a = self.selector.tick(m)
        if self.selector.step == "entering":
            self.mission = Mission(self.opt, now)
        return a

    def _field(self, f: Frame, now: float):
        if (
            not self.retreat
            and f.returned == "HDD"
            and self.mission.entered
            and not self.mission.leaving
            and self.mission.result_start is None
            and not (f.victory or f.finish or f.blocked or f.failed)
        ):
            # 意外回到列表时没有完成证据，不能消耗名额。复核期间留在 HDD。
            self.retreat = Retreat(now, "未确认结算便返回了列表")
            self.mission.paused()
        if self.retreat is not None:
            if self.retreat.expired(now):
                return self.retreat.timeout()
            if (
                f.victory
                and not self.retreat.confirmed
                and not f.blocked
                and not f.failed
            ):
                # 退场前恰好出现真正的胜利画面，转回正常的完成与计数流程。
                self.retreat = None
            else:
                action = self.retreat.tick(f, now)
                if action.kind != "done":
                    return action
                if self.attached or not self.opt.automatic:
                    return Action("fail", "卡关后已退出并返回 HDD，当前单关未完成")
                key = clean(self.selector.chosen)
                if not key or key in self.completed or key in self.skipped:
                    return Action("fail", "退出后无法核实委托身份，已停止")
                self.skipped[key] = self.retreat.reason
                note = f"已返回 HDD，跳过 {self.selector.chosen}，本轮还需完成 {self.opt.batch - len(self.completed)} 项"
                return self._next(now, True, note)
        a = self.mission.tick(f, now)
        if (
            a.kind == "fail"
            and self.mission.stuck
            and self.mission.result_start is None
        ):
            # 刚进入加载阶段尚未确认副本时，不对可能残留的编队页面发 Esc。
            if not (self.mission.entered or f.talk):
                return a
            self.retreat = Retreat(now, a.note)
            self.mission.paused()
            return Action(
                "stop", f"{a.note}，停止输入并尝试退出战斗（限 20 秒）", wait=0.12
            )
        if self.attached or self.opt.mode != "auto" or a.kind != "done":
            return a
        key = clean(self.selector.chosen)
        if not key or key in self.completed or key in self.skipped:
            return Action("fail", "本轮委托身份异常，已停止连续执行")
        self.completed.add(key)
        count = len(self.completed)
        if count >= self.opt.batch:
            extra = f"，另跳过 {len(self.skipped)} 项" if self.skipped else ""
            return Action(
                "done", f"本轮已完成 {count} 项并退出结算，达到设定上限" + extra
            )
        at_hdd = f.returned == "HDD"
        where = "直接扫描当前 HDD" if at_hdd else "从街区返回 HDD"
        return self._next(now, at_hdd, f"已结算 {count} 项，{where}")

    def _next(self, now: float, at_hdd: bool, note: str):
        self.retreat = None
        self.in_hdd = at_hdd
        self.mission = None
        self.entry = Entry()
        self.selector = Selector(
            self.opt,
            self.completed,
            self.selector.visited,
            after_result=True,
            skipped=self.skipped,
        )
        self.menu_start = now
        self.transported = False
        self.uses = self.world_frames = 0
        self.return_start = None
        return Action("wait", note, wait=0.32)
