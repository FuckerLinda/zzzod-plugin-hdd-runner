"""一组委托的入口、选关与结算衔接。与真实键鼠解耦，支持离线复现。"""

from __future__ import annotations

from .entry import Entry
from .navigation import Mission
from .schema import Action, Frame, Menu, Options, clean
from .selection import Selector


class Plan:
    def __init__(self, opt: Options, now: float = 0.0):
        self.opt = opt
        self.completed = set()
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
            and self.selector.step == "entry"
            and not self.selector.opened
        )

    def paused(self):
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
        a = self.mission.tick(f, now)
        if self.attached or self.opt.mode != "auto" or a.kind != "done":
            return a
        key = clean(self.selector.chosen)
        if not key or key in self.completed:
            return Action("fail", "本轮委托身份异常，已停止连续执行")
        self.completed.add(key)
        count = len(self.completed)
        if count >= self.opt.batch:
            return Action("done", f"本轮已完成 {count} 项并退出结算，达到设定上限")
        self.mission = None
        self.entry = Entry()
        self.selector = Selector(
            self.opt, self.completed, self.selector.visited, after_result=True
        )
        self.menu_start = now
        self.transported = False
        self.uses = self.world_frames = 0
        self.return_start = None
        return Action(
            "wait", f"已结算 {count} 项，重新扫描并跳过本轮已做的标题", wait=1.0
        )
