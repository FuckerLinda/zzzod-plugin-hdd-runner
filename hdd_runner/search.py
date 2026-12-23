"""丢失路标后按实际运行时间搜索。方向提示只改变镜头，不参与开战判定。"""

from __future__ import annotations

from .probe import Probe
from .road import RoadScout
from .schema import Action, Frame, Point, Target


class Search:
    def __init__(self, seconds: int):
        self.seconds = seconds
        self.clear()

    def clear(self):
        self.probe = Probe()
        self.road = RoadScout()
        self.start: float | None = None
        self.turns = 0
        self.sign = 1
        self.guided = 0
        self.next_hint = -1.0
        self.previous: tuple[Point, ...] = ()
        self.last_observation: float | None = None
        self.pause_after_turn = False
        self.nudged = False

    def status(self, now: float):
        if self.start is None:
            return None
        return dict(
            elapsed=round(now - self.start, 2),
            limit=self.seconds,
            turns=self.turns,
            guided=self.guided,
            road=self.road.phase,
            road_turns=self.road.turns,
            road_yaw=round(self.road.yaw, 1),
            road_resume=self.road.resume_phase,
            road_weak=self.road.weak,
            road_attempts=self.road.attempts,
            road_held=round(self.road.held, 2),
            road_tried=[round(t, 1) for t in self.road.tried],
            probe=self.probe.phase,
            attempts=self.probe.attempts,
        )

    def _hint(
        self, points: tuple[Point, ...], now: float, stamp: float
    ) -> Action | None:
        if now < self.next_hint or self.guided >= 3:
            return None
        if self.last_observation is not None:
            # 重复截图或推理耗时太长时，不为同一个提示反复停镜。
            if stamp <= self.last_observation:
                self.previous = ()
                return None
            if self.previous and stamp - self.last_observation > 3.0:
                self.previous = ()
                self.last_observation = stamp
                return None
        self.last_observation = stamp
        if not points:
            self.previous = ()
            return None
        if not self.previous:
            self.previous = points
            return Action("wait", "复核视野外方向提示", wait=0.14)
        matched = [
            p
            for p in points
            if any(
                abs(p[0] - x) <= 58 and abs(p[1] - y) <= 50 for x, y in self.previous
            )
        ]
        self.previous = ()
        if not matched:
            self.next_hint = now + 1.2
            return None
        x, _ = max(matched, key=lambda p: abs(p[0] - 960))
        # 根据相对人物的位置取左右方向。脚下居中时可能在背后，沿当前方向继续转。
        if abs(x - 960) > 48:
            self.sign = 1 if x > 960 else -1
        self.guided += 1
        self.next_hint = now + 3.5
        self.pause_after_turn = True
        return Action(
            "turn",
            "按灰色方向提示转镜复查",
            value=self.sign * (40 if abs(x - 960) > 48 else 48),
            wait=0.38,
        )

    def tick(
        self, frame: Frame, now: float, last: Target | None, lost: int, first_step: bool
    ) -> Action:
        if self.start is None:
            self.start = now
            self.sign = -1 if last and last.x < 960 else 1
        elapsed = now - self.start
        if elapsed >= self.seconds:
            self.probe.cancel(now)
            self.road.stop()
            turns = self.turns + self.guided + self.road.turns
            return Action(
                "fail",
                f"已搜索 {self.seconds} 秒，转镜 {turns} 次，仍未确认路标或敌人",
            )
        # 第一帧丢标先等，避免短暂遮挡让镜头转离目标。探路沿用本轮计时。
        if lost >= 2 and not self.probe.phase:
            self.road.consider(frame, elapsed, self.turns)
            if frame.passage and frame.passage.closed:
                self.road.check_enemy = False
            if self.road.check_enemy:
                self.road.check_enemy = False
                if (
                    self.seconds - elapsed >= 4
                    and frame.road is not None
                    and not frame.indicators
                ):
                    action = self.probe.start(frame, now)
                    if action is not None:
                        self.previous = ()
                        return action
            action = self.road.tick(frame, now, elapsed, self.seconds)
            if action is not None:
                self.previous = ()
                return action
        action = self.probe.tick(frame, now)
        if action is not None:
            return action
        hint = self._hint(
            frame.indicators, now, frame.stamp if frame.stamp is not None else now
        )
        if hint is not None:
            if hint.kind == "turn":
                self.road.stop()
                if self.road.long_view:
                    self.road.yaw += hint.value
            return hint
        if lost <= 2:
            return Action("wait", "暂未发现路标", wait=0.22)
        if self.pause_after_turn:
            self.pause_after_turn = False
            return Action("wait", "停镜复核路标和敌人", wait=0.23)
        if (
            first_step
            and not (frame.passage and frame.passage.closed)
            and not self.road.attempts
            and not self.nudged
            and not self.guided
            and not self.turns
            and last is None
        ):
            self.nudged = True
            return Action(
                "move", "短步尝试触发首波敌人", key="w", value=0.45, wait=0.22
            )
        if self.seconds - elapsed >= 4:
            action = self.probe.start(frame, now)
            if action is not None:
                self.previous = ()
                return action
        # 第一圈粗扫。其后反向、缩小步长，交替错开半步，增加每个角度的复核帧。
        if self.turns < 12:
            step = 30
            phase = 1
        else:
            index = (self.turns - 12) % 18
            phase = 2 + (self.turns - 12) // 18
            if index == 0:
                self.sign *= -1
            step = 10 if index == 0 else 20
            self.pause_after_turn = True
        self.turns += 1
        if self.road.long_view:
            self.road.yaw += self.sign * step
        mark = 5 * int(elapsed // 5)
        return Action(
            "turn",
            f"搜索下一目标（第 {phase} 轮，{mark}/{self.seconds} 秒）",
            value=self.sign * step,
            wait=0.38 if phase == 1 else 0.50,
        )
