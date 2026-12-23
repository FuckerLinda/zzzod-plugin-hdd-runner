"""有路标时的沿墙寻路。借鉴 Bug2 的碰撞点与脱离条件，不假定已知地图或世界坐标。"""

from __future__ import annotations

from dataclasses import dataclass

from .schema import Action, Frame, Target

INVERSE = {"a": "d", "d": "a", "w": "s", "s": "w"}
KEY_DIR = {"a": "左", "d": "右", "s": "后", "w": "前"}
# 仅第一步排查近身窄口，仍受阻就沿同一侧大步移出障碍范围。
SLIDE_SECONDS = (0.14, 0.36, 0.48, 0.56, 0.62, 0.68, 0.72, 0.72, 0.72, 0.72)
FLAT_SLIDES = (0.14, 0.44, 0.58, 0.68, 0.72, 0.72, 0.72, 0.72)


@dataclass(frozen=True)
class Place:
    """镜头朝向固定时，用远处背景和路标投影复认经过的位置。"""

    target: Target | None
    view: tuple[int, ...]

    def difference(self, other: Place) -> float | None:
        if not self.view or len(self.view) != len(other.view):
            return None
        return sum(abs(a - b) for a, b in zip(self.view, other.view)) / len(self.view)

    def near(self, other: Place) -> bool:
        a, b = self.target, other.target
        diff = self.difference(other)
        if diff is not None and diff > 10:
            return False
        if a is None or b is None:
            # 目标不在视野时，纯色墙面不能单独充当路口标记。
            return (
                diff is not None and diff < 4 and max(self.view) - min(self.view) > 45
            )
        if abs(a.x - b.x) > 95 or abs(a.y - b.y) > 68:
            return False
        if a.metres is None or b.metres is None:
            return diff is not None and diff <= 7
        return abs(a.metres - b.metres) < 0.67

    def moved_to(self, here: Place, changed: bool) -> bool:
        a, b = self.target, here.target
        diff = self.difference(here)
        if a and b:
            if abs(a.x - b.x) > 35 or abs(a.y - b.y) > 26:
                return True
            if a.metres is not None and b.metres is not None:
                # 距离增大也算移动。相同的路标和静止背景不算。
                return abs(a.metres - b.metres) >= 0.22
        return changed or (diff is not None and diff >= 8)

    def travelled(self, here: Place, f: Frame, key: str) -> bool:
        """有稳定路标时优先看投影和读数。缺标时再检查光流是否与按键方向相符。"""
        a, b = self.target, here.target
        if a and b and a.metres is not None and b.metres is not None:
            return self.moved_to(here, False)
        if f.wall_motion is False:
            return False
        if len(f.wall_flow) == 2:
            left, right = f.wall_flow
            # 直行时视野向两侧扩张。镜头整体平移、上下抖动不能证明直行有效。
            if key == "w":
                return right - left > 1.1 and left < 0.6 and right > -0.6
            if key in ("a", "d"):
                return (left + right) * (1 if key == "a" else -1) > 1.5
        if f.wall_motion is True:
            return True
        return self.moved_to(here, f.changed)


@dataclass(frozen=True)
class Step:
    start: Place
    key: str
    duration: float


class WallFollower:
    """固定镜头沿墙平移，发现可走的纵向通道后才持续按 W。"""

    def __init__(
        self,
        hit: Place,
        f: Frame,
        now: float,
        limit: float,
        avoid: str = "",
        *,
        cleared: bool = False,
    ):
        self.hit = hit
        self.flat = cleared and hit.target.y >= 320 and f.stairs is None
        self.hidden_forward = 0
        self.began = now
        self.limit = limit
        left, _, right = f.road or (0, 0, 0)
        if avoid:
            self.side = INVERSE[avoid]
        elif f.stairs is not None and abs(f.stairs - 960) > 170:
            self.side = "d" if f.stairs > 960 else "a"
        elif max(left, right) >= 60 and abs(right - left) >= 30:
            self.side = "d" if right > left else "a"
        else:
            # 看不清两端时先向右找入口。不可通行就退回碰撞点换侧。
            self.side = "d"
        self.phase = "沿墙"
        self.switches = 0
        self.trail: list[Step] = []
        self.pending: Step | None = None
        self.sent = now
        self.last_stamp = None
        self.switched = False
        self.reset_branch()
        self.return_still = 0
        self.return_since = None

    def reset_branch(self):
        self.slides = self.still = self.forward = 0
        self.forward_reference: Place | None = None
        self.forward_still = 0
        self.stalled_at = None
        self.walked = 0.0
        self.on_stairs = False
        self.no_stairs = 0
        self.backed = False
        self.stair_hits = 0
        self.stair_x: int | None = None

    def status(self, now: float):
        return {
            "wall": self.phase,
            "side": self.side,
            "hit": self.hit.target.metres,
            "steps": len(self.trail),
            "elapsed": round(now - self.began, 2),
            "limit": self.limit,
            "switched": self.switched,
            "switches": self.switches,
            "slides": self.slides,
            "forward": self.forward,
            "return_still": self.return_still,
            "metres": self.here.target.metres if self.here.target else None,
        }

    def _move(self, key: str, duration: float, text: str, continuous=False) -> Action:
        sec = round(min(duration, self.limit - (self.now - self.began)), 3)
        self.pending = Step(self.here, key, sec)
        self.sent = self.now
        if not continuous:
            elapsed = int(self.now - self.began)
            text += f"（向{KEY_DIR[key]} {sec:g} 秒，绕障 {elapsed}/{self.limit:g} 秒）"
        return Action(
            "move",
            text,
            key=key,
            value=sec,
            continuous=continuous,
            wait=0.08 if continuous else 0.13,
        )

    def _blocked(self, why: str) -> Action:
        # 两边都走过也可能是入口附近挪过头了，剩余时间可用来换个起点再试。
        self.phase = "回溯"
        self.return_since = self.now
        self.return_still = 0
        return Action("wait", f"{why}，回溯到绕行起点", wait=0.1)

    def _switch(self, blocked: bool) -> Action:
        # 回溯只是换侧的辅助。不能要求按时长反向走就一定能回到原点。
        failed_key = INVERSE[self.trail[-1].key] if blocked and self.trail else ""
        self.trail.clear()
        self.switches += 1
        self.switched = True
        self.side = INVERSE[self.side]
        self.reset_branch()
        self.return_since = None
        self.return_still = 0
        if blocked or self.switches % 2 == 0:
            # 卡住的反向键可能恰好是下一侧要用的键。先腾出一点空间。
            if failed_key != "s":
                self.phase = "换侧"
                self.backed = True
                return self._move(
                    "s",
                    0.28 if blocked else 0.38,
                    "回溯受阻，后退换侧" if blocked else "两侧已探索，调整起点再试",
                )
        self.phase = "沿墙"
        return self._slide(
            "回溯受阻，就地换侧" if blocked else "回溯结束，换侧寻找入口"
        )

    def _return(self, moved: bool) -> Action:
        if not self.trail or self.hit.near(self.here):
            return self._switch(False)
        self.return_still = 0 if moved else self.return_still + 1
        if self.return_still >= 2 or self.now - self.return_since >= min(
            7.0, self.limit * 0.15
        ):
            return self._switch(True)
        step = self.trail[-1]
        return self._move(INVERSE[step.key], step.duration, "按原路线回溯")

    def _slide(self, note: str = "") -> Action:
        # 小障碍先找窄缺口。仅在第一侧长时间未找到入口时才为回程留出余量。
        steps = FLAT_SLIDES if self.flat else SLIDE_SECONDS
        if self.slides >= len(steps) or (
            not self.switched
            and self.slides >= 5
            and self.now - self.began >= self.limit * 0.5
            and not self.on_stairs
            and self.stair_x is None
        ):
            return self._blocked("沿墙未找到入口")
        self.phase = "微调" if not self.slides else "沿墙"
        duration = steps[self.slides]
        self.slides += 1
        self.forward = 0
        self.forward_reference = None
        self.forward_still = 0
        self.stalled_at = None
        self.walked = 0
        self.on_stairs = False
        self.no_stairs = 0
        delta = self.stair_x - 960 if self.stair_x is not None else None
        if delta is not None and delta * (1 if self.side == "d" else -1) > 248:
            # 离楼梯还远时不一寸寸挪，靠近入口再收步，防止跨过台阶。
            duration = min(0.55, max(0.22, (abs(delta) - 120) / 1100))
            self.phase = "沿墙"
        elif (
            self.phase == "微调"
            and self.road is not None
            and self.road[0 if self.side == "a" else 2] >= 75
            and self.road[1] < 40
        ):
            duration = 0.32
            self.phase = "沿墙"
        elif self.phase == "微调":
            note = note or "小幅侧移寻找缺口"
        return self._move(
            self.side,
            duration,
            note or "沿墙寻找通道或楼梯",
        )

    def _passed(self) -> bool:
        origin = self.hit.target
        t = self.here.target
        if self.forward < 2 or (self.on_stairs and self.no_stairs < 2):
            return False
        # 已比撞墙时更近，或已走出楼梯、进入上层通道。不能要求平台也在原半径内。
        if (
            t
            and t.metres is not None
            and origin.metres is not None
            and t.metres < origin.metres - 0.50
        ):
            return True
        if self.forward < 3 or self.walked < 0.7:
            return False
        elevated = t and origin.y < 345 and t.y > origin.y + 95
        if self.on_stairs and (self.open or elevated or self.walked >= 1.15):
            return True
        if self.walked >= 1.45 and (self.open or elevated or t is None):
            return True
        return bool(elevated and self.open)

    def _cross(self) -> Action:
        self.phase = "登阶" if self.on_stairs else "通过入口"
        d = self.here.target.metres if self.here.target else None
        step = 0.46 if self.open or self.flat else 0.38
        if d is not None:
            step = min(step, max(0.12, (d - 1.4) / 8.5))
        if not self.forward:
            return self._move(
                "w", step, "试走楼梯入口" if self.on_stairs else "保持朝向试探通道"
            )
        return self._move(
            "w", 1.15, "沿楼梯继续前进" if self.on_stairs else "沿通道继续前进", True
        )

    def _record(self, action: Step, changed: bool) -> bool:
        if self.phase == "回溯":
            return action.start.moved_to(self.here, changed)
        # 连续前进时，慢速挪动可能单帧不足 0.22 米。累积到足以确认位移再更新基准。
        start = action.start
        if action.key == "w" and self.forward:
            start = self.forward_reference or start
        moved = start.moved_to(self.here, changed)
        if action.key == "w":
            self.forward_reference = None if moved else start
        if not moved:
            return moved
        # 连续 W 可能被下一帧提前打断，侧移和短步由执行器按给定时长完成。
        duration = action.duration
        if action.key == "w" and self.forward:
            duration = min(duration, max(0.05, self.now - self.sent))
        self.trail.append(Step(start, action.key, duration))
        if action.key == "w":
            self.forward += 1
            self.walked += duration
        return True

    def tick(self, f: Frame, t: Target | None, now: float) -> Action | None:
        self.now = now
        self.here = Place(t, f.view)
        self.road = f.road
        if t and t.metres is not None and t.metres <= 1.7:
            return None
        if now - self.began >= self.limit:
            return (
                Action("fail", f"绕障已满 {self.limit:g} 秒，仍未找到通路")
                if t
                else None
            )
        if self.limit - (now - self.began) < 0.05:
            return Action("wait", "复核绕障结果", wait=0.05)
        stamp = f.stamp if f.stamp is not None else now
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return Action("wait", "等待新的绕行画面")
        self.last_stamp = stamp
        last, self.pending = self.pending, None
        moved = self._record(last, f.changed) if last else True
        if self.phase == "回溯":
            if last and moved and self.trail:
                self.trail.pop()
            return self._return(moved)
        if last and moved and len(self.trail) >= 4:
            for i, step in enumerate(self.trail[:-3]):
                if step.start.near(self.here) and any(
                    not step.start.near(p.start) for p in self.trail[i + 1 :]
                ):
                    del self.trail[i:]
                    return self._blocked("绕行再次经过同一位置")

        # 多帧位置一致才确认台阶。楼梯延伸时锁住原朝向，不跟着侧面的路标转。
        stairs = f.stairs
        if stairs is not None:
            self.flat = False
        center = stairs is not None and abs(stairs - 960) <= 248
        self.open = bool(f.road and f.road[1] >= 50)
        if center:
            self.stair_hits = (
                self.stair_hits + 1
                if self.stair_x is not None and abs(stairs - self.stair_x) < 200
                else 1
            )
            self.no_stairs = 0
            if self.stair_hits >= 2:
                self.on_stairs = True
        else:
            self.stair_hits = 0
            self.no_stairs += 1
        self.stair_x = stairs
        self.hidden_forward = (
            self.hidden_forward + 1 if last and last.key == "w" and t is None else 0
        )
        if last and last.key == "w":
            # 连续前进后标记消失且路面仍连通，让岔路检查接手。
            # 横移、短暂遮挡与尚未走完的台阶均不满足该条件。
            if (
                self.hidden_forward >= 2
                and self.forward >= 2
                and self.walked >= 0.55
                and not self.on_stairs
                and stairs is None
                and f.road
                and max(f.road) >= 55
            ):
                return None
            if self._passed():
                return None
            if moved:
                self.still = 0
                self.forward_still = 0
                self.stalled_at = None
                if self.walked >= 3.4:
                    if self.open or self.on_stairs or not t:
                        return None
                    return self._blocked("未确认通道出口")
                return self._cross()
            if self.forward:
                # 以真实停滞时间复核。高帧率下短短两帧可能只覆盖起步动作。
                if self.stalled_at is None:
                    self.stalled_at = now
                self.forward_still += 1
                if self.forward_still < 3 or now - self.stalled_at < 1.15:
                    return self._cross()
                # 已实质接近路标，保留这段进展，从当前位置再找缺口。
                origin = self.hit.target
                if (
                    not self.on_stairs
                    and t
                    and t.metres is not None
                    and origin.metres is not None
                    and t.metres < origin.metres - 0.6
                ):
                    return None
            if self.forward >= 2:
                if (self.on_stairs and self.no_stairs >= 2) or not t:
                    return None
                return self._blocked("通道尽头仍然受阻")
            return self._slide()
        if last and last.key == "s":
            return self._slide()
        if last and last.key in ("a", "d"):
            self.still = 0 if moved else self.still + 1
            if self.still == 1 and self.slides == 1 and not self.backed:
                # 极短的侧移可能不足以触发画面变化，先验证前方能否通过。
                return self._cross()
            if self.still and not self.backed:
                self.backed = True
                return self._move("s", 0.38, "侧面受阻，后退避开墙角")
            if self.still >= 2:
                return self._blocked("侧面道路封闭")
        if center and self.stair_hits == 1 and self.phase != "复核楼梯":
            self.phase = "复核楼梯"
            return Action("wait", "复核楼梯入口", wait=0.12)
        if self.on_stairs:
            return self._cross()
        if self.slides:
            # 台阶还在当前侧时继续平移。即便地面识别被台阶干扰也会定期试走。
            ahead = (
                stairs is not None
                and (stairs - 960) * (1 if self.side == "d" else -1) > 248
            )
            if not ahead:
                return self._cross()
        return self._slide()
