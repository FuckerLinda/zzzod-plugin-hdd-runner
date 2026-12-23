"""纯决策层。只处理一关，用时由宿主提供，暂停时间不计。"""

from __future__ import annotations

import time

from .encounter import Encounter
from .beacon import ApproachMachine
from .canister import ClearCanisters
from .probe import clear_to_probe
from .search import Search
from .obstacle import Breakable, Detour
from .prompts import VerifiedButton
from .schema import Action, Frame, Options, Target, click
from .wall import Place, WallFollower
from .local_route import LocalBypass, obvious_opening
from .stair_route import StairRoute, high_obstacle

GUIDE_KINDS = ("引导气泡", "交互点")
GUIDE_TIMEOUT = 30.0


def pick(targets: tuple[Target, ...], last: Target | None) -> Target | None:
    # 已锁定的路标优先，避免两块路标在画面中心附近交替。
    def cost(t: Target) -> float:
        base = abs(t.x - 960) / 800 + (1 - t.score)
        if t.metres is not None:
            base -= 0.27
        if last is not None:
            base += abs(t.x - last.x) / 700 + abs(t.y - last.y) / 700
            if t.kind == last.kind:
                base -= 0.28
            if last.metres is not None and t.metres is not None:
                base += min(abs(t.metres - last.metres) / 9, 1.6)
        return base

    return min(targets, key=cost, default=None)


class Navigator:
    """跟随路标，沿气泡和感叹号持续前进。受阻时先试普攻，再沿墙绕行。"""

    def __init__(
        self,
        search_seconds: int = 45,
        first_step: bool = True,
        bypass_seconds: int = 60,
    ):
        self.first_step = first_step
        self.bypass_seconds = bypass_seconds
        self.wall_start: float | None = None
        self.search = Search(search_seconds)
        self.last: Target | None = None
        self.follow_until = -1.0
        self.stable = 0
        self.lost = 0
        self.no_progress = 0
        self.steps = 0
        self.prev_step = False
        self.best: float | None = None
        self.recoveries = 0
        self.detour: Detour | None = None
        self.wall: WallFollower | LocalBypass | StairRoute | None = None
        self.last_opening = ""
        self.flat_since = None
        self.flat_metres = None
        self.last_grid_stamp = -1.0
        self.seal_stamp = None
        self.good_side = ""
        self.good_until = self.gained_until = -1.0
        self.grid_samples = 0
        self.visited: list[tuple[Place, str]] = []
        self.obstacle = Breakable()
        self.guide_since: float | None = None
        self.pin_seen = False
        self.last_approach = -10.0
        self.last_guide_stamp = -10.0
        self.blocked_distance: float | None = None
        self.stalled_since: float | None = None
        self.turns = 0
        self.gain = 0.035  # 1080p 的水平像素偏差到角度，按实际回馈更新
        self.prev_turn = 0.0
        self.activated = 0
        self.approach_wait = 0

    @property
    def scans(self):
        return self.search.turns + self.search.guided + self.search.road.turns

    def status(self, now: float):
        return self.wall.status(now) if self.wall else self.search.status(now)

    def stopped(self, now: float | None = None):
        """暂停前进期间的静止画面不能作为卡住证据。"""
        self.prev_step = False
        self.good_until = self.gained_until = -1.0
        if now is None:
            self.search.road.stop()
        else:
            self.search.road.pause(now)
        self.obstacle.samples.clear()
        self._reset_grid()

    def _reset_grid(self):
        self.seal_stamp = None
        self.flat_since = None
        self.grid_samples = 0
        self.last_opening = ""

    def _check_grid(
        self, f: Frame, t: Target, prior: Target | None, now: float, stamp: float
    ):
        # 只在副本 HUD 和可读米数下提前绕行。转镜、连续走近时不把墙的外观当成碰撞。
        if (
            not f.passage
            or not f.road
            or not f.hud
            or (f.stairs is not None and t.y >= 308)
            or f.activate
            or f.interact
            or f.indicators
            or f.alarm
            or f.contact
            or f.notice
            or f.bars
            or f.short_bars
            or f.boss
            or t.kind != "距离"
            or t.metres is None
            or t.metres <= 2.5
            or abs(t.x - 960) > 320
            or stamp <= self.last_grid_stamp
        ):
            self._reset_grid()
            return False
        opening = obvious_opening(f, t)
        same = (
            prior
            and prior.kind == t.kind
            and prior.metres is not None
            and abs(t.metres - prior.metres) <= 0.18
            and abs(t.y - prior.y) < 50
            and abs(t.x - prior.x) < 100
            and 0 < stamp - self.last_grid_stamp <= 1.6
        )
        self.last_grid_stamp = stamp
        if (
            same
            and opening
            and self.last_opening == opening
            and not self.visited
            and not self.recoveries
            and not self.prev_turn
        ):
            self._reset_grid()
            return True
        self.last_opening = opening
        if not same or not self.prev_step or f.passage.box or abs(self.prev_turn) > 5.1:
            self.flat_since = None
            self.grid_samples = 0
            return False
        if self.flat_since is None or abs(t.metres - self.flat_metres) > 0.22:
            self.flat_since = stamp
            self.flat_metres = t.metres
            self.grid_samples = 0
        self.grid_samples += 1
        if self.grid_samples < 2 or stamp - self.flat_since < 0.38:
            return False
        # 同一距离停留，且有明显的绕行方向或两侧都被挤住。不确定时保留 0.4.9 的普攻清障。
        p = f.passage
        if (
            f.stairs is not None
            or min(p.left_risk, p.right_risk) >= 65
            or abs(p.left_risk - p.right_risk) >= 25
            or abs(p.left - p.right) > 32
            or p.rail
            or p.opening
            or now < self.good_until
            or now < self.gained_until
        ):
            self._reset_grid()
            return True
        return False

    def _follow_guide(
        self, target: Target, frame: Frame, now: float, stamp: float
    ) -> Action:
        pin = target.kind == "交互点"
        offset = target.x - 960
        # 气泡出现得早，允许更大的移动中纠偏。接近交互点后收窄角度。
        if abs(offset) > (160 if pin else 215):
            self.prev_step = False
            self.stalled_since = None
            self.prev_turn = max(-26, min(26, offset * self.gain * 0.84))
            return Action("turn", "对准目标", value=round(self.prev_turn, 2), wait=0.16)

        # 没有米数时相邻两帧可能几乎一样。持续静止才试绕行，不按帧数判失败。
        if not self.prev_step or frame.changed or self.prev_turn:
            self.stalled_since = None
        elif self.stalled_since is None:
            self.stalled_since = now
        elif now - self.stalled_since >= 2.0 and self.recoveries < 3:
            self.prev_step = False
            return self._recover(target, frame, now)

        self.prev_step = True
        self.last_approach = stamp
        self.prev_turn = (
            max(-5.0, min(5.0, offset * self.gain * 0.76)) if abs(offset) > 48 else 0
        )
        # 每帧续按 W，value 仅给执行器限制最后一次读数的有效期。
        return Action(
            "move",
            "靠近感叹号，等待交互键" if pin else "靠近引导气泡",
            key="w",
            value=1.0 if pin else 1.4,
            continuous=True,
            steer=round(self.prev_turn, 2),
            wait=0.06,
        )

    def tick(self, frame: Frame, now: float | None = None) -> Action:
        if now is None:
            now = frame.stamp if frame.stamp is not None else time.monotonic()
        stamp = frame.stamp if frame.stamp is not None else now
        sealed = bool(
            frame.hud
            and frame.passage
            and frame.passage.closed
            and frame.road
            and frame.stairs is None
            and not (
                frame.interact
                or frame.activate
                or frame.indicators
                or frame.alarm
                or frame.contact
                or frame.notice
                or frame.bars
                or frame.short_bars
                or frame.boss
            )
        )
        if not sealed or not frame.targets:
            self.seal_stamp = None
        if frame.targets or frame.activate:
            self.search.probe.cancel(now)
            if not frame.activate and all(t.kind == "距离" for t in frame.targets):
                # 闪回一帧的圆标先停步复核。第二帧仍在才交给跟标并清空探路状态。
                self.search.road.pause(now)
            else:
                self.search.road.stop()
        target = pick(frame.targets, self.last)
        if self.wall is not None:
            # 即使路标移出视野，仍保留绕行方向和回程记录，禁止原地寻敌抢走镜头。
            wall = self.wall
            local = target is not None and target.kind in GUIDE_KINDS
            interrupted = (
                not frame.hud
                or frame.interact
                or frame.activate
                or frame.alarm
                or frame.bars
                or frame.short_bars
                or frame.boss
                or frame.notice
                or frame.contact
            )
            if (
                not interrupted
                and isinstance(wall, StairRoute)
                and now - wall.began < wall.limit
            ):
                hint = target.kind if local else "方向" if frame.indicators else ""
                if wall.check_hint(hint, stamp):
                    return Action("wait", "停步复核沿墙途中出现的提示", wait=0.09)
            interrupted = interrupted or frame.indicators
            if not local and not interrupted:
                # 普通绕障过程中才看到楼梯，也沿用原碰撞点与剩余时间。
                if (
                    isinstance(wall, LocalBypass)
                    and (frame.stairs is not None or sealed)
                    and frame.passage
                ):
                    prior_offset = wall.offset
                    self.wall = wall = StairRoute(
                        wall.hit, frame, wall.began, wall.limit, ""
                    )
                    wall.offset = prior_offset
                action = wall.tick(frame, target, now)
                if action is not None:
                    if target:
                        self.last = target
                    return action
                if wall.forward >= 2 and wall.phase in ("通过入口", "登阶"):
                    # 确实走通的侧边在接下来的窄口仍有用。短暂保留，转镜、切目标时清除。
                    self.good_side, self.good_until = wall.side, now + 3.0
                else:
                    self.visited.append((wall.hit, wall.side))
            self.wall = None
            self.best = self.stalled_since = None
            self.no_progress = self.steps = self.stable = self.lost = 0
            self.approach_wait = 0
            self.prev_step = False
            self.prev_turn = 0
            if interrupted:
                return Action("wait", "暂停绕障，复核交互或敌情")
            if (
                target
                and target.kind == "距离"
                and abs(target.x - 960) <= 175
                and wall.forward >= 2
                and wall.phase in ("通过入口", "登阶")
            ):
                # 已连续验证直行有效，保留一次确认，避免刚进窄口就松开 W。
                self.stable = 1
            if target is None:
                # 正向穿过缺口以后，丢标可能意味着到达新的路口。
                # 侧移时标记滑出屏幕仍走下方的回看流程，不把横移当作到站。
                if (
                    not isinstance(wall, StairRoute)
                    and wall.phase in ("通过入口", "登阶")
                    and wall.forward >= 2
                    and self.last is not None
                    and abs(self.last.x - 960) <= 420
                ):
                    self.search.clear()
                    self.follow_until = now + 3.0
                    return self._search(frame, now)
                # 固定朝向横移后，原路标通常落在反侧。先回看一次，再交给常规搜索。
                self.search.start = now
                return Action(
                    "turn",
                    "绕行后回看路标",
                    value=-42 if wall.side == "d" else 42,
                    wait=0.32,
                )
        if target is None:
            self._reset_grid()
            self.obstacle.samples.clear()
            if (
                self.prev_step
                and self.last
                and self.last.kind in GUIDE_KINDS
                and not sealed
                and self.stable >= 2
                and 0 < stamp - self.last_approach <= 1.35
                and abs(self.last.x - 960) < 110
                and not (
                    frame.indicators
                    or frame.interact
                    or frame.advance
                    or frame.activate
                    or frame.alarm
                    or frame.bars
                    or frame.short_bars
                    or frame.boss
                )
            ):
                # 只跨过一帧遮挡。下一帧仍没有目标就松键搜索。
                self.prev_step = False
                return Action(
                    "move",
                    "提示淡出，沿原方向靠近一步",
                    key="w",
                    continuous=True,
                    value=0.48 if self.last.kind == "引导气泡" else 0.28,
                    wait=0.06,
                )
            return self._search(frame, now)
        local = target.kind in GUIDE_KINDS
        carry = False
        if local:
            fresh = stamp > self.last_guide_stamp
            # 只在首次看见感叹号时给予新的交互时间。两种提示交替或偶尔漏检不续期。
            if self.guide_since is None or (
                fresh and target.kind == "交互点" and not self.pin_seen
            ):
                self.guide_since = now
                self.pin_seen = target.kind == "交互点"
            if now - self.guide_since >= GUIDE_TIMEOUT:
                return Action(
                    "fail", f"已持续靠近提示 {GUIDE_TIMEOUT:g} 秒，仍未出现交互键"
                )
            if not fresh:
                return Action("wait", "等待新的交互点画面", wait=0.12)
            carry = (
                self.last is not None
                and self.stable >= 2
                and (
                    self.prev_step
                    or (
                        self.last.kind in GUIDE_KINDS
                        and 0 < stamp - self.last_approach <= 1.35
                    )
                )
                and abs(self.last.x - 960) <= 175
                and abs(target.x - 960) <= 160
            )
            if (
                stamp - self.last_guide_stamp > 2.5
                and self.last
                and self.last.kind in GUIDE_KINDS
            ):
                self.stable = 0
                carry = False
            self.last_guide_stamp = stamp
        if self.last and target.kind != self.last.kind:
            self.stable = self.steps = self.no_progress = 0
            self.detour = self.best = self.stalled_since = None
            self.prev_step = False
            self.prev_turn = 0
            self.turns = self.recoveries = self.approach_wait = 0
            self.obstacle.samples.clear()
            self.visited.clear()
            self.wall_start = None
            self.blocked_distance = None
            self.follow_until = -1.0
        self.lost = 0
        self.search.previous = ()
        prior = self.last
        if (
            not prior
            or target.kind != "距离"
            or prior.kind != target.kind
            or abs(self.prev_turn) > 16
            or abs(prior.x - target.x) > 430
            or abs(prior.y - target.y) > 300
            or self.search.road.moved
        ):
            self.good_until = self.gained_until = -1.0
        elif target.metres is not None and prior.metres is not None:
            gain = prior.metres - target.metres
            if abs(gain) > 7:
                self.good_until = self.gained_until = -1.0
            elif self.prev_step and 0.25 <= gain <= 6 and stamp > self.last_grid_stamp:
                self.gained_until = now + 2.5
                # 只有实际走近后才记住方向，避免把顶墙时的转镜当成进展。
                if now >= self.good_until and 0.9 <= abs(self.prev_turn) <= 8.1:
                    self.good_side = "d" if self.prev_turn > 0 else "a"
                    self.good_until = now + 2.5
        self.last = target
        if self.detour is not None:
            a = self.detour.tick(target, frame.changed)
            if a is not None and not (local and a.kind == "fail"):
                return a
            self.detour = None
            self.stable = 1
            self.best = target.metres
            self.steps = self.no_progress = 0
            self.stalled_since = None
            self.prev_step = False
            self.prev_turn = 0
            prior = target
        if carry:
            # 气泡变成感叹号时图标纵坐标可能突变，沿正前方继续走。
            self.stable = max(1, self.stable)
        elif (
            prior is None
            or abs(target.x - prior.x) > 430
            or abs(target.y - prior.y) > 300
        ):
            self.stable = 0
            self.prev_turn = 0
        self.stable += 1
        if sealed and target.kind == "距离" and abs(target.x - 960) < 430:
            if (
                self.seal_stamp is None
                or stamp - self.seal_stamp > 1.6
                or self.stable < 2
            ):
                self.seal_stamp = stamp
                self.prev_step = False
                return Action("wait", "路标前疑似横挡，停步复核", wait=0.1)
            if stamp <= self.seal_stamp:
                return Action("wait", "等待新的横挡画面", wait=0.1)
            self.search.clear()
            if frame.passage.box and self.obstacle.hits < 1:
                self.obstacle.hits += 1
                self.seal_stamp = stamp
                return Action("attack", "横挡可能是箱体，普攻清障", wait=0.42)
            return self._recover(target, frame, now)
        self.seal_stamp = None
        grid_ready = self._check_grid(frame, target, prior, now, stamp)
        if self.stable < 2:
            return Action("wait", "确认目标位置")
        if self.search.road.moved:
            # 走过无标记路段后确认的新目标，不沿用上一个障碍的用时和清障次数。
            self.wall_start = self.blocked_distance = None
            self.visited.clear()
            self.recoveries = 0
            self.obstacle = Breakable()
        self.search.clear()
        if local:
            return self._follow_guide(target, frame, now, stamp)
        self.guide_since = None
        self.pin_seen = False
        if grid_ready:
            return self._recover(target, frame, now)
        straight = (
            self.prev_step
            # 沿路标持续按 W 时允许少量纠偏，仍须由连续读数证明位置没变。
            and abs(self.prev_turn) <= 2.25
            and not (frame.interact or frame.activate or frame.indicators)
            and not (
                frame.alarm
                or frame.bars
                or frame.short_bars
                or frame.boss
                or frame.notice
                or frame.contact
            )
        )
        flat = frame.road is not None and frame.stairs is None and target.y >= 320
        # 图像仍像可破坏箱体时保留普攻优先。
        if self.obstacle.check(target, stamp, straight, flat=flat):
            self.prev_step = False
            self.steps = self.no_progress = 0
            self.stalled_since = None
            if (
                self.obstacle.hits >= 2
                and target.y < 320
                and frame.road is not None
                and frame.road[1] < 35
            ):
                # 高处路标下方没有通路，清障一次仍未移动就查找侧面的入口。
                return self._recover(target, frame, now)
            return Action(
                "attack",
                f"直行距离不变，普攻清障（第 {self.obstacle.hits} 次）",
                wait=0.42,
            )
        if self.prev_step:
            self._progress(target, frame.changed)
            self.prev_step = False
        if not self.no_progress:
            self.stalled_since = None
        elif self.stalled_since is None:
            self.stalled_since = frame.stamp
        if self.no_progress >= 4 and (
            frame.stamp is None
            or self.stalled_since is None
            or frame.stamp - self.stalled_since >= 0.65
            or self.no_progress >= 10
        ):
            return self._recover(target, frame, now)
        offset = target.x - 960
        if self.prev_turn and prior:
            moved = prior.x - target.x
            if 45 < abs(moved) < 430 and self.prev_turn * moved > 0:
                self.gain = 0.6 * self.gain + 0.4 * max(
                    0.012, min(0.075, abs(self.prev_turn / moved))
                )
        self.prev_turn = 0
        d = target.metres
        open_lane = (
            frame.road is not None and frame.road[1] >= 50 and not self.no_progress
        )
        cruise = (d is None and target.score >= 0.70) or (
            d is not None and d > (3.6 if open_lane else 5.0)
        )
        # 空旷路段用按住 W 加转镜代替停下来对准，近处交互仍精调。
        wide = open_lane and d is not None and d > 5.0
        alignment = (260 if wide else 175) if cruise else 78
        if abs(offset) > alignment:
            self.follow_until = -1.0
            self.turns += 1
            if self.turns > 14:
                return Action("fail", "反复转向仍无法对准目标，请检查镜头灵敏度")
            self.prev_turn = max(
                -26, min(26, offset * self.gain * (0.98 if wide else 0.84))
            )
            return Action("turn", "对准目标", value=round(self.prev_turn, 2), wait=0.26)
        self.turns = 0
        if target.kind == "距离":
            self.follow_until = now + 3.0
        if d is not None and d <= 1.7:
            self.approach_wait += 1
            if frame.activate and self.activated < 2:
                self.activated += 1
                return Action("attack", "按提示启动装置", wait=0.75)
            if self.approach_wait <= 3:
                return Action("wait", "接近目标，等待交互或遇敌", wait=0.24)
            if self.approach_wait > 9:
                return Action("fail", "已到路标附近但未触发下一步，请检查交互条件")
        else:
            self.approach_wait = 0
        self.prev_step = True
        if cruise:
            # value 是最后一帧允许继续按住的最长时间。新读数到达就更新期限。
            if (
                frame.passage
                and not frame.passage.box
                and not frame.stairs
                and min(frame.passage.left_risk, frame.passage.right_risk) >= 68
                and self.grid_samples
                and abs(offset) <= 175
            ):
                self.prev_turn = 0
            elif wide and abs(offset) > 95:
                self.prev_turn = max(-8.0, min(8.0, offset * self.gain * 0.92))
            elif abs(offset) > 48:
                self.prev_turn = max(-5.0, min(5.0, offset * self.gain * 0.76))
            return Action(
                "move",
                "沿路标连续前进",
                key="w",
                value=0.72 if d is None else round(min(1.4, (d - 1.6) / 8.5), 2),
                continuous=True,
                steer=round(self.prev_turn, 2),
                sprint=bool(
                    open_lane
                    and d is not None
                    and d >= 11
                    and abs(offset) <= 85
                    and frame.stairs is None
                    and target.kind == "距离"
                    and not (
                        frame.interact
                        or frame.activate
                        or frame.indicators
                        or frame.bars
                        or frame.short_bars
                        or frame.alarm
                        or frame.contact
                        or frame.notice
                        or frame.boss
                        or self.grid_samples
                    )
                    and (
                        not frame.passage
                        or (
                            not frame.passage.box
                            and not frame.passage.rail
                            and min(frame.passage.left_risk, frame.passage.right_risk)
                            < 68
                        )
                    )
                ),
                wait=0.075,
            )
        dur = 0.32 if d is None else min(0.42, max(0.09, (d - 1.4) / 8.5))
        return Action(
            "move",
            "接近路标" if d is None else f"接近目标 {d:g} 米",
            key="w",
            value=round(dur, 2),
            wait=0.12,
        )

    def _progress(self, t: Target, changed: bool):
        self.steps += 1
        if t.metres is not None:
            if (
                self.best is None
                or t.metres < self.best - 0.48
                or t.metres > self.best + 9
            ):
                self.steps = self.no_progress = 0
                self.best = t.metres
                if (
                    self.blocked_distance is None
                    or t.metres < self.blocked_distance - 0.8
                ):
                    self.recoveries = 0
                    self.blocked_distance = None
                    self.wall_start = None
                    self.visited.clear()
            else:
                self.no_progress += 1
        elif not changed:
            self.no_progress += 1
        else:
            self.no_progress = max(0, self.no_progress - 1)

    def _recover(self, target: Target, frame: Frame, now: float) -> Action:
        self.obstacle.samples.clear()
        self._reset_grid()
        visual = target.kind == "距离" and frame.road is not None
        if not visual and self.recoveries >= 3:
            return Action("fail", "反复绕行仍未接近目标，请检查路线或机关后接管")
        if self.blocked_distance is None:
            self.blocked_distance = target.metres
        prefer_right = target.x > 1005
        if self.recoveries % 2:
            prefer_right = not prefer_right
        self.recoveries += 1
        self.no_progress = self.steps = 0
        self.stalled_since = None
        self.prev_turn = 0
        self.prev_step = False
        if visual:
            self.follow_until = -1.0
            hit = Place(target, frame.view)
            # 未实际接近前重新碰壁，沿用原计时。走过的方向只影响先试哪一边。
            if self.wall_start is None:
                self.wall_start = now
            self.visited = self.visited[-6:]
            avoid = next(
                (side for place, side in reversed(self.visited) if place.near(hit)),
                "",
            )
            self.stable = 0
            prefer = ""
            p = frame.passage
            if p and not p.box and frame.stairs is None:
                if now < self.good_until:
                    prefer = self.good_side
                elif now < self.gained_until and p.opening:
                    prefer = "d" if p.opening > 0 else "a"
                if prefer == avoid:
                    prefer = ""
            self.good_until = self.gained_until = -1.0
            if high_obstacle(frame, target, cleared=self.obstacle.hits >= 2):
                self.wall = StairRoute(
                    hit, frame, self.wall_start, self.bypass_seconds, avoid
                )
                if prefer:
                    self.wall.prefer = prefer
                return self.wall.tick(frame, target, now) or Action(
                    "wait", "复核高处入口"
                )
            if frame.passage and frame.stairs is None:
                self.wall = LocalBypass(
                    hit, frame, self.wall_start, self.bypass_seconds, avoid, prefer
                )
                return self.wall.tick(frame, target, now) or Action(
                    "wait", "复核绕行起点"
                )
            self.wall = WallFollower(
                hit,
                frame,
                self.wall_start,
                self.bypass_seconds,
                avoid,
                cleared=self.obstacle.hits >= 2,
            )
            return self.wall.tick(frame, target, now) or Action("wait", "复核绕行起点")
        self.detour = Detour(target, prefer_right)
        return self.detour.tick(target, False) or Action(
            "wait", "核实近距离交互", wait=0.2
        )

    def _search(self, frame: Frame, now: float) -> Action:
        # 把刚刚跟标的事实和本帧路面读数分开。清障、短暂遮挡或首帧没有
        # 路面数据，均不能让之后的岔路检查永久失效。转镜寻敌后不再沿旧方向走。
        if (
            self.last is not None
            and self.last.kind == "距离"
            and (now <= self.follow_until or (self.stable >= 2 and self.prev_step))
            and self.detour is None
            and not self.search.turns
            and not self.search.guided
            and not self.search.probe.phase
            and not (
                frame.indicators
                or frame.activate
                or frame.interact
                or frame.contact
                or frame.alarm
                or frame.bars
                or frame.short_bars
                or frame.boss
                or frame.notice
            )
        ):
            self.search.road.arm(frame.stamp if frame.stamp is not None else now)
        self.lost += 1
        self.stable = 0
        self.prev_step = False
        self.prev_turn = 0
        if self.lost > 2 and frame.activate and self.activated < 2:
            self.activated += 1
            return Action("attack", "按提示攻击装置", wait=0.85)
        action = self.search.tick(frame, now, self.last, self.lost, self.first_step)
        if action.kind == "turn":
            self.detour = None
            # 目标已丢失并重新搜索，下一处交互点不继承旧提示花费的时间。
            if self.search.start is not None and now - self.search.start >= 4.0:
                self.guide_since = None
                self.pin_seen = False
        return action


class Mission:
    def __init__(self, opt: Options, now: float = 0.0):
        self.opt = opt
        self.start = now
        self.seen = False
        self.entered = False
        self.live = 0
        self.finish = VerifiedButton("结算完成")
        self.briefing = VerifiedButton("挑战说明的确认")
        self.return_page = ""
        self.reward = VerifiedButton("获得奖励的确认")
        self.loot = VerifiedButton("鸣徽战利品的确定")
        self.stuck = False
        self.last_talk = ""
        self.same_talk = 0
        self.talk_since = now
        self.result_start = None
        self.fighting = False
        self.encounter = Encounter()
        self.machine = ApproachMachine()
        self.canisters = ClearCanisters()
        self.fight_reason = ""
        self.wave_start = now
        self.waves = 0
        self.last_enemy = now
        self.lost_hud: float | None = None
        self.target_frames = 0
        self.nav = self._new_navigator()
        self.uses = 0
        self.dialog_steps = 0
        self.last_use = -100.0

    def _new_navigator(self) -> Navigator:
        return Navigator(
            self.opt.search_seconds,
            first_step=self.waves == 0,
            bypass_seconds=self.opt.bypass_seconds,
        )

    @property
    def leaving(self) -> bool:
        return self.finish.attempts > 0

    def _stall(self, note: str) -> Action:
        # 只将明确的卡关交给退出流程，普通失败、危险提示、人工选择均不在此列。
        self.stuck = True
        return Action("fail", note)

    def tick(self, f: Frame, now: float) -> Action:
        self.stuck = False
        probe = self.nav.search.probe
        if (
            not f.hud
            or self.fighting
            or f.interact
            or f.bars
            or f.short_bars
            or f.boss
            or f.machines
            or f.loot
            or f.briefing
            or f.reward
            or f.alarm
        ):
            self.canisters.cancel()
        if not clear_to_probe(f):
            probe.cancel(now)
        if not f.loot:
            self.loot.clear()
        if not f.talk:
            self.last_talk = ""
            self.same_talk = 0
        if not f.hud or f.briefing or f.reward or f.loot:
            self.encounter.clear()
            self.machine = ApproachMachine()
        if f.failed or f.blocked:
            return Action("fail", f.failed or f.blocked)
        if f.loot or f.briefing:
            self.entered = True
        if self.result_start is not None and now - self.result_start > 60:
            return Action("fail", "结算超时，未核实已返回 HDD 或街区")
        if not f.reward:
            self.reward.clear()
        if not f.returned:
            self.return_page = ""
        if not f.hud and (f.victory or (f.finish and (self.seen or self.leaving))):
            if self.result_start is None:
                self.result_start = now
            self.briefing.clear()
            if not f.finish:
                self.finish.clear()
                if self.fighting:
                    return self._end_wave("停止战斗，等待结算")
                return Action("wait", "等待结算按钮出现", wait=0.4)
            action = self.finish.tick(f.finish)
            if self.fighting:
                return self._end_wave("停止战斗，验证结果")
            return action
        self.finish.clear()
        if f.reward:
            if self.fighting:
                return self._end_wave("停止战斗，核实获得奖励提示")
            self.briefing.clear()
            return self.reward.tick(f.reward)
        if self.leaving:
            # 识别到连续两帧目标页面，才计为完成。黑屏、按钮闪烁、OCR 漏字均不计数。
            if f.returned and self.return_page == f.returned:
                return Action("done", "已点击完成并返回" + f.returned)
            self.return_page = f.returned
            return Action("wait", "等待返回 HDD 或街区", wait=0.42)
        if f.exit_battle or f.exit_confirm:
            return Action("fail", "检测到手动暂停或退出提示，未自动放弃战斗")
        if now - self.start > self.opt.limit:
            return self._stall("达到单关时限，未确认结算")
        if f.loot:
            self.live = self.dialog_steps = self.uses = 0
            self.lost_hud = now
            self.briefing.clear()
            self.nav = self._new_navigator()
            if self.fighting:
                self.loot.clear()
                return self._end_wave("停止战斗，核对鸣徽战利品")
            action = self.loot.tick(f.loot)
            self.stuck = action.kind == "fail"
            return action
        if f.briefing:
            self.live = 0
            self.lost_hud = now
            self.nav = self._new_navigator()
            action = self.briefing.tick(f.briefing)
            self.stuck = action.kind == "fail"
            if self.fighting:
                return self._end_wave("停止战斗，核对挑战说明")
            return action
        self.briefing.clear()
        if not f.hud:
            return self._outside(f, now)
        self.lost_hud = None
        self.dialog_steps = 0
        self.live += 1
        was_tracking = self.machine.started is not None
        approach = self.machine.tick(f, now, self.fighting)
        if approach is not None:
            # 确认装置时中止旧路线。变蓝后由常规读图逻辑接管。
            probe.cancel(now)
            if self.machine.started is not None and not was_tracking:
                self.encounter.clear()
                self.nav = self._new_navigator()
            if approach.kind == "stop":
                return self._end_wave(approach.note)
            if approach.kind == "turn" or approach.steer:
                self.encounter.turned(now)
            if self.live >= 2:
                self.entered = self.seen = True
            return approach
        reason = self.encounter.observe(f, now, self.fighting)
        if self.live < 2:
            return Action("wait", "核对副本画面", wait=0.12)
        self.briefing.attempts = 0
        self.loot.attempts = 0
        self.result_start = None
        self.seen = True
        self.entered = True
        if reason:
            return self._engage(f, now, reason)
        if self.fighting:
            return self._battle(f, now, False)
        if f.interact:
            if self.uses >= 4:
                return self._stall("交互按钮持续存在，请检查机关或长按提示")
            if now - self.last_use < 0.95:
                return Action("wait", "等待交互生效", wait=0.2)
            self.uses += 1
            self.last_use = now
            self.nav = self._new_navigator()
            self.encounter.interacted()
            return Action("use", "尝试交互", wait=0.75)
        self.uses = 0
        if self.encounter.verify_alarm():
            self.nav.stopped(now)
            return Action("wait", "停镜复核场景中的敌袭喊话", wait=0.12)
        if self.encounter.hold_camera(f):
            self.nav.stopped(now)
            return Action("wait", "核对敌方血条", wait=0.11)
        fixed = self.nav.wall is not None or self.nav.detour is not None
        clear = self.canisters.tick(f, now, fixed)
        if clear is not None:
            probe.cancel(now)
            self.nav.stopped(now)
            if clear.kind == "turn":
                self.nav.prev_turn = self.nav.stable = 0
                self.nav.search.road.stop()
                self.encounter.turned(now)
            return clear
        moved = self.nav.prev_step
        a = self.nav.tick(f, now)
        if a.kind == "fight":
            return self._engage(f, now, a.note)
        self.stuck = a.kind == "fail"
        if self.nav.last and self.nav.stable >= 2 and (moved or a.kind == "move"):
            self.encounter.progress(self.nav.last.metres)
        if a.kind == "turn" or a.steer:
            self.encounter.turned(now)
        return a

    def _outside(self, f: Frame, now: float) -> Action:
        self.nav.stopped(now)
        self.nav.wall = None
        self.live = 0
        if self.lost_hud is None:
            self.lost_hud = now
        if self.fighting:
            return self._end_wave("操作界面消失，停止战斗")
        if f.talk and (self.seen or self.opt.mode in ("run", "auto")):
            if not self.opt.dialogue:
                return Action("fail", "等待手动对话")
            self.dialog_steps += 1
            if f.talk_key and f.talk_key == self.last_talk:
                self.same_talk += 1
            else:
                self.last_talk = f.talk_key
                self.same_talk = 1
                self.talk_since = now
            if self.same_talk >= 7 and now - self.talk_since >= 6:
                return self._stall("同一段副本对话持续未变化")
            if self.dialog_steps > 50 and not f.talk_key:
                return self._stall("重复对话次数过多")
            self.uses = 0
            self.lost_hud = now
            self.nav = self._new_navigator()
            if f.talk_key.startswith("black:") and self.same_talk % 2 == 0:
                return Action("space", "黑屏剧情无响应，改按 Space 推进", wait=0.85)
            if f.talk_key.startswith("black:"):
                return click("黑屏剧情，点击画面中央推进", f.talk, 0.85)
            return click("推进副本对话", f.talk, 0.85)
        if now - self.lost_hud > (35 if self.seen else 75):
            return self._stall("等待副本画面超时，未确认结算")
        return Action("wait", "等待加载或动画结束", wait=0.35)

    def _engage(self, f: Frame, now: float, reason: str) -> Action:
        self.last_enemy = now
        if not self.fighting:
            self.nav.search.probe.cancel(now)
            self.nav.search.road.stop()
            self.nav.wall = None
            self.fight_reason = reason
            self.wave_start = now
            self.waves += 1
            self.fighting = True
            self.target_frames = 0
        return self._battle(f, now, True)

    def _battle(self, f: Frame, now: float, confirmed: bool) -> Action:
        self.target_frames = (
            self.target_frames + 1 if f.targets and not confirmed else 0
        )
        quiet = now - self.last_enemy
        if not confirmed and (
            (quiet >= 0.65 and (f.interact or f.advance))
            or (quiet >= 2.1 and self.target_frames >= 3)
            or quiet >= 6.0
        ):
            # 刚开战后残留的一帧不足以解除重复空打保护。
            self.encounter.end_wave(now, self.last_enemy - self.wave_start >= 0.55)
            if self.encounter.empty_waves >= 4:
                return self._stall("连续四波短暂开战，未确认战斗或寻路进展")
            return self._end_wave("本轮未再检测到敌人，重新寻路")
        return Action("fight", f"自动战斗 · 第 {self.waves} 波", wait=0.025)

    def _end_wave(self, note: str) -> Action:
        self.fighting = False
        self.nav = self._new_navigator()
        self.target_frames = 0
        return Action("stop", note, wait=0.22)

    def paused(self):
        self.canisters.cancel()
        self.machine = ApproachMachine()
        self.loot.clear()
        self.last_talk = ""
        self.same_talk = 0
        self.fighting = False
        self.live = 0
        self.encounter.clear()
        self.nav = self._new_navigator()
        self.finish.clear()
        self.briefing.clear()
        self.reward.clear()
        self.return_page = ""
        self.lost_hud = None
