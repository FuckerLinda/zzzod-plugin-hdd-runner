"""纯决策层。只处理一关，用时由宿主提供，暂停时间不计。"""

from __future__ import annotations

import time

from .encounter import Encounter
from .search import Search
from .obstacle import Detour
from .prompts import VerifiedButton
from .schema import Action, Frame, Options, Target, click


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
    """远处连续跟随目标，近处短按。受阻时先绕开墙沿再恢复对准。"""

    def __init__(self, search_seconds: int = 45, first_step: bool = True):
        self.first_step = first_step
        self.search = Search(search_seconds)
        self.last: Target | None = None
        self.stable = 0
        self.lost = 0
        self.no_progress = 0
        self.steps = 0
        self.prev_step = False
        self.best: float | None = None
        self.recoveries = 0
        self.detour: Detour | None = None
        self.blocked_distance: float | None = None
        self.stalled_since: float | None = None
        self.turns = 0
        self.gain = 0.035  # 1080p 的水平像素偏差到角度，按实际回馈更新
        self.prev_turn = 0.0
        self.activated = 0
        self.approach_wait = 0

    @property
    def scans(self):
        return self.search.turns + self.search.guided

    def tick(self, frame: Frame, now: float | None = None) -> Action:
        target = pick(frame.targets, self.last)
        if target is None:
            if now is None:
                now = frame.stamp if frame.stamp is not None else time.monotonic()
            return self._search(frame, now)
        self.lost = 0
        self.search.previous = ()
        prior = self.last
        self.last = target
        if self.detour is not None:
            a = self.detour.tick(target, frame.changed)
            if a is not None:
                return a
            self.detour = None
            self.stable = 1
            self.best = target.metres
            self.steps = self.no_progress = 0
            self.stalled_since = None
            self.prev_step = False
            self.prev_turn = 0
            prior = target
        if (
            prior is None
            or abs(target.x - prior.x) > 430
            or abs(target.y - prior.y) > 300
        ):
            self.stable = 0
            self.prev_turn = 0
        self.stable += 1
        if self.stable < 2:
            return Action("wait", "确认目标位置")
        self.search.clear()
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
            return self._recover(target)
        offset = target.x - 960
        if self.prev_turn and prior:
            moved = prior.x - target.x
            if 45 < abs(moved) < 430 and self.prev_turn * moved > 0:
                self.gain = 0.6 * self.gain + 0.4 * max(
                    0.012, min(0.075, abs(self.prev_turn / moved))
                )
        self.prev_turn = 0
        d = target.metres
        cruise = (d is None and target.score >= 0.70) or (d is not None and d > 5.0)
        if abs(offset) > (175 if cruise else 78):
            self.turns += 1
            if self.turns > 14:
                return Action("fail", "反复转向仍无法对准目标，请检查镜头灵敏度")
            self.prev_turn = max(-26, min(26, offset * self.gain * 0.84))
            return Action("turn", "对准目标", value=round(self.prev_turn, 2), wait=0.26)
        self.turns = 0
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
            self.prev_turn = (
                max(-5.0, min(5.0, offset * self.gain * 0.76))
                if abs(offset) > 48
                else 0
            )
            return Action(
                "move",
                "沿路标连续前进",
                key="w",
                value=0.72 if d is None else round(min(1.4, (d - 1.6) / 8.5), 2),
                continuous=True,
                steer=round(self.prev_turn, 2),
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
            else:
                self.no_progress += 1
        elif not changed:
            self.no_progress += 1
        else:
            self.no_progress = max(0, self.no_progress - 1)

    def _recover(self, target: Target) -> Action:
        if self.recoveries >= 3:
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
        self.detour = Detour(target, prefer_right)
        return self.detour.tick(target, False) or Action(
            "wait", "核实近距离交互", wait=0.2
        )

    def _search(self, frame: Frame, now: float) -> Action:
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
        return action


class Mission:
    def __init__(self, opt: Options, now: float = 0.0):
        self.opt = opt
        self.start = now
        self.seen = False
        self.live = 0
        self.finish = VerifiedButton("结算完成")
        self.briefing = VerifiedButton("挑战说明的确认")
        self.return_page = ""
        self.reward = VerifiedButton("获得奖励的确认")
        self.result_start = None
        self.fighting = False
        self.encounter = Encounter()
        self.fight_reason = ""
        self.wave_start = now
        self.waves = 0
        self.last_enemy = now
        self.lost_hud: float | None = None
        self.target_frames = 0
        self.nav = Navigator(self.opt.search_seconds, first_step=self.waves == 0)
        self.uses = 0
        self.dialog_steps = 0
        self.last_use = -100.0

    @property
    def leaving(self) -> bool:
        return self.finish.attempts > 0

    def tick(self, f: Frame, now: float) -> Action:
        if not f.hud or f.briefing or f.reward:
            self.encounter.clear()
        if f.failed or f.blocked:
            return Action("fail", f.failed or f.blocked)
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
        if now - self.start > self.opt.limit:
            return Action("fail", "达到单关时限，未确认结算")
        if f.briefing:
            self.live = 0
            self.lost_hud = now
            self.nav = Navigator(self.opt.search_seconds, first_step=self.waves == 0)
            action = self.briefing.tick(f.briefing)
            if self.fighting:
                return self._end_wave("停止战斗，核对挑战说明")
            return action
        self.briefing.clear()
        if not f.hud:
            return self._outside(f, now)
        self.lost_hud = None
        self.dialog_steps = 0
        self.live += 1
        reason = self.encounter.observe(f, now, self.fighting)
        if self.live < 2:
            return Action("wait", "核对副本画面", wait=0.12)
        self.briefing.attempts = 0
        self.result_start = None
        self.seen = True
        if reason:
            self.last_enemy = now
            if not self.fighting:
                self.fight_reason = reason
                self.wave_start = now
                self.waves += 1
                self.fighting = True
                self.target_frames = 0
        if self.fighting:
            return self._battle(f, now, bool(reason))
        if f.interact:
            if self.uses >= 4:
                return Action("fail", "交互按钮持续存在，请检查机关或长按提示")
            if now - self.last_use < 0.95:
                return Action("wait", "等待交互生效", wait=0.2)
            self.uses += 1
            self.last_use = now
            self.nav = Navigator(self.opt.search_seconds, first_step=self.waves == 0)
            self.encounter.clear()
            return Action("use", "尝试交互", wait=0.75)
        self.uses = 0
        if self.encounter.hold_camera(f):
            return Action("wait", "核对敌方血条", wait=0.11)
        moved = self.nav.prev_step
        a = self.nav.tick(f, now)
        if self.nav.last and self.nav.stable >= 2 and (moved or a.kind == "move"):
            self.encounter.progress(self.nav.last.metres)
        if a.kind == "turn" or a.steer:
            self.encounter.turned(now)
        return a

    def _outside(self, f: Frame, now: float) -> Action:
        self.live = 0
        if self.lost_hud is None:
            self.lost_hud = now
        if self.fighting:
            return self._end_wave("操作界面消失，停止战斗")
        if f.talk and (self.seen or self.opt.mode in ("run", "auto")):
            if not self.opt.dialogue:
                return Action("fail", "等待手动对话")
            self.dialog_steps += 1
            if self.dialog_steps > 50:
                return Action("fail", "重复对话次数过多")
            self.uses = 0
            self.lost_hud = now
            self.nav = Navigator(self.opt.search_seconds, first_step=self.waves == 0)
            return click("推进副本对话", f.talk, 0.85)
        if now - self.lost_hud > (35 if self.seen else 75):
            return Action("fail", "等待副本画面超时，未确认结算")
        return Action("wait", "等待加载或动画结束", wait=0.35)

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
            return self._end_wave("本轮未再检测到敌人，重新寻路")
        return Action("fight", f"自动战斗 · 第 {self.waves} 波", wait=0.025)

    def _end_wave(self, note: str) -> Action:
        self.fighting = False
        self.nav = Navigator(self.opt.search_seconds, first_step=self.waves == 0)
        self.target_frames = 0
        return Action("stop", note, wait=0.22)

    def paused(self):
        self.fighting = False
        self.live = 0
        self.encounter.clear()
        self.nav = Navigator(self.opt.search_seconds, first_step=self.waves == 0)
        self.finish.clear()
        self.briefing.clear()
        self.reward.clear()
        self.return_page = ""
        self.lost_hud = None
