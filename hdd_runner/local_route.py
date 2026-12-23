"""视觉引导的短程绕障。固定视角比较路标、两侧景物和实按时间，转过墙角再对准路标。"""

from __future__ import annotations

from .schema import Action, DRIVE_KEYS, Frame, Passage, Target
from .wall import Place, WallFollower


def choose_side(p: Passage, t: Target, road) -> str:
    # 正值偏右。在两条路差不多时才让路标方位、脚旁路面影响选择。
    if p.closed and p.escape:
        return "d" if p.escape > 0 else "a"
    left, _, right = road or (0, 0, 0)
    bias = max(-10.0, min(10.0, (t.x - 960) / 12))
    score = p.left - p.right + bias + (right - left) * 0.12
    if not p.box:
        score += p.rail * 24 + 0.55 * p.opening
    return "d" if score >= 0 else "a"


def obvious_opening(f: Frame, t: Target) -> str:
    """斜栏或单侧开口。近处证据不充分时，需要实际走不动才启动绕行。"""
    p = f.passage
    if not p or p.box or f.stairs is not None or t.metres is None or t.metres < 5:
        return ""
    side = choose_side(p, t, f.road)
    direction = 1 if side == "d" else -1
    good, bad = (
        (p.right_risk, p.left_risk) if side == "d" else (p.left_risk, p.right_risk)
    )
    if (
        60 <= (t.x - 960) * direction <= 320
        and good <= 42
        and bad - good >= 27
        and bad >= 43
        and (p.rail == direction or (good <= 24 and bad - good >= 32))
    ):
        return side
    return ""


def _side_seconds(drive: tuple[float, ...]) -> float:
    if not drive:
        return 0.0
    _, a, d, wa, wd, sa, sd = drive
    return d - a + (wd + sd - wa - sa) * 0.707107


class LocalBypass:
    """每段在实按时间或画面条件满足后切换。换侧时补偿已沿墙走过的横向分量。"""

    def __init__(
        self,
        hit: Place,
        f: Frame,
        began: float,
        limit: float,
        avoid: str,
        prefer: str = "",
    ):
        self.hit, self.began, self.limit = hit, began, limit
        self.side = (
            ("a" if avoid == "d" else "d")
            if avoid
            else choose_side(f.passage, hit.target, f.road)
        )
        self.prefer = prefer
        self.side = prefer or self.side
        self.trimmed = self.side_blocked = self.side_moved = False
        self.corner = (
            not f.passage.box and min(f.passage.left_risk, f.passage.right_risk) >= 68
        )
        self.origin = _side_seconds(f.drive)
        self.offset = 0.0
        self.last_stamp = self.last_time = None
        self.phase = self.key = self.note = ""
        self.steps = self.switches = self.attempts = self.forward = 0
        self.duration = self.issued = self.used = self.since = 0.0
        self.anchor = hit
        self.last_move = hit
        self.progress = 0
        self.forward_at = 0.0
        self.hidden = 0
        self.fallback: WallFollower | None = None

    def status(self, now):
        if self.fallback:
            return self.fallback.status(now)
        return dict(
            wall=self.phase,
            side=self.side,
            steps=self.steps,
            switches=self.switches,
            hit=self.hit.target.metres,
            elapsed=round(now - self.began, 2),
            limit=self.limit,
            lateral=round(self.offset, 2),
            key=self.key,
            used=round(self.used, 2),
            planned=round(self.duration, 2),
        )

    def _start(self, phase, key, duration, note):
        self.phase, self.key, self.duration = phase, key, duration
        self.steps += 1
        self.used = 0.0
        self.since = self.now
        self.anchor = self.here
        self.issued = self.drive[DRIVE_KEYS.index(key)] if self.drive else 0.0
        self.note = f"局部寻路 · {note}（{'+'.join(key.upper())}）"
        if phase == "通过入口":
            self.forward = self.progress = self.hidden = 0
            self.forward_at = 0.0
            self.last_move = self.here
        return self._run()

    def _run(self):
        # 看门狗最长放行 0.82 秒。后续帧可以续按或直接换键。
        sec = min(0.82, self.duration - self.used, self.limit - (self.now - self.began))
        return Action(
            "move",
            self.note,
            key=self.key,
            continuous=True,
            value=round(max(0.04, sec), 3),
            wait=0.045,
        )

    def _forward(self):
        return self._start("通过入口", "w", 0.61, "直行穿过缺口")

    def _trim(self):
        # 短斜行接持续直行，获得小幅横向偏移，不转镜去追墙后的路标。
        self.trimmed = True
        self.attempts = max(1, self.attempts)
        return self._start(
            "微调",
            "w" + self.side,
            0.21,
            "沿刚才走通的方向向" + ("右" if self.side == "d" else "左") + "前微调",
        )

    def _approach(self):
        p = self.passage
        sign = 1 if self.side == "d" else -1
        direction = "右" if sign > 0 else "左"
        self.attempts += 1
        if self.attempts == 1 and p and not p.box:
            if self.corner:
                return self._start(
                    "退角",
                    "s" + self.side,
                    0.48,
                    f"近处两侧受阻，向{direction}后退出墙角",
                )
            if p.rail == sign:
                return self._start(
                    "斜行", "w" + self.side, 0.67, f"顺斜栏向{direction}前"
                )
        slide = (p.left_slide if sign < 0 else p.right_slide) if p else 2
        duration = min(0.68, 0.38 + 0.055 * slide + 0.16 * (self.attempts - 1))
        return self._start("侧移", self.side, duration, f"向{direction}移出墙沿")

    def _legacy(self, f, t):
        if self.fallback is None:
            self.fallback = WallFollower(
                self.here if t else self.hit,
                f,
                self.began,
                self.limit,
                self.side if f.stairs is None else "",
                cleared=True,
            )
        a = self.fallback.tick(f, t, self.now)
        self.side, self.phase, self.forward = (
            self.fallback.side,
            self.fallback.phase,
            self.fallback.forward,
        )
        return a

    def _switch(self, f, t):
        if self.switches:
            return self._legacy(f, t)
        self.trimmed = self.side_blocked = self.side_moved = False
        self.switches += 1
        self.attempts = 1
        self.side = "d" if self.side == "a" else "a"
        # 先斜退脱离突出的墙角。随后以原始横坐标为基线，走出另一侧至少半秒。
        return self._start("换侧", "s" + self.side, 0.35, "此侧不通，斜退换边")

    def _beyond(self):
        return self.offset * (1 if self.side == "d" else -1)

    def _after_crossing(self):
        if self.corner:
            return self._start(
                "斜行", "w" + self.side, 0.56, "越过原卡点，从另一侧斜向前"
            )
        return self._forward()

    def _cross_origin(self):
        # 不用路标距离下降来终止回程，否则刚刚回到原点就会再次撞上原墙。
        remaining = 0.56 - self._beyond()
        if remaining < 0.055:
            return self._after_crossing()
        return self._start("跨过原点", self.side, remaining, "横移越过原卡点")

    def tick(self, f: Frame, t: Target | None, now: float) -> Action | None:
        self.now = now
        self.here = Place(t, f.view)
        self.passage = f.passage
        self.drive = f.drive
        if t and t.metres is not None and t.metres <= 1.7:
            return None
        if self.fallback or (
            f.stairs is not None and self.phase not in ("换侧", "跨过原点")
        ):
            return self._legacy(f, t)
        if now - self.began >= self.limit:
            return (
                Action("fail", f"绕障已满 {self.limit:g} 秒，仍未找到通路")
                if t
                else None
            )
        if self.limit - (now - self.began) < 0.05:
            return Action("wait", "复核局部绕障结果", wait=0.05)
        stamp = f.stamp if f.stamp is not None else now
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return Action("wait", "等待新的绕行画面")
        self.last_stamp = stamp
        if not self.key:
            self.last_time = now
            return self._trim() if self.prefer else self._approach()

        if self.drive:
            self.used = max(0.0, self.drive[DRIVE_KEYS.index(self.key)] - self.issued)
            self.offset = _side_seconds(self.drive) - self.origin
        else:
            # 离线读数缺少实际按键记录时，只估算已下发的那一段。
            dt = min(self.duration - self.used, 0.82, max(0.0, now - self.last_time))
            self.used += dt
            self.offset += (
                dt
                * (int("d" in self.key) - int("a" in self.key))
                * (0.707107 if len(self.key) > 1 else 1)
            )
        self.last_time = now
        moved = self.anchor.travelled(self.here, f, self.key)
        done = (
            self.used >= self.duration - 0.046 or now - self.since > self.duration + 1.8
        )
        if self.phase == "通过入口":
            self.hidden = self.hidden + 1 if not t else 0
            advancing = self.last_move.travelled(self.here, f, self.key)
            if advancing and self.used > self.forward_at:
                self.forward += 1
                self.forward_at = self.used
                self.last_move = self.here
            still = self.used - self.forward_at
            if still >= 0.48:
                if self.side_blocked and not self.forward:
                    return self._switch(f, t)
                if (self.forward or self.side_moved) and not self.trimmed:
                    return self._trim()
                return self._switch(f, t) if self.attempts >= 2 else self._approach()
            a = self.anchor.target
            # 只比较沿 W 前进时的读数。侧移后距目标可能比撞墙时更远。
            gain = (
                a.metres - t.metres
                if a and t and a.metres is not None and t.metres is not None
                else None
            )
            if gain is not None and gain >= 0.38:
                self.progress += 1
            elif gain is not None:
                self.progress = 0
            if (
                self.forward >= 2
                and self.used >= 0.42
                and (self.progress >= 2 or self.hidden >= 2)
            ):
                return None
            # 镜头俯仰可能让高处标记落在普通路标区。当持续前进但离目标更远时，
            # 先穿过通道再跟标。没有位移的帧不能单凭距离读数触发延长。
            if (
                self.forward >= 2
                and self.used >= 0.42
                and self.used - self.forward_at < 0.42
                and gain is not None
                and gain < 0.28
            ):
                if self.used >= 2.35:
                    return None
                self.duration = max(self.duration, min(2.40, self.used + 0.60))
                return self._run()
            if not done:
                return self._run()
            if self.hidden >= 2 and self.forward:
                return None
            if gain is not None and gain >= 1.1 and self.used >= 0.54 and moved:
                # 慢帧下整段直行可能只采到一张图。再取一帧确认其仍在靠近。
                if self.progress >= 2:
                    self.forward = max(2, self.forward)
                    return None
            if (
                self.duration < 1.22
                and moved
                and (gain is None or gain >= 0.28 or self.forward >= 2)
            ):
                self.duration = 1.22
                return self._run()
            if self.forward >= 2 and moved and (gain is None or gain >= 0.38):
                return None
            if self.attempts >= 2:
                return self._switch(f, t)
            # 运动后再用新网格复核。当前侧已封死且另一侧出现显著缺口时直接换边。
            p = self.passage
            if p and t and choose_side(p, t, f.road) != self.side:
                here, other = (
                    (p.left_risk, p.right_risk)
                    if self.side == "a"
                    else (p.right_risk, p.left_risk)
                )
                if here >= 70 and other <= 30:
                    return self._switch(f, t)
            return self._approach()

        if self.phase in ("侧移", "斜行", "微调", "跨过原点"):
            if moved:
                self.side_moved = True
            if (
                self.key in ("a", "d")
                and not moved
                and self.used >= min(0.46, max(0.31, self.duration - 0.046))
            ):
                self.side_blocked = True
                return self._forward()
        if not done:
            # 横移时若已靠近目标并且中央道路打开，提前转入直行验证。
            if (
                self.phase == "侧移"
                and self.used >= 0.31
                and f.road
                and f.road[1] >= 60
                and t
                and t.metres is not None
                and self.anchor.target
                and self.anchor.target.metres is not None
                and t.metres < self.anchor.target.metres - 0.55
            ):
                return self._forward()
            return self._run()
        if self.phase == "换侧":
            return self._cross_origin()
        if self.phase == "跨过原点":
            return self._after_crossing()
        if self.phase == "退角":
            return self._start("斜行", "w" + self.side, 0.70, "从外侧斜向前绕过墙角")
        # 向侧面只走了一步时，慢帧和同色地面都可能掩盖位移。至少尝试一次向前通过。
        if (
            self.phase == "侧移"
            and self.attempts > 1
            and not moved
            and self.used >= 0.3
        ):
            return self._switch(f, t)
        return self._forward()
