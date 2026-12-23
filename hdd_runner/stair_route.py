"""高处路标受阻时，固定镜头沿墙找入口。米数上升、标记出画都允许继续移动。"""

from __future__ import annotations

from .local_route import _side_seconds, choose_side
from .schema import DRIVE_KEYS, Action, Frame, Target
from .wall import INVERSE, KEY_DIR, Place


def high_obstacle(f: Frame, t: Target, *, cleared: bool = False) -> bool:
    """只在已确认受阻时调用。路标的屏幕高度是线索，不能据此推算真实楼层。"""
    p = f.passage
    if not p or not f.road or t.kind != "距离":
        return False
    if f.stairs is not None or p.closed:
        return True
    high = t.y < 225 or (t.y < 308 and (t.metres is None or t.metres <= 16))
    near_wall = (
        t.metres is not None
        and t.metres <= 10
        and not p.rail
        and min(p.left_risk, p.right_risk) >= 75
        and f.road[1] < 45
    )
    blocked = f.road[1] < 45 or min(p.left_risk, p.right_risk) >= 65
    return (cleared or not p.box) and (near_wall or (high and blocked))


class StairRoute:
    """局部网格只决定先查哪一侧。用实际横移、入口位置和前进反馈控制后续按键。"""

    def __init__(self, hit: Place, f: Frame, began: float, limit: float, avoid: str):
        self.hit, self.began, self.limit = hit, began, limit
        self.side = (
            INVERSE[avoid] if avoid else choose_side(f.passage, hit.target, f.road)
        )
        self.phase = self.key = self.prefer = ""
        self.switches = self.forward = self.probes = 0
        self.offset = self.used = self.last_move = 0.0
        self.last_time = self.last_stamp = None
        self.last_drive = f.drive
        self.reference = hit
        self.dead_end = self.backed = False
        self.jammed = set()
        self.retreats = 0
        self.trimmed = self.side_blocked = False
        self.stairs = None
        self.last_stair = None
        self.stair_free = 0.0
        self.ignore_stairs = 0.0
        self.lease = 0.0
        self.distance = hit.target.metres
        self.pending_hint = None

    def check_hint(self, hint: str, stamp: float) -> bool:
        """路标移到边缘时，单帧感叹号或方向提示只停步一次，不清除绕行进度。"""
        pending = self.pending_hint
        if not hint:
            self.pending_hint = None
            return False
        if pending and pending[0] == hint:
            return stamp <= pending[1]
        self.pending_hint = hint, stamp
        return True

    def status(self, now):
        return dict(
            wall=self.phase,
            side=self.side,
            key=self.key,
            switches=self.switches,
            hit=self.hit.target.metres,
            distance=self.distance,
            stairs=self.stairs,
            elapsed=round(now - self.began, 2),
            limit=self.limit,
            used=round(self.used, 2),
            lateral=round(self.offset, 2),
            still=round(self.used - self.last_move, 2),
            probes=self.probes,
            retreats=self.retreats,
            forward=self.forward,
        )

    def _observe(self, f, now):
        # 一次按键会跨多帧续期。只累计截图时已执行的部分，不把 OCR/暂停算成路程。
        dt = extra = 0.0
        if self.key:
            if f.drive and self.last_drive:
                slot = DRIVE_KEYS.index(self.key)
                dt = max(0.0, f.drive[slot] - self.last_drive[slot])
                # 截图后、换键前仍在执行上一个动作。这段横移也要在换侧时补回来。
                if self.key == "w":
                    extra = _side_seconds(f.drive) - _side_seconds(self.last_drive)
                    self.offset += extra
            else:
                dt = max(0.0, min(self.lease, now - self.last_time))
        self.last_time, self.last_drive = now, f.drive
        self.used += dt
        if not dt:
            return
        moved = self.reference.travelled(self.here, f, self.key)
        if self.key == "w" and abs(extra) > 0.065:
            # 切换到 W 的首帧里混有侧移。不能用它证明前方畅通。
            self.reference = self.here
            return
        if moved:
            self.jammed.clear()
            self.last_move = self.used
            self.reference = self.here
            if self.key == "w":
                self.forward += 1
        if self.key != "w":
            # 用实按时长估计回程。已知长时间贴墙原地跑的部分不计位移。
            if moved or self.used - self.last_move < 0.42:
                sign = 1 if "d" in self.key else -1
                self.offset += dt * sign * (0.707 if len(self.key) > 1 else 1.0)
            self.ignore_stairs = max(0.0, self.ignore_stairs - dt)

    def _hold(self, key, phase, note, lease=0.82):
        if key != self.key:
            self.key = key
            self.used = self.last_move = 0.0
            self.reference = self.here
            self.forward = 0
            self.stair_free = 0.0
            if key == "w":
                self.probes += 1
        self.phase = phase
        self.lease = min(self.remaining, max(0.06, lease))
        return Action(
            "move",
            note,
            key=key,
            continuous=True,
            value=round(self.lease, 3),
            wait=0.045,
        )

    def _slide(self):
        self.trimmed = False
        return self._hold(
            self.side, "沿墙", f"高处路标受阻，沿墙向{KEY_DIR[self.side]}找入口"
        )

    def _switch(self):
        self.side = INVERSE[self.side]
        self.switches += 1
        self.dead_end = self.backed = False
        self.last_stair = None
        self.ignore_stairs = 0.55
        return self._slide()

    def _straight(self, stairs):
        if stairs:
            return self._hold("w", "登阶", "已对齐楼梯，保持朝向上楼")
        if self.forward >= 2 and self.key == "w":
            return self._hold("w", "通过入口", "前方可通行，继续直走越过墙沿")
        return self._hold("w", "试探入口", "保持朝向直走，检查能否进入通道")

    def _advance(self, f, t):
        centered = self.stairs is not None and abs(self.stairs - 960) <= 210
        if centered:
            self.stair_free = self.used
        elif self.stairs is not None and self.phase == "试探入口" and self.forward < 2:
            # 贴墙试走时楼梯才刚进入侧面视野，先走到入口前，再直行。
            if not self.dead_end:
                return self._align(self.stairs)
        still = self.used - self.last_move
        # 踏板暂时被人物遮住也要继续走。必须有真实前进证据，不能仅凭丢标交还跟标。
        if (
            self.forward >= 2
            and self.used >= 1.1
            and self.used - self.stair_free >= 0.48
        ):
            start = self.hit.target
            level = t and t.y >= start.y + 90
            closer = (
                t
                and t.metres is not None
                and start.metres is not None
                and t.metres <= start.metres - 0.8
            )
            open_ahead = f.road and f.road[1] >= 50
            landing = level and (open_ahead or self.phase == "登阶")
            if landing or closer or self.used >= 2.65:
                # 对齐时可能小幅反向修正。回看原目标应依据净横移方向。
                if abs(self.offset) >= 0.35:
                    self.side = "d" if self.offset > 0 else "a"
                self.phase = "通过入口"
                return None
        readable = t is not None and t.metres is not None
        if still < (0.50 if readable else (0.85 if self.forward >= 2 else 0.68)):
            return self._straight(centered or self.phase == "登阶")
        if self.forward and not self.trimmed:
            self.trimmed = True
            self.dead_end = self.side_blocked = False
            return self._hold("w" + self.side, "微调", "沿入口原方向斜向前微调", 0.21)
        if self.side_blocked and not self.forward:
            # 纯横移和直行都未产生位移，这一侧已被实际动作否定。
            self.side_blocked = False
            self.jammed.add(self.side)
            if len(self.jammed) == 2:
                # 两侧和前方都已经撞实。先从墙角退出来，再沿墙寻找入口。
                self.jammed.clear()
                self.retreats += 1
                self.side = INVERSE[self.side]
                self.last_stair = None
                self.ignore_stairs = 0.50
                self.dead_end = False
                self.backed = True
                return self._hold(
                    "s" + self.side, "退角", "两侧均受阻，斜退移出墙角", 0.46
                )
            return self._switch()
        # 这个位置直行失败，不代表更远处也没有入口。走出当前候选再重试。
        self.ignore_stairs = 0.52
        self.last_stair = None
        if self.dead_end:
            if self.backed or self._beyond() >= self._span():
                return self._switch()
            self.backed = True
            return self._hold(
                "s" + self.side, "退角", "横移和直行都受阻，斜退让开墙角", 0.46
            )
        return self._slide()

    def _align(self, x):
        self.last_stair = x
        self.side = "d" if x > 960 else "a"
        return self._hold(
            self.side,
            "对齐楼梯",
            f"向{KEY_DIR[self.side]}对齐楼梯入口",
            min(0.75, max(0.19, (abs(x - 960) - 85) / 940)),
        )

    def _beyond(self):
        return self.offset * (1 if self.side == "d" else -1)

    def _span(self):
        # 首次换边后要先穿过碰撞点，扩大搜索范围，未重置整体计时。
        return min(7.0, 4.2 + 0.8 * self.switches)

    def tick(self, f: Frame, t: Target | None, now: float) -> Action | None:
        self.remaining = self.limit - (now - self.began)
        if (
            t
            and t.metres is not None
            and t.metres <= 1.7
            and not (f.passage and f.passage.closed)
        ):
            return None
        if self.remaining <= 0:
            return (
                Action("fail", f"绕障已满 {self.limit:g} 秒，仍未找到通行入口")
                if t
                else None
            )
        stamp = f.stamp if f.stamp is not None else now
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return Action("wait", "等待新的入口画面")
        self.last_stamp = stamp
        self.here = Place(t, f.view)
        self.distance = t.metres if t else None
        self._observe(f, now)
        self.stairs = f.stairs if self.ignore_stairs <= 0 else None
        if f.passage and f.passage.closed and self.stairs is None:
            # 近处连续横挡优先于远处的同色地面。重新见到开口或台阶才尝试前进。
            self.prefer = ""
            self.last_stair = None
            if self.phase == "退角":
                if self.used < 0.41:
                    return self._hold(
                        self.key, "退角", "前方封闭，斜退脱离墙角", 0.46 - self.used
                    )
                return self._switch()
            if self._beyond() >= self._span():
                return self._switch()
            jammed = self.key in ("a", "d") and self.used - self.last_move >= 0.65
            if jammed or (not self.key and not f.passage.escape):
                self.retreats += 1
                return self._hold(
                    "s" + INVERSE[self.side], "退角", "前方封闭，斜退脱离墙角", 0.46
                )
            return self._hold(
                self.side, "沿墙", f"前方封闭，向{KEY_DIR[self.side]}横移找入口"
            )
        if self.prefer and not self.key and self.stairs is None:
            self.side, self.prefer = self.prefer, ""
            self.trimmed = True
            return self._hold("w" + self.side, "微调", "沿原入口方向斜向前微调", 0.21)
        if self.key == "w":
            return self._advance(f, t)
        if self.phase == "微调":
            if self.used < 0.17:
                return self._hold(
                    self.key, self.phase, "沿入口原方向斜向前微调", 0.21 - self.used
                )
            return self._straight(self.stairs is not None)
        if self.phase == "退角":
            if self.used < 0.41:
                return self._hold(
                    self.key, self.phase, "斜退让开墙角", 0.46 - self.used
                )
            self.dead_end = False
            return self._slide()

        stalled = self.used - self.last_move >= (
            0.50 if t and t.metres is not None else 0.80
        )
        self.side_blocked = stalled and self.last_move == 0.0
        if self.stairs is not None:
            dx = self.stairs - 960
            # 一帧跨过楼梯中心时立即转为直行，避免左右追逐同一排台阶。
            crossed = (
                self.last_stair is not None
                and (self.last_stair - 960) * dx < 0
                and abs(self.last_stair - self.stairs) <= 670
            )
            self.last_stair = self.stairs
            if abs(dx) <= 165 or crossed:
                self.dead_end = False
                return self._straight(True)
            if not stalled and self.used < self._span() + 0.9:
                return self._align(self.stairs)
        if (
            self.key
            and self.last_stair is not None
            and abs(self.last_stair - 960) < 340
        ):
            self.last_stair = None
            self.dead_end = False
            return self._straight(True)
        # 沿墙期间不跟随标记转镜。换边后即使米数变小，也要越过原卡点再探，除非看到了楼梯。
        crossing = self.switches and self._beyond() < 0.65
        opened = f.road and f.road[1] >= 55
        self.dead_end = stalled or self._beyond() >= self._span()
        if self.dead_end or (not crossing and self.used >= (0.44 if opened else 1.10)):
            return self._straight(False)
        return self._slide()
