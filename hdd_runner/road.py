"""到达距离路标后，在原有的搜索时间内找岔路，边走边重新读画面。"""

from __future__ import annotations

from .schema import Action, Frame


class RoadScout:
    """角度以路标消失时的视角为零，左负右正。转完后必须用新图确认。"""

    def __init__(self):
        self.phase = ""
        self.stamp = -1.0
        self.yaw = 0.0
        self.choices: dict[float, int] = {}
        self.target = 0.0
        self.attempts = self.turns = self.good = 0
        self.weak = 0
        self.resume_phase = ""
        self.resume_by = -1.0
        self.walking: float | None = None
        self.still: float | None = None
        self.moved = False
        self.long_view = False
        self.tried: list[float] = []
        self.looks = self.pending = 0
        self.scan_sign = -1
        self.held = 0.0
        self.check_enemy = False
        self.blocks = 0
        self.block_stamp = None
        self.turn_side = 0
        self.exit_check = 0

    def arm(self, stamp: float):
        if not self.phase:
            self.phase = "入口"
            self.stamp = stamp

    def stop(self):
        self.turn_side = 0
        self.exit_check = 0
        self.block_stamp = None
        self.resume_phase = ""
        self.check_enemy = False
        if self.phase:
            self.phase = "结束"

    def pause(self, now: float):
        """短时中断立即松键。仅保留原方向，恢复前重新检查路面。"""
        if self.phase in ("", "结束"):
            return
        self.turn_side = 0
        self.exit_check = 0
        self.block_stamp = None
        self.resume_phase = self.phase
        self.resume_by = now + 3.0
        self.phase = "结束"
        self.good = self.weak = 0

    @staticmethod
    def _side_exit(f: Frame):
        """近处能站、前方不通时，只在近路、远路和绕障代价指向同侧时优先看岔路。"""
        p = f.passage
        if (
            not p
            or p.closed
            or p.box
            or f.stairs is not None
            or not f.road
            or len(f.lanes) != 5
            or f.lanes[2] >= 40
        ):
            return 0
        left, _, right = f.road
        far_l, far_r = max(f.lanes[:2]), max(f.lanes[3:])
        for sign, near, other, far, opposite, gain in (
            (-1, left, right, far_l, far_r, p.right - p.left),
            (1, right, left, far_r, far_l, p.left - p.right),
        ):
            if (
                near >= 55
                and near - other >= 10
                and far >= max(32, f.lanes[2] + 8, opposite + 14)
                and gain > 20
            ):
                return sign
        return 0

    def consider(self, f: Frame, elapsed: float, turns: int):
        # 接管副本、战斗后、短暂漏检等情况下没有跟标记录，也允许从新视角发现路。
        if (
            self.phase not in ("", "结束")
            or self.resume_phase
            or not f.lanes
            or not f.road
        ):
            return
        sealed = f.passage and f.passage.closed and f.stairs is None
        if self.attempts >= 4 or self.turns >= 22:
            return
        if (
            not sealed
            and not self._side_exit(f)
            and (
                max(f.road) < 43
                or (
                    max(f.lanes) < 62
                    and (not turns or elapsed < 3 or max(f.lanes) < 32)
                )
            )
        ):
            return
        self.choices.clear()
        self.walking = None
        self.looks = self.good = self.weak = 0
        self.phase = "入口"
        self.long_view = True

    def _turn(self, goal: float, note: str) -> Action:
        # 不一次甩过整个视野，中途仍检查交互、路标与敌情。
        angle = max(-84, min(84, goal - self.yaw))
        self.yaw += angle
        self.turns += 1
        self.good = self.weak = 0
        return Action("turn", note, value=angle, wait=0.32)

    def _record(self, scores):
        for delta, score in zip((-24, 0, 24), scores):
            direction = self.yaw + delta
            if score >= 60 and abs(direction) <= 95:
                # 侧方只看到一部分，可信度相近时先核实左路。
                self.choices[direction] = (
                    score - (10 if delta else 0) + (9 if direction < 0 else 0)
                )

    def _choose(self, current=False) -> Action | None:
        if not self.choices or self.attempts >= 2:
            self.stop()
            return None
        self.target = self.yaw if current else max(self.choices, key=self.choices.get)
        self.choices = {
            a: s for a, s in self.choices.items() if abs(a - self.target) > 30
        }
        self.phase = "复核"
        self.attempts += 1
        self.good = self.weak = 0
        self.walking = self.still = None
        self.moved = False
        if abs(self.target - self.yaw) > 1:
            return self._turn(self.target, "转向候选路面")
        return Action("wait", "停镜确认前方路面", wait=0.12)

    @staticmethod
    def _angle(x):
        return (x + 180) % 360 - 180

    def _new_heading(self, angle):
        return all(abs(self._angle(angle - tried)) >= 48 for tried in self.tried)

    def _best_lane(self, f):
        """把五条远端走廊与三条近处可达带配对，不能拿右侧空地给左侧通道加分。"""
        left, center, right = f.road
        access = (left, max(left, center), center, max(right, center), right)
        candidates = []
        for angle, far, near in zip((-22, -11, 0, 11, 22), f.lanes, access):
            if near < 43 or far < 26:
                continue
            if self.phase != "试走" and not self._new_heading(self.yaw + angle):
                continue
            score = far + 0.08 * near - 0.14 * abs(angle)
            # 同等延伸长度时，优先考虑能从脚下通过的近端开口。不能单靠远处的空地选路。
            if f.passage and not f.passage.box and angle:
                gap = max(-9.0, min(9.0, f.passage.opening * 0.24))
                score += gap if angle > 0 else -gap
            candidates.append((score, far, angle))
        return max(candidates, default=(0, 0, 0))

    def _scan(self, note):
        self.phase = "看路"
        # 旋转一圈过程中逐帧看路，不跨过已经试过的方向后又折回原处。
        return self._turn(self.yaw + self.scan_sign * 60, note)

    def _next_lane(self, reason):
        self.tried.append(self.start_yaw)
        self.choices.clear()
        self.looks = self.good = self.weak = 0
        self.walking = None
        if self.attempts >= 4:
            self.stop()
            return Action("wait", "已试过四条路线，恢复寻敌", wait=0.14)
        self.phase = "换向"
        return Action("wait", reason, wait=0.12)

    def _look(self, score: float, far: int, angle: int) -> Action | None:
        if (
            self.phase == "复核"
            and self.good
            and far
            and abs(angle - self.pending) <= 12
        ):
            return None  # 两帧新画面支持同一方向，可以起跑
        self.looks += 1
        if far:
            self.choices[self.yaw] = score
        # 清晰的长路就地复核，短路在四个视角里择优。回看途中仍可发现更好的路。
        if far < 62 and not (far and self.phase == "续行"):
            if self.phase == "回看" and abs(self.target - self.yaw) > 1:
                return self._turn(self.target, "转向较开阔的路面")
            if self.looks >= 4 and self.choices:
                best = max(self.choices, key=self.choices.get)
                delta = self._angle(best - self.yaw)
                if abs(delta) > 1:
                    self.phase = "回看"
                    self.target = self.yaw + delta
                    self.choices.clear()
                    return self._turn(self.target, "转向较开阔的路面")
            elif self.looks >= 7:
                self.stop()
                return None
            else:
                return self._scan("问题 A · 比较不同方向的路面")
        if not far:
            return self._scan("重新寻找可达的路面")
        self.phase = "复核"
        self.pending = angle
        self.good = 1
        return Action("wait", "复核道路延伸方向", wait=0.10)

    def _motion(self, f: Frame):
        # 从纠偏后的第一帧重新取样，避免把转镜造成的背景变化记为前进。
        if not self.reference:
            self.reference = f.view
            self.anchor = self.held
        if self.held - self.last_adjust < 0.55:
            return
        if f.view and len(self.reference) == len(f.view):
            if self.held - self.anchor < 0.45:
                return
            moved = sum(abs(a - b) for a, b in zip(self.reference, f.view)) >= 4 * len(
                f.view
            )
            if moved:
                self.reference = f.view
                self.anchor = self.held
        else:
            moved = f.changed
        if moved:
            self.last_motion = self.held
            self.moved = True

    def _corridor(self, f: Frame, now: float, remaining: float) -> Action | None:
        side = self._side_exit(f)
        if self.phase == "试走" and side:
            # 一帧先松开冲刺，下一帧仍一致才放弃原方向。新视角继续沿用原探索预算。
            if side != self.exit_check:
                self.exit_check = side
                return Action("wait", "前方通路中断，复核侧方出口", wait=0.10)
            self.exit_check = 0
            self.scan_sign = side
            return self._next_lane("两帧确认侧方通路，停止直行")
        self.exit_check = 0
        score, far, angle = self._best_lane(f)
        if self.phase == "换向":
            return self._scan("问题 A · 换个方向寻找通路")
        if self.phase != "试走":
            if self.phase == "入口" and side:
                self.scan_sign = side
                return self._scan("正前方不通，转向侧方连通路面")
            if self.phase == "入口":
                # 优先往明显开阔的一侧扫，左右相近时先看左侧。
                self.scan_sign = 1 if max(f.lanes[3:]) > max(f.lanes[:2]) + 5 else -1
            action = self._look(score, far, angle)
            if action is not None or self.phase == "结束":
                return action
            if self.walking is None:
                self.attempts += 1
                self.start_yaw = self.yaw + angle
                self.walking = now
                self.baseline = f.drive[0] if f.drive else None
                self.held = self.last_motion = 0.0
            self.phase = "试走"
            self.reference = ()
            self.last_adjust = self.held
            self.weak = 0
            self.fast = far >= 46
            self.choices.clear()
            steer = angle
        else:
            # drive 是截图时 W 的累计实按秒数。停镜、OCR 超时和失焦不算跑路。
            self.held = (
                max(0.0, f.drive[0] - self.baseline)
                if (self.baseline is not None and f.drive)
                else now - self.walking
            )
            self._motion(f)
            # 留出最后一帧的松键误差，避免差数毫秒而一直续发无效指令。
            if self.held >= 1.2 and self.moved:
                self.blocks = 0
            if self.held >= 6.45:
                self.check_enemy = True
                return self._next_lane("已沿路前进，检查附近敌情")
            if self.held >= 2.8 and self.held - self.last_motion >= 1.65:
                return self._next_lane("前进受阻，排除刚走过的方向")
            if far or f.road[1] >= 48:
                self.weak = 0
            else:
                self.weak += 1
                if self.weak >= 3:
                    return self._next_lane("路面连续中断，改走其他方向")
                if max(f.road) < 28:
                    return Action("wait", "暂时看不到落脚点，复核路面", wait=0.10)
            steer = 0
            # 起跑后给视角时间稳定。连续同向的微调限幅，避免一直画圈。
            if (
                far >= 44
                and angle
                and self.last_motion > self.last_adjust
                and self.held - self.last_adjust >= 1.1
                and (far >= f.lanes[2] + 9 or f.road[1] < 42)
            ):
                steer = max(-7, min(7, angle))
                self.last_adjust = self.held
                self.reference = ()
            if far >= 55:
                self.fast = True

        self.yaw += steer
        return Action(
            "move",
            f"问题 A · 沿路{'冲刺' if self.fast else '前进'}（第 {self.attempts} 个方向）",
            key="w",
            continuous=True,
            sprint=self.fast,
            steer=steer,
            value=min(1.4, remaining, 6.5 - self.held),
            wait=0.06,
        )

    def _blocked(self, p, stamp, remaining):
        # 第一张即中断冲刺，第二张独立画面才横移。旧方向的路口评分一并作废。
        if self.block_stamp is None or stamp - self.block_stamp > 1.6:
            self.block_stamp = stamp
            self.phase = "复核横挡"
            self.good = self.weak = self.looks = 0
            self.fast = self.check_enemy = False
            self.walking = None
            self.choices.clear()
            return Action("wait", "前方疑似封闭，停步复核横挡", wait=0.10)
        self.block_stamp = None
        self.tried.append(self.yaw)
        self.blocks += 1
        if self.blocks >= 4 or remaining < 0.55:
            return self._scan("前方连续封闭，转镜寻找新出口")
        # 两侧都挤，或已从另一视角确认再次碰壁，就先退开再看侧路。
        back = not p.escape or self.blocks == 2
        direction = p.escape or self.scan_sign
        if self.blocks == 3:
            direction = -self.scan_sign
        self.turn_side = self.scan_sign = direction
        self.phase = "退开" if back else "横移"
        key = "s" if back else ("d" if direction > 0 else "a")
        label = (
            "后退让开墙角" if back else ("向右探路" if direction > 0 else "向左探路")
        )
        return Action(
            "move",
            "前方封闭，" + label,
            key=key,
            value=0.44 if back else 0.55,
            wait=0.07,
        )

    def tick(self, f: Frame, now: float, elapsed: float, limit: int) -> Action | None:
        if self.resume_phase:
            if now <= self.resume_by:
                self.phase = self.resume_phase
                if self.phase == "试走":
                    self.phase = "续行" if self.long_view else "复核"
                    self.target = self.yaw
                    self.still = None
            self.resume_phase = ""
        if self.phase in ("", "结束"):
            return None
        scores = f.road
        if f.lanes:
            self.long_view = True
        budget = min(34.0, limit - 3.0) if self.long_view else min(20.0, limit * 0.65)
        remaining = budget - elapsed
        if (
            not f.hud
            or f.targets
            or f.interact
            or f.activate
            or f.boss
            or f.contact
            or f.alarm
            or f.notice
            or f.approach
            or remaining <= 0
            or (self.turns >= (22 if self.long_view else 8) and self.phase != "试走")
        ):
            self.stop()
            return None
        if f.bars or f.short_bars or f.indicators:
            self.pause(now)
            return None
        stamp = f.stamp if f.stamp is not None else now
        if stamp <= self.stamp:
            return Action("wait", "等待新路面画面", wait=0.12)
        if self.stamp >= 0 and stamp - self.stamp > 2.5:
            self.good = 0
        self.stamp = stamp
        if self.turn_side:
            side = self.turn_side
            self.turn_side = 0
            self.phase = "看路" if self.long_view else "入口"
            return self._turn(self.yaw + side * 74, "换向复核侧方通路")
        if f.passage and f.passage.closed and f.stairs is None:
            return self._blocked(f.passage, stamp, remaining)
        if self.phase == "复核横挡":
            self.phase = "看路" if self.long_view else "入口"
        self.block_stamp = None
        if scores is None or (self.long_view and not f.lanes):
            # 按钮特效等可能暂时让本帧没有路面读数。原地复核，不能盲走。
            self.weak += 1
            if self.weak > 1:
                self.good = 0
            if self.weak <= 2:
                return Action("wait", "等待路面读数恢复", wait=0.16)
            self.stop()
            return None
        if self.long_view:
            return self._corridor(f, now, remaining)
        # 兼容只记录三段近处路面、没有五向远端信息的旧版日志。
        left, center, right = scores
        threshold = 43 if self.phase == "试走" else 55
        if center < threshold and self.phase in ("复核", "试走", "左侧", "右侧"):
            self.weak += 1
            if self.weak == 1 and (self.phase != "右侧" or self.yaw >= 63):
                return Action("wait", "路面暂不清晰，停步复核", wait=0.13)
        else:
            self.weak = 0
        if self.phase == "入口":
            self._record(scores)
            self.phase = "左侧"
            return self._turn(-82 if left >= 65 else -70, "路标消失，向左查看岔路")
        if self.phase == "左侧":
            self._record(scores)
            # 转镜前正前方的高分可能只是路口空地。先复核当前朝向可见的
            # 左路，连续两张新图确认后才走。失败仍可回选其他候选方向。
            if center >= 55 and (left < center + 18 or self.yaw <= -80):
                self.choices[self.yaw] = center + 9
                return self._choose(current=True)
            # 直角弯可能仍在可视范围之外，先面向正左再判断。
            if self.yaw > -80:
                return self._turn(-90, "查看左侧转角")
            if not self.choices or max(self.choices, key=self.choices.get) > 0:
                self.phase = "右侧"
                return self._turn(64, "复查右侧路面")
            return self._choose()
        if self.phase == "右侧":
            if self.yaw < 63:
                return self._turn(64, "复查右侧路面")
            self._record(scores)
            return self._choose()
        if self.phase == "复核":
            if abs(self.target - self.yaw) > 1:
                return self._turn(self.target, "转向候选路面")
            if center < 55:
                return self._choose()
            self.good += 1
            if self.good < 2:
                return Action("wait", "复核前方可通行区域", wait=0.14)
            self.phase = "试走"
            # 开始走之前的画面差异可能来自转镜，不能当作已经前进。
            if self.walking is None:
                self.walking = now
            self.still = now
        elif f.changed:
            self.moved = True
            self.still = None
        elif self.still is None:
            self.still = now

        walk_limit = 8.0 if self.moved else 4.0
        if now - self.walking >= walk_limit:
            self.stop()
            return Action("wait", "沿路试走结束，停镜寻敌", wait=0.18)
        blocked = self.still is not None and now - self.still >= 1.35
        if blocked or center < 43:
            # 走动后旧视角的岔路不再可靠，仅在原地受阻时复查备选方向。
            if not self.moved:
                return self._choose()
            self.stop()
            return Action("wait", "前方路面中断或移动受阻，停止试走", wait=0.16)
        steer = 0.0
        if max(left, right) > center + 12 and abs(left - right) > 16:
            steer = max(-6.5, min(6.5, (right - left) * 0.10))
        self.yaw += steer
        return Action(
            "move",
            "沿可通行路面连续试走",
            key="w",
            continuous=True,
            value=min(1.25, remaining, walk_limit - (now - self.walking)),
            steer=round(steer, 2),
            wait=0.08,
        )
