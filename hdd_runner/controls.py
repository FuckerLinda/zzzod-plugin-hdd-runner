"""执行器独占输入。战斗脚本运行期间禁止转动、移动和点击。"""

from __future__ import annotations

import threading
import time

from .schema import Action, DRIVE_KEYS


class Controls:
    def __init__(self, ctx):
        self.ctx = ctx
        self.running = False
        self.held = None
        self.lock = threading.RLock()
        self.epoch = 0
        self.forward: threading.Event | None = None
        self.sprinting = False
        self.deadline = 0.0
        self.forward_end = 0.0
        self.keys = self.last_keys = ""
        self.held_since = 0.0
        self.totals = dict.fromkeys(DRIVE_KEYS, 0.0)

    def ready(self):
        return (
            self.ctx.run_context.is_context_running
            and self.ctx.controller.game_win.is_win_active
            and not self.ctx.controller.background_mode
        )

    def release(self):
        with self.lock:
            self.epoch += 1
            try:
                self.stop_forward()
                if self.running:
                    try:
                        self.ctx.auto_battle_context.stop_auto_battle()
                    except Exception:
                        # 即使上游脚本停止出错，也要尽力释放宿主记录的按键。
                        self.ctx.controller.btn_controller.reset()
                        raise
            finally:
                self.running = False
                if self.held:
                    self.held(release=True)
                    self.held = None

    def _direction(self, key):
        c = self.ctx.controller
        return {"w": c.move_w, "s": c.move_s, "a": c.move_a, "d": c.move_d}[key]

    def travel(self):
        """记录截图时各次按键实际覆盖的时间，排除 OCR 超时后的空等。"""
        with self.lock:
            totals = self.totals.copy()
            if self.keys:
                totals[self.keys] += time.monotonic() - self.held_since
            return tuple(round(v, 4) for v in totals.values())

    def _change(self, keys):
        now = time.monotonic()
        if self.keys:
            self.forward_end = now
            self.last_keys = self.keys
            self.totals[self.keys] += now - self.held_since
        old, self.keys = self.keys, keys
        self.held_since = now
        try:
            for key in old:
                if key not in keys:
                    self._direction(key)(release=True)
            for key in keys:
                if key not in old:
                    self._direction(key)(press=True)
        except Exception:
            self.keys = ""
            self.ctx.controller.btn_controller.reset()
            raise

    def _sprint(self, enabled: bool):
        # 一条龙的闪避键默认 Shift。只在长跑开始时按一次，续按 W 不连发闪避。
        if self.sprinting == enabled:
            return
        try:
            if enabled:
                self.ctx.controller.dodge(press=True)
            else:
                self.ctx.controller.dodge(release=True)
            self.sprinting = enabled
        except Exception:
            self.sprinting = False
            self.ctx.controller.btn_controller.reset()
            raise

    def stop_forward(self):
        with self.lock:
            if self.forward is not None:
                self.forward.set()
                self.forward = None
                try:
                    self._sprint(False)
                finally:
                    self._change("")

    def _watch_forward(self, token):
        # 推理超时、窗口失焦也要松开方向键。旧线程不得影响下一次按键或战斗脚本。
        while not token.wait(min(0.025, max(0, self.deadline - time.monotonic()))):
            with self.lock:
                if self.forward is not token:
                    return
                try:
                    active = self.ready()
                except Exception:
                    active = False
                if not active:
                    self.epoch += 1
                if not active or time.monotonic() >= self.deadline:
                    self.stop_forward()
                    return

    def _forward(self, seconds, keys):
        self.deadline = time.monotonic() + min(1.4, seconds)
        if self.forward is None:
            self.forward = threading.Event()
            try:
                self._change(keys)
                threading.Thread(
                    target=self._watch_forward,
                    args=(self.forward,),
                    name="HDD-Forward",
                    daemon=True,
                ).start()
            except Exception:
                self.stop_forward()
                raise

        elif self.keys != keys:
            # D → WD → W 等转弯保留共用的键，避免原地刹车。
            self._change(keys)

    def _hold(self, fn, seconds, epoch):
        try:
            with self.lock:
                if not self.ready() or epoch != self.epoch:
                    return
                self.held = fn
                fn(press=True)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and self.epoch == epoch:
                if not self.ready():
                    raise RuntimeError("输入中断，已释放按键")
                time.sleep(0.025)
        finally:
            with self.lock:
                if self.held is not None:
                    self.held(release=True)
                    self.held = None

    def apply(self, a: Action, img, stamp, epoch, sampled=None):
        c = self.ctx.controller
        if a.kind in ("click", "drag"):
            from one_dragon.base.geometry.point import Point
        with self.lock:
            if epoch != self.epoch or not self.ready():
                self.release()
                raise RuntimeError("运行已暂停或游戏不在前台")
            if a.kind != "fight" and self.running:
                self.release()
                if a.kind not in ("stop", "wait", "done", "fail"):
                    raise RuntimeError("战斗输入刚停止，已取消重叠指令")
            going = a.kind == "move" and a.key in DRIVE_KEYS
            previous = self.keys or self.last_keys
            if going and (
                a.continuous
                or (
                    a.key == "w"
                    and "w" in previous
                    and (
                        self.forward is not None
                        or (sampled is not None and self.forward_end >= sampled)
                    )
                )
            ):
                # 只抵扣截图以后同向移动的时间。不能用上一段的横移抵扣下一段直行。
                end = time.monotonic() if self.forward is not None else self.forward_end
                elapsed = 0.0
                if sampled is not None and (
                    previous == a.key or (a.key == "w" and "w" in previous)
                ):
                    elapsed = max(0.0, end - sampled)
                remain = a.value - elapsed
                if remain <= 0.035:
                    self.stop_forward()
                    return
                try:
                    run = a.sprint and a.key == "w" and a.continuous
                    if not run:
                        self._sprint(False)
                    self._forward(remain, a.key)
                    if run:
                        self._sprint(True)
                    if a.steer:
                        c.turn_by_angle_diff(-a.steer)
                except Exception:
                    self.stop_forward()
                    raise
                return
            self.stop_forward()
            if a.kind == "fight":
                b = self.ctx.auto_battle_context
                if not self.running:
                    self.running = True
                    b.start_auto_battle()
                b.check_battle_state(img, stamp)
            elif a.kind == "click":
                pos = Point(*a.point)
                # 说明框和结算按钮先悬停，给游戏一帧处理焦点，再按下。
                if a.value:
                    c.mouse_move(pos)
                    if not self.ready() or self.epoch != epoch:
                        raise RuntimeError("已取消失焦或过期的点击")
                    clicked = c.click(pos, press_time=a.value, pc_alt=a.key == "alt")
                else:
                    clicked = c.click(pos)
                if not clicked:
                    raise RuntimeError("点击位置超出游戏窗口")
            elif a.kind == "escape":
                c.btn_press("esc", press_time=0.10)
            elif a.kind == "space":
                c.btn_press("space", press_time=0.10)
            elif a.kind == "drag":
                c.drag_to(start=Point(*a.point), end=Point(*a.end), duration=0.4)
            elif a.kind == "turn":
                # 宿主正角为逆时针。决策层正值为向右。
                c.turn_by_angle_diff(-a.value)
            elif a.kind == "attack":
                c.normal_attack()
            elif a.kind == "special":
                c.special_attack()
            elif a.kind == "ultimate":
                c.ultimate()
            elif a.kind in ("wait", "done", "fail", "stop"):
                return
            elif a.kind not in ("move", "use"):
                raise ValueError("未知指令")
        if a.kind == "move":
            fn = {"w": c.move_w, "a": c.move_a, "d": c.move_d, "s": c.move_s}[a.key]
            self._hold(fn, min(1.25, max(0.05, a.value)), epoch)
        elif a.kind == "use":
            self._hold(c.interact, 0.18, epoch)
