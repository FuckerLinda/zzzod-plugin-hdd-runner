"""执行器独占输入。战斗脚本运行期间禁止转动、移动和点击。"""

from __future__ import annotations

import threading
import time

from .schema import Action


class Controls:
    def __init__(self, ctx):
        self.ctx = ctx
        self.running = False
        self.held = None
        self.lock = threading.RLock()
        self.epoch = 0
        self.forward: threading.Event | None = None
        self.deadline = 0.0
        self.forward_end = 0.0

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

    def stop_forward(self):
        with self.lock:
            if self.forward is not None:
                self.forward.set()
                self.forward = None
                self.forward_end = time.monotonic()
                self.ctx.controller.move_w(release=True)

    def _watch_forward(self, token):
        # 推理超时、窗口失焦也要松开 W。旧线程不得影响下一次按键或战斗脚本。
        while not token.wait(0.025):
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

    def _forward(self, seconds):
        self.deadline = time.monotonic() + min(1.4, seconds)
        if self.forward is None:
            self.forward = threading.Event()
            try:
                self.ctx.controller.move_w(press=True)
                threading.Thread(
                    target=self._watch_forward,
                    args=(self.forward,),
                    name="HDD-Forward",
                    daemon=True,
                ).start()
            except Exception:
                self.stop_forward()
                raise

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
            forward = a.kind == "move" and a.key == "w"
            if forward and (
                a.continuous
                or self.forward is not None
                or (sampled is not None and self.forward_end >= sampled)
            ):
                # 计算读图期间已走的时间。接近终点时不能再照旧截图多走一步。
                end = time.monotonic() if self.forward is not None else self.forward_end
                elapsed = 0.0 if sampled is None else max(0.0, end - sampled)
                remain = a.value - elapsed
                if remain <= 0.035:
                    self.stop_forward()
                    return
                self._forward(remain)
                if a.steer:
                    try:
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
            elif a.kind == "drag":
                c.drag_to(start=Point(*a.point), end=Point(*a.end), duration=0.4)
            elif a.kind == "turn":
                # 宿主正角为逆时针。决策层正值为向右。
                c.turn_by_angle_diff(-a.value)
            elif a.kind == "attack":
                c.normal_attack()
            elif a.kind in ("wait", "done", "fail", "stop"):
                return
            elif a.kind not in ("move", "use"):
                raise ValueError("未知指令")
        if a.kind == "move":
            fn = {"w": c.move_w, "a": c.move_a, "d": c.move_d, "s": c.move_s}[a.key]
            self._hold(fn, min(1.25, max(0.05, a.value)), epoch)
        elif a.kind == "use":
            self._hold(c.interact, 0.18, epoch)
