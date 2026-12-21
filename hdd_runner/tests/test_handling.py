"""模拟控制器与有障碍的平面场地。所有测试均禁止真实按键。"""

import math
import unittest
from unittest.mock import MagicMock, call

from ..controls import Controls
from ..navigation import Mission, Navigator
from ..schema import Action, Frame, Options, Target


class ControlsTests(unittest.TestCase):
    def setUp(self):
        self.ctx = MagicMock()
        self.pad = self.ctx.controller
        self.pad.game_win.is_win_active = True
        self.ctx.run_context.is_context_running = True
        self.pad.background_mode = False
        self.io = Controls(self.ctx)
        self.auto = self.ctx.auto_battle_context

    def act(self, k, **kw):
        self.io.apply(Action(k, "test", **kw), None, 0.0, self.io.epoch)

    def test_pause_rejects_stale_action(self):
        epoch = self.io.epoch
        self.io.release()
        with self.assertRaises(RuntimeError):
            self.io.apply(Action("attack", "test"), None, 0.0, epoch)
        self.pad.normal_attack.assert_not_called()

    def test_losing_focus_releases_key(self):
        def lose(**kwargs):
            self.pad.game_win.is_win_active = False

        self.pad.move_w.side_effect = lose
        with self.assertRaises(RuntimeError):
            self.act("move", key="w", value=0.6)
        self.assertEqual(
            self.pad.move_w.call_args_list, [call(press=True), call(release=True)]
        )
        self.assertIsNone(self.io.held)

    def test_fight_and_nav_exclusive(self):
        self.act("fight")
        self.act("fight")
        self.auto.start_auto_battle.assert_called_once()
        self.assertEqual(self.auto.check_battle_state.call_count, 2)
        with self.assertRaises(RuntimeError):
            self.act("turn", value=21)
        self.pad.turn_by_angle_diff.assert_not_called()
        self.auto.stop_auto_battle.assert_called_once()

    def test_pause_during_battle(self):
        self.act("fight")
        self.io.release()
        self.io.release()
        self.auto.stop_auto_battle.assert_called_once()
        self.assertFalse(self.io.running)

    def test_releasing_when_script_errors(self):
        self.act("fight")
        self.auto.stop_auto_battle.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            self.io.release()
        self.pad.btn_controller.reset.assert_called_once()
        self.assertFalse(self.io.running)

    def test_turn_sign(self):
        self.act("turn", value=-17)
        self.pad.turn_by_angle_diff.assert_called_once_with(17)

    def test_background_disabled(self):
        self.pad.background_mode = True
        with self.assertRaises(RuntimeError):
            self.act("attack")
        self.pad.normal_attack.assert_not_called()


class RouteTests(unittest.TestCase):
    def test_intro_talk_only_after_deployment(self):
        f = Frame(talk=(887, 833))
        self.assertEqual(Mission(Options(mode="run")).tick(f, 1).kind, "click")
        self.assertEqual(Mission(Options(mode="resume")).tick(f, 1).kind, "wait")

    def test_drive_around_wall(self):
        # 无游戏坐标接口。仅将模拟的投影路标交给导航器，再按它返回的动作更新位置。
        nav = Navigator()
        x = z = 0.0
        angle = 0.0
        escaped = False
        for _ in range(80):
            d = math.hypot(x, 13 - z)
            if d <= 1.75:
                break
            err = math.degrees(math.atan2(-x, 13 - z)) - angle
            t = Target(round(960 + 22 * err), 384, "距离", 0.95, round(d, 1))
            a = nav.tick(Frame(hud=True, targets=(t,)))
            self.assertNotEqual(a.kind, "fail")
            if a.kind == "turn":
                angle += a.value
            if a.kind == "move":
                angle_rad = math.radians(angle + {"a": -90, "w": 0, "d": 90}[a.key])
                for _ in range(30):
                    xx = x + math.sin(angle_rad) * a.value * 7 / 30
                    zz = z + math.cos(angle_rad) * a.value * 7 / 30
                    if not (abs(xx) < 1.4 and 3.8 < zz < 4.9):
                        x, z = xx, zz
                if a.key != "w":
                    escaped = True
        self.assertTrue(escaped)
        self.assertLessEqual(d, 1.75)
