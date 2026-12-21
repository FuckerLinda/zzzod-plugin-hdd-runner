"""连续输入、墙体碰撞与入场弹窗回归。无需连接游戏。"""

import math
import time
import unittest
from unittest.mock import MagicMock, call, patch

from ..controls import Controls
from ..navigation import Navigator, Mission
from ..reader import Reader
from ..schema import Action, Frame, Options, Target, Word


def marker(distance, x=960, **kwargs):
    return Frame(hud=True, targets=(Target(x, 440, "距离", 0.95, distance),), **kwargs)


def simulate(left, right, speed, interval, blocked_left=False, edge=True):
    # 角色 (0,0) 朝北，目标 (0,19)，墙在 6~8 米之间。
    # 只有模拟器知道墙体和坐标，导航器只得到路标投影、距离、背景是否变化。
    nav = Navigator()
    x = z = angle = 0.0
    t = 100
    actions = []
    changed = True
    for _ in range(160):
        d = math.hypot(x, 19 - z)
        if d <= 1.75:
            return True, actions
        err = (math.degrees(math.atan2(-x, 19 - z)) - angle + 180) % 360 - 180
        px = round(960 + 22 * err)
        visible = (110 < px < 1790) or (edge and abs(err) <= 90)
        f = (
            marker(round(d, 1), min(1760, max(160, px)), stamp=t, changed=changed)
            if visible
            else Frame(hud=True, stamp=t, changed=changed)
        )
        a = nav.tick(f)
        actions.append(a.key or a.kind)
        if a.kind == "fail":
            break
        prior = (x, z, angle)
        t += interval
        if a.kind == "turn":
            angle += a.value
        if a.kind == "move":
            angle += a.steer
            theta = math.radians(angle + {"w": 0, "a": -90, "d": 90, "s": 180}[a.key])
            duration = min(interval, a.value) if a.continuous else a.value
            if not a.continuous:
                t += duration
            dx = math.sin(theta) * speed * duration / 60
            dz = math.cos(theta) * speed * duration / 60
            for _ in range(60):
                if not (
                    left < x + dx < right
                    and 6 <= z <= 8
                    or (blocked_left and x + dx < -1)
                ):
                    x += dx
                if not (left < x < right and 6 <= z + dz <= 8):
                    z += dz
        changed = (
            abs(x - prior[0]) + abs(z - prior[1]) > 0.15 or abs(angle - prior[2]) > 1.0
        )
    return False, actions


class ObstacleTests(unittest.TestCase):
    def test_72_wall_cases(self):
        for left, right in [
            (-1.4, 1.4),
            (-4, 4),
            (-8, 8),
            (-36, 3),
            (-3, 36),
            (-35, 6),
        ]:
            for speed in (5, 7, 9):
                for interval in (0.12, 0.24, 0.4, 0.6):
                    with self.subTest(
                        left=left, right=right, speed=speed, interval=interval
                    ):
                        success, path = simulate(
                            left, right, speed, interval, blocked_left=left == -35
                        )
                        self.assertTrue(success, path)
                        self.assertIn("a", path)
                        if left <= -35:
                            self.assertIn("s", path)
                            self.assertIn("d", path)

    def test_sealed_beyond_search_range(self):
        ok, path = simulate(-40, 40, 7, 0.24)
        self.assertFalse(ok)
        self.assertEqual(path[-1], "fail")
        self.assertLess(len(path), 40)

    def test_lost_marker_during_bypass(self):
        ok, path = simulate(-8, 8, 7, 0.24, edge=False)
        self.assertTrue(ok, path)
        self.assertIn("turn", path)

    def test_no_camera_snapback_after_sidestep(self):
        nav = Navigator()
        for _ in range(9):
            a = nav.tick(marker(10))
            if a.key == "a":
                break
        self.assertEqual(a.key, "a")
        self.assertEqual(nav.tick(marker(11, 1420)).key, "w")
        self.assertEqual(nav.tick(marker(8.5, 1530)).key, "w")
        self.assertEqual(nav.tick(marker(6, 1670)).kind, "turn")

    def test_approach_bounded(self):
        nav = Navigator()
        seq = [nav.tick(marker(1.5)) for _ in range(18)]
        self.assertTrue(any(a.kind == "fail" for a in seq))

    def test_long_clear_straight_no_fake_detour(self):
        nav = Navigator()
        nav.tick(marker(54))
        for i in range(70):
            a = nav.tick(marker(54 - i * 0.56, 1022, stamp=20 + i * 0.13))
            self.assertTrue(a.continuous)
            self.assertEqual(a.key, "w")
            self.assertGreater(a.steer, 0)
            self.assertLessEqual(a.steer, 5)
        self.assertFalse(nav.tick(marker(3)).continuous)


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.ctx = MagicMock()
        self.pad = self.ctx.controller
        self.pad.background_mode = False
        self.pad.game_win.is_win_active = True
        self.ctx.run_context.is_context_running = True
        self.io = Controls(self.ctx)
        self.addCleanup(self.io.release)

    def send(self, a, sampled=None):
        self.io.apply(a, None, 100, self.io.epoch, sampled=sampled)

    def drive(self, seconds=1.2):
        self.send(Action("move", "跟随", key="w", continuous=True, value=seconds))

    def test_single_press_for_many_frames(self):
        self.drive()
        for i in range(20):
            self.send(
                Action("move", "微调", key="w", continuous=True, value=1.1, steer=2.0)
            )
        self.pad.move_w.assert_called_once_with(press=True)
        self.assertEqual(self.pad.turn_by_angle_diff.call_count, 20)
        self.send(Action("wait", "路标消失"))
        self.assertEqual(
            self.pad.move_w.call_args_list, [call(press=True), call(release=True)]
        )

    def test_release_before_combat(self):
        self.drive()
        b = self.ctx.auto_battle_context
        b.start_auto_battle.side_effect = lambda: self.pad.move_w.assert_called_with(
            release=True
        )
        self.send(Action("fight", "遇敌"))
        b.start_auto_battle.assert_called_once()
        self.assertIsNone(self.io.forward)

    def test_release_before_large_turn(self):
        self.drive()
        self.send(Action("turn", "转向", value=20))
        self.assertEqual(
            self.pad.method_calls[-2:],
            [call.move_w(release=True), call.turn_by_angle_diff(-20)],
        )

    def test_pausing_while_walking_releases_key(self):
        self.drive()
        self.io.release()
        self.pad.move_w.assert_called_with(release=True)
        self.assertIsNone(self.io.forward)

    def test_watchdog_on_loss_of_focus(self):
        self.drive()
        token = self.io.forward
        self.pad.game_win.is_win_active = False
        self.assertTrue(token.wait(1))
        with self.io.lock:
            self.pad.move_w.assert_called_with(release=True)

    def test_watchdog_on_stalled_ocr(self):
        self.drive(0.085)
        self.assertTrue(self.io.forward.wait(1))
        with self.io.lock:
            self.pad.move_w.assert_called_with(release=True)

    def test_old_watchdog_cannot_release_new_hold(self):
        self.drive(0.09)
        self.io.stop_forward()
        self.drive(1.25)
        self.assertFalse(self.io.forward.wait(0.15))
        self.assertEqual(
            self.pad.move_w.call_args_list,
            [call(press=True), call(release=True), call(press=True)],
        )

    def test_delay_already_used_up_last_step(self):
        self.drive()
        self.send(Action("move", "接近", key="w", value=0.17), time.monotonic() - 0.3)
        self.assertEqual(
            self.pad.move_w.call_args_list, [call(press=True), call(release=True)]
        )

    def test_exception_when_steering_releases_forward(self):
        self.pad.turn_by_angle_diff.side_effect = RuntimeError("操作失败")
        with self.assertRaises(RuntimeError):
            self.send(
                Action("move", "微调", key="w", value=0.4, steer=2.5, continuous=True)
            )
        self.pad.move_w.assert_called_with(release=True)


class BriefingTests(unittest.TestCase):
    def identify(self, body, extra=False):
        r = Reader(MagicMock())
        buttons = [Word("确认", 978, 664)]
        if extra:
            buttons.append(Word("取消", 724, 664))
        words = [Word("限时挑战：实力派演技", 960, 487), Word(body, 945, 532)]
        r.text = lambda img, rect, *args: buttons if rect[0] == 576 else words
        with patch(Reader.__module__ + ".briefing_badge", return_value=(852, 664)):
            return r._briefing(None)

    def test_body_is_not_title(self):
        reading = self.identify("离开目标区域后将重置计时，请在限制时间内返回")
        self.assertEqual(reading.briefing, (978, 664))
        m = Mission(Options(mode="resume", dialogue=False))
        self.assertEqual(m.tick(reading, 0).kind, "wait")
        self.assertEqual(m.tick(reading, 0.4).point, (978, 664))

    def test_confirmation_or_purchase_still_stops(self):
        for text in (
            "是否放弃挑战",
            "需要消耗电量",
            "是否离开",
            "确认重置进度",
            "购买次数",
        ):
            self.assertTrue(self.identify(text).blocked)
        self.assertTrue(self.identify("确认离开", extra=True).blocked)
