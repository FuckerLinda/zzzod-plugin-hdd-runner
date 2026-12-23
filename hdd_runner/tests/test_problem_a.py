"""无标记路口的连续动作、重新选路与组合键释放。"""

from dataclasses import replace
import unittest
from unittest.mock import MagicMock, call

from ..controls import Controls
from ..navigation import Navigator
from ..schema import Action, Frame, Target


MARK = Frame(hud=True, targets=(Target(960, 450, "距离", 0.95, 15.0),))
# 同一路口的三个视角。第三个视角近处右侧虚高，远处道路向左前方延伸。
ROCK = Frame(hud=True, road=(84, 87, 87), lanes=(45, 26, 45, 53, 47), can_probe=True)
TRUCK = replace(ROCK, road=(82, 0, 0), lanes=(45, 45, 50, 51, 44))
ROAD = replace(ROCK, road=(84, 70, 91), lanes=(66, 68, 58, 37, 39), changed=False)


class CorridorTests(unittest.TestCase):
    def test_junction_sweep_and_sprint(self):
        nav = Navigator(35, first_step=False)
        frames = (MARK, MARK, ROCK, ROCK, TRUCK, ROAD, ROAD)
        actions = [nav.tick(f, i * 0.4) for i, f in enumerate(frames)]
        self.assertEqual(
            [a.kind for a in actions[-4:]], ["turn", "turn", "wait", "move"]
        )
        a = actions[-1]
        self.assertTrue(a.continuous and a.sprint and a.key == "w")
        self.assertLess(a.steer, 0)
        self.assertFalse(nav.search.probe.phase)
        self.assertEqual(nav.tick(MARK, 3).kind, "wait")
        self.assertEqual(nav.tick(MARK, 3.4).note, "沿路标连续前进")

    def test_clear_road_on_resume_needs_fresh_readings(self):
        for f, sign in (
            (ROAD, -1),
            (replace(ROAD, road=ROAD.road[::-1], lanes=ROAD.lanes[::-1]), 1),
        ):
            nav = Navigator(45, first_step=False)
            for t in (0, 0.4, 0.4):
                self.assertEqual(nav.tick(replace(f, stamp=t), t).kind, "wait")
            a = nav.tick(replace(f, stamp=0.8), 0.8)
            self.assertGreater(a.steer * sign, 0)
            self.assertTrue(a.sprint)
            for i in range(1, 6):
                self.assertTrue(nav.tick(f, 0.8 + 0.5 * i).sprint)
            self.assertNotEqual(nav.tick(replace(f, interact=True), 3.4).kind, "move")

    def test_measure_key_hold_and_change_direction_even_after_moving(self):
        nav = Navigator(35, first_step=False)

        def read(now, seconds, level):
            return nav.tick(replace(ROAD, drive=(seconds,), view=(level,) * 32), now)

        read(0, 10, 50)
        read(0.2, 10, 50)
        self.assertTrue(read(0.4, 10, 50).sprint)
        self.assertTrue(read(1, 10.4, 55).sprint)
        self.assertTrue(read(1.8, 11, 63).sprint)
        self.assertTrue(nav.search.road.moved)
        # 经过四秒，但 W 实际只按了两秒。
        self.assertTrue(read(4.4, 12, 63).sprint)
        self.assertEqual(read(5.4, 13, 63).kind, "wait")
        self.assertEqual(read(5.6, 13, 63).kind, "turn")
        read(6, 13, 63)
        self.assertTrue(read(6.4, 13, 63).sprint)
        r = nav.search.road
        self.assertGreaterEqual(abs(r._angle(r.start_yaw - r.tried[0])), 48)
        self.assertEqual(read(35, 13, 63).kind, "fail")

    def test_running_and_then_check_for_enemies(self):
        nav = Navigator(35, first_step=False)
        f = replace(ROAD, lanes=(40, 52, 72, 50, 32), changed=True)
        for i in range(3):
            a = nav.tick(f, i * 0.3)
        self.assertTrue(a.sprint)
        for i in range(1, 13):
            self.assertTrue(nav.tick(f, 0.6 + i * 0.5).sprint)
        self.assertEqual(nav.tick(f, 7.1).kind, "wait")
        nav.tick(f, 7.4)
        self.assertTrue(nav.search.probe.phase)

    def test_no_run_on_blank_or_interruption(self):
        blank = replace(ROAD, road=(0, 0, 0), lanes=(0,) * 5)
        nav = Navigator(35, first_step=False)
        for i, f in enumerate([MARK, MARK] + [blank] * 12):
            if i >= 2:
                self.assertNotEqual(nav.tick(f, i * 0.35).kind, "move")
            else:
                nav.tick(f, i * 0.35)
        for change in (
            dict(hud=False),
            dict(bars=((700, 450),)),
            dict(indicators=((700, 780),)),
            dict(contact="命中"),
        ):
            nav = Navigator(45, first_step=False)
            for i in range(3):
                a = nav.tick(ROAD, i * 0.4)
            self.assertTrue(a.sprint)
            self.assertNotEqual(nav.tick(replace(ROAD, **change), 1.3).kind, "move")

    def test_only_sprint_far_and_clear(self):
        for distance, expected in ((15, True), (5, False)):
            f = replace(
                MARK,
                targets=(replace(MARK.targets[0], metres=distance),),
                road=(85, 80, 70),
            )
            nav = Navigator(35)
            nav.tick(f, 0)
            self.assertEqual(nav.tick(f, 0.4).sprint, expected)


class SprintTests(unittest.TestCase):
    def setUp(self):
        ctx = MagicMock()
        self.pad = ctx.controller
        self.pad.background_mode = False
        self.pad.game_win.is_win_active = True
        ctx.run_context.is_context_running = True
        self.io = Controls(ctx)
        self.addCleanup(self.io.release)
        self.run = Action(
            "move", "冲刺", key="w", value=1.4, continuous=True, sprint=True
        )

    def send(self, a):
        self.io.apply(a, None, 0, self.io.epoch)

    def test_sprint_once_and_stop(self):
        for i in range(8):
            self.send(self.run)
        self.send(Action("wait", "停步"))
        self.assertEqual(
            self.pad.method_calls,
            [
                call.move_w(press=True),
                call.dodge(press=True),
                call.dodge(release=True),
                call.move_w(release=True),
            ],
        )

    def test_keep_w_when_dropping_shift(self):
        self.send(self.run)
        self.send(replace(self.run, sprint=False))
        self.pad.move_w.assert_called_once_with(press=True)
        self.assertEqual(
            self.pad.dodge.call_args_list, [call(press=True), call(release=True)]
        )
        self.io.release()
        self.pad.move_w.assert_called_with(release=True)

    def test_failed_steer_releases_both(self):
        self.pad.turn_by_angle_diff.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            self.send(replace(self.run, steer=-11))
        self.pad.dodge.assert_called_with(release=True)
        self.pad.move_w.assert_called_with(release=True)
