"""高处路标的回归场景。起点来自截图，之后的运动与台阶位置为模拟输入。"""

from dataclasses import replace
import unittest

import cv2
import numpy as np

from ..navigation import Navigator
from ..schema import DRIVE_KEYS, Frame, Passage, Target
from ..stair_route import StairRoute
from ..wall_vision import WallMotion, stair_x


WALL = Frame(
    hud=True,
    changed=False,
    targets=(Target(922, 175, "距离", 0.898, 5.7),),
    road=(0, 0, 0),
    passage=Passage(195.03, 175.67, 2, 2, 94, 82, 0, False),
)
BLIND = replace(WALL, targets=(), can_probe=True)


class ElevatedRoute(unittest.TestCase):
    def start(self, f=WALL):
        nav = Navigator()
        for i in range(10):
            a = nav.tick(f, i * 0.30)
            if nav.wall:
                self.assertIsInstance(nav.wall, StairRoute)
                return nav, nav.wall.began, a
        self.fail("没有在受阻后进入沿墙状态")

    def test_longer_distance_then_missing_then_up(self):
        nav, start, a = self.start()
        self.assertEqual(a.key, "d")
        for i, (x, dist, stairs) in enumerate(
            [(780, 6.5, None), (580, 8.2, 1500), (395, 10.4, 1260)], 1
        ):
            f = replace(
                WALL, targets=(Target(x, 171, "距离", 0.9, dist),), stairs=stairs
            )
            a = nav.tick(f, start + 0.28 * i)
            self.assertEqual((a.key, a.continuous, a.steer), ("d", True, 0))
        for i, stairs in enumerate((994, 1001, None, 960, None, None)):
            a = nav.tick(
                replace(BLIND, stairs=stairs, wall_motion=True), start + 1 + 0.28 * i
            )
            self.assertEqual((a.key, a.continuous, a.steer), ("w", True, 0))
            self.assertIsNotNone(nav.wall)
        # 到达平台时仍然比最初远，应该允许交还跟标。
        level = replace(
            WALL,
            targets=(Target(690, 365, "距离", 0.91, 8.4),),
            road=(65, 76, 50),
            wall_motion=True,
        )
        nav.tick(level, start + 2.7)
        self.assertIsNone(nav.wall)
        self.assertEqual(nav.tick(level, start + 3.0).kind, "turn")

    def test_two_blocked_probes_do_not_reverse_moving_side(self):
        nav, start, a = self.start()
        step = 0
        for i in range(1, 27):
            moving = a.key == "d" or step >= 3
            old = a.key
            a = nav.tick(replace(BLIND, wall_motion=moving), start + 0.25 * i)
            if old == "d" and a.key == "w":
                step += 1
            self.assertIn(a.key, ("d", "w"))
            self.assertIsNotNone(nav.wall)
        self.assertEqual(step, 3)
        self.assertEqual(nav.wall.switches, 0)
        self.assertGreaterEqual(nav.wall.forward, 2)
        self.assertEqual(nav.wall.phase, "通过入口")

    def test_cross_start_before_testing_other_side(self):
        nav, start, a = self.start()
        shift = 0
        for i in range(1, 65):
            moving = a.key in ("a", "d")
            shift += (int(a.key == "d") - int(a.key == "a")) * 55
            t = replace(WALL.targets[0], x=922 - shift)
            a = nav.tick(
                replace(WALL, targets=(t,), wall_motion=moving), start + i * 0.25
            )
            self.assertEqual(a.kind, "move")
            if nav.wall.switches and a.key == "w":
                self.assertLessEqual(nav.wall.offset, -0.64)
                break
        else:
            self.fail("应在另一侧越过起点后再次试走")
        self.assertEqual(nav.wall.switches, 1)
        self.assertEqual(nav.tick(WALL, start + nav.wall.limit).kind, "fail")

    def test_reversed_and_positive_stair_evidence(self):
        f = replace(WALL, passage=Passage(173.84, 193.08, 2, 2, 82, 94, 0, False))
        nav, start, a = self.start(f)
        self.assertEqual(a.key, "a")
        self.assertEqual(nav.tick(replace(f, stairs=1420), start + 0.3).key, "d")
        self.assertEqual(nav.tick(replace(f, stairs=965), start + 0.6).key, "w")
        self.assertEqual(nav.tick(replace(f, interact=True), start + 0.8).kind, "wait")
        self.assertIsNone(nav.wall)

    def test_time_without_pressed_keys_is_not_distance(self):
        drive = dict.fromkeys(DRIVE_KEYS, 0.0)
        f = replace(WALL, drive=tuple(drive.values()))
        nav, start, a = self.start(f)
        self.assertEqual(a.key, "d")
        drive["d"] = 0.16
        f = replace(f, drive=tuple(drive.values()), stamp=31.0)
        self.assertEqual(nav.tick(f, start + 1.6).key, "d")
        self.assertAlmostEqual(nav.wall.used, 0.16)
        self.assertEqual(nav.tick(f, start + 1.7).kind, "wait")
        drive["d"] = 1.23
        f = replace(f, targets=(replace(WALL.targets[0], x=560),))
        self.assertEqual(
            nav.tick(
                replace(f, stamp=32.0, drive=tuple(drive.values()), wall_motion=True),
                start + 2.7,
            ).key,
            "w",
        )
        drive["d"] = 1.43
        drive["w"] = 0.11
        nav.tick(
            replace(f, stamp=33.0, drive=tuple(drive.values()), wall_motion=True),
            start + 3.1,
        )
        self.assertAlmostEqual(nav.wall.offset, 1.43)
        self.assertEqual(nav.wall.forward, 0)

    def test_motion_ignores_center_animation_and_stale_frames(self):
        sample = WallMotion()
        img = np.zeros((1080, 1920, 3), np.uint8)
        for x in range(110, 1840, 64):
            for y in range(330, 750, 69):
                cv2.rectangle(img, (x, y), (x + 22, y + 28), (190,) * 3, -1)
        self.assertIsNone(sample.sample(img, 1))
        img[400:720, 830:1110] = 200
        self.assertIs(sample.sample(img, 1.2), False)
        self.assertIsNone(sample.sample(img, 1.2))
        self.assertIs(sample.sample(np.roll(img, 12, axis=1), 1.5), True)
        self.assertIsNone(sample.sample(img, 3.1))

    def test_avatar_splits_one_stairway(self):
        img = np.full((1080, 1920, 3), 75, np.uint8)
        for i in range(9):
            y = 434 + 22 * i + 2 * i * i
            cv2.line(img, (650 - i * 12, y), (1270 + i * 12, y + 4), (153,) * 3, 4)
        img[370:880, 845:1075] = 43
        self.assertLess(abs(stair_x(img) - 960), 165)

    def test_level_marker_can_move_away_while_inside_a_passage(self):
        # 正常平地入口在右侧，前半段的米数持续增加，仍在移动时不要反转。
        f = replace(
            WALL,
            targets=(Target(1042, 361, "距离", 0.90, 13.5),),
            road=(84, 92, 91),
            passage=Passage(54, 43, 1, 0, 48, 10, 0, False),
        )
        nav = Navigator()
        nav.tick(f, 0.0)
        self.assertEqual(nav.tick(f, 0.3).key, "d")
        self.assertEqual(nav.tick(f, 0.8).key, "w")
        for i in range(1, 9):
            t = replace(f.targets[0], metres=13.5 + 0.37 * i)
            a = nav.tick(replace(f, targets=(t,), wall_motion=True), 0.8 + 0.25 * i)
            self.assertEqual(a.key, "w")
            self.assertIsNotNone(nav.wall)
        nav.tick(replace(f, targets=(replace(t, metres=16.8),), wall_motion=True), 3.2)
        self.assertIsNone(nav.wall)

    def test_one_spurious_pin_cannot_erase_route(self):
        nav, start, _ = self.start()
        original = nav.wall
        pin = replace(WALL, targets=(Target(980, 370, "交互点", 0.9, None),))
        self.assertEqual(nav.tick(pin, start + 0.25).kind, "wait")
        self.assertIs(nav.wall, original)
        self.assertEqual(
            nav.tick(replace(WALL, wall_motion=True), start + 0.45).key, "d"
        )
        nav.tick(pin, start + 0.75)
        nav.tick(pin, start + 0.99)
        self.assertIsNone(nav.wall)
