"""局部模型与运动回馈。画面由数组合成，按键序列仅在内存中运行。"""

import unittest
from dataclasses import replace

import numpy as np
from ..local_grid import _occluded, _near_opening, local_map
from ..navigation import Navigator
from ..schema import Options
from ..wall import Place
from ..road import RoadScout
from .test_local_route import field, GATE, RAIL
from .test_stair_route import WALL, BLIND


class Feedback(unittest.TestCase):
    def test_static_marker_beats_jitter(self):
        nav = Navigator()
        moves = []
        for i in range(18):
            f = replace(
                WALL,
                stamp=0.25 * i,
                changed=True,
                wall_motion=True,
                wall_flow=(4.8, 4.9),
                view=((i % 2) * 60,) * 32,
            )
            a = nav.tick(f, 0.25 * i)
            if a.key and (not moves or a.key != moves[-1]):
                moves.append(a.key)
        self.assertEqual(moves[:6], ["w", "d", "w", "a", "w", "sd"])

    def test_blocked_gate_changes_side_promptly(self):
        nav = Navigator()
        seq = [
            nav.tick(field(GATE, i * 0.25, 1042, wall_motion=True)).key
            for i in range(6)
        ]
        self.assertEqual(seq, ["", "d", "d", "w", "w", "sa"])

    def test_progress_then_slight_offset(self):
        # 前进确实有效。卡在入口边上时，当前全图评分突然偏向反侧。
        for right, expected in [(True, "wd"), (False, "wa")]:
            nav = Navigator()
            seq = []
            for i, d in enumerate(
                [18, 18, 18, 18, 17.25, 16.6, 16, 15.5, 15.5, 15.5, 15.5]
            ):
                p = GATE if right == (i < 7) else RAIL
                x = (1042 if right else 765) if i < 3 else 960
                seq.append(nav.tick(field(p, i * 0.25, x, d)).key)
            self.assertEqual(seq[-1], expected)
            self.assertEqual(nav.tick(field(p, 2.99, 960, d)).key, "w")
            self.assertFalse(nav.visited)

    def test_motion_direction_and_distance(self):
        pos = Place(None, ())
        pan = replace(BLIND, wall_motion=True, wall_flow=(3.9, 4.1))
        self.assertFalse(pos.travelled(pos, pan, "w"))
        self.assertTrue(pos.travelled(pos, pan, "a"))
        self.assertFalse(pos.travelled(pos, pan, "d"))
        self.assertTrue(pos.travelled(pos, replace(pan, wall_flow=(-2, 3)), "w"))
        old = WALL.targets[0]
        self.assertTrue(
            Place(old, ()).travelled(Place(replace(old, metres=7.8), ()), WALL, "d")
        )

    def test_shadow_and_passage(self):
        grid = np.zeros((17, 27), np.float32)
        grid[3:5, :11] = 1.0
        hidden = _occluded(grid)
        self.assertFalse(hidden[3].any())
        self.assertTrue(hidden[10, 3])
        self.assertFalse(hidden[10, 22])
        self.assertGreater(_near_opening(grid), 0)
        self.assertLess(_near_opening(grid[:, ::-1]), 0)

    def test_no_pin_tie_uses_near_opening(self):
        for sign in (1, -1):
            f = replace(
                BLIND,
                passage=replace(GATE, opening=28 * sign),
                road=(70, 75, 70),
                lanes=(71, 70, 69, 70, 71),
            )
            self.assertGreater(RoadScout()._best_lane(f)[2] * sign, 0)

    def test_view_does_not_change_plan(self):
        img = np.full((1080, 1920, 3), 87, np.uint8)
        img[360:700, 200:650] = (28, 32, 36)
        on = local_map(img, draw=True)
        off = local_map(img)
        self.assertTrue(Options.from_config({}).show_map)
        self.assertFalse(Options.from_config({"show_map": False}).show_map)
        self.assertEqual(on.passage, off.passage)
        self.assertTrue(np.array_equal(on.state, off.state))
        self.assertEqual((on.left, on.right), (off.left, off.right))
        self.assertIsNone(off.front)
        self.assertEqual(on.front.shape, (102, 320, 2))
        self.assertEqual(on.state.shape, (17, 27))
        # 无人物与浮窗的可见路面应保留，不能固定清空整条中线与两角。
        self.assertTrue(np.all(on.state[:4, 13] == 1))
        self.assertTrue(np.all(on.state[0, [0, -1]] == 1))
        self.assertTrue(np.all(on.front[-2, [8, 160, 311], 0] == 1))
        for path in (on.left, on.right):
            self.assertEqual(path[-1][1], 16)
