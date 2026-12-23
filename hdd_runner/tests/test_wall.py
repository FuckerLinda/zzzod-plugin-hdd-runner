"""有目标的沿墙脱困。用读数模拟，完全离线，不向游戏发送输入。"""

from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from ..navigation import Mission, Navigator
from ..reader import Reader
from ..schema import Frame, Options, Target, Word
from ..wall_vision import stair_x, view_sample
from ..vision import scene_signature

CLOSED = (0, 0, 0)
OPEN = (54, 85, 55)


def field(m=5.7, x=922, y=175, stairs=None, road=CLOSED, changed=False, bg=100):
    return Frame(
        hud=True,
        targets=() if m is None else (Target(x, y, "距离", 0.90, m),),
        changed=changed,
        road=road,
        stairs=stairs,
        view=(bg,) * 32,
        can_probe=m is None,
    )


class WallTests(unittest.TestCase):
    def test_read_label_below_circle(self):
        r = Reader(MagicMock())
        box = MagicMock(center=(922, 175), score=0.9)
        box.detect_class.class_name = "0001-距离"
        r.ctx.lost_void.detector.run.return_value.results = [box]
        r.text = (
            lambda img, rect, score: [Word("5.7m", 927, 227, 1)]
            if rect[3] >= 243
            else []
        )
        targets = r._targets(np.zeros((1080, 1920, 3), np.uint8), 1)
        self.assertEqual(targets[0].metres, 5.7)

    def hit(self, frame=field(), side="d"):
        n = Navigator(35)
        for i in range(18):
            a = n.tick(frame, i * 0.4)
            if a.key in ("a", "d"):
                self.assertEqual(a.key, side)
                self.assertIsNotNone(n.wall)
                return n
        self.fail("未进入绕行")

    def test_go_further_before_climbing(self):
        n = self.hit()
        seq = [
            field(6.3, 570, 180, 1450, bg=115),
            field(8.5, 310, 192, 1110, bg=129),
            field(8.5, 310, 192, 1080, bg=129),
            field(9.1, 230, 215, 1000, bg=143),
            field(10.2, 175, 235, 990, bg=157),
            field(8.1, 150, 310, 985, bg=169),
            field(6.6, 180, 400, None, OPEN, bg=180),
            field(6.1, 245, 460, None, OPEN, bg=191),
            field(6.1, 245, 460, None, OPEN, bg=191),
        ]
        actions = [n.tick(f, 8 + 0.42 * i) for i, f in enumerate(seq)]
        self.assertEqual(
            [a.key for a in actions[:7]], ["d", "", "w", "w", "w", "w", "w"]
        )
        self.assertTrue(all(a.continuous for a in actions[3:7]))
        self.assertIsNone(n.wall)
        self.assertEqual(actions[-1].kind, "turn")
        self.assertLess(actions[-1].value, 0)

    def test_detour_survives_hidden_marker_then_yields_to_pin(self):
        n = self.hit()
        blank = field(None, stairs=945, changed=True, bg=132)
        self.assertEqual(n.tick(blank, 8).kind, "wait")
        self.assertEqual(n.tick(blank, 8.35).key, "w")
        self.assertTrue(n.tick(replace(blank, view=(149,) * 32), 8.7).continuous)
        self.assertFalse(n.search.probe.phase)
        pin = replace(blank, targets=(Target(953, 344, "交互点", 0.91),))
        self.assertEqual(n.tick(pin, 9).kind, "wait")
        self.assertIsNone(n.wall)
        self.assertEqual(n.tick(pin, 9.3).key, "w")

    def test_dead_end_return_then_change_side(self):
        n = self.hit()
        route = [
            field(6.4, 560, bg=125),
            field(6.4, 560, bg=125),
            field(6.4, 560, bg=125),
            field(7.2, 630, bg=144),
            field(7.2, 630, bg=144),
            field(7.2, 630, bg=144),
            field(6.4, 560, bg=125),
            field(),
        ]
        actions = [n.tick(f, 8 + i * 0.6) for i, f in enumerate(route)]
        self.assertEqual(
            [a.key for a in actions], ["w", "d", "s", "d", "", "w", "a", "a"]
        )
        self.assertTrue(n.wall.switched)
        self.assertEqual(n.wall.side, "a")
        self.assertIn("换侧", actions[-1].note)

    def test_left_stairs_and_duplicate_or_late_frames(self):
        n = self.hit(field(stairs=350), side="a")
        at = replace(field(7, 1350, 184, 900), stamp=42)
        self.assertEqual(n.tick(at, 8).kind, "wait")
        self.assertEqual(n.tick(at, 8.4).kind, "wait")
        self.assertEqual(n.tick(replace(at, stamp=43), 9).key, "w")
        self.assertEqual(n.tick(at, 40).kind, "wait")
        self.assertEqual(n.tick(at, n.wall.began + n.wall.limit).kind, "fail")

    def test_narrow_gap_to_right(self):
        n = self.hit(field(13, 960, 416))
        self.assertEqual(n.wall.pending.duration, 0.14)
        at = n.wall.began
        for i, distance in enumerate((13.04, 11.3, 10.0), 1):
            step = n.tick(field(distance, 875, 416, bg=120), at + i * 0.4)
            self.assertEqual(step.key, "w")
            if i > 1:
                self.assertTrue(step.continuous)
        self.assertIsNone(n.wall)

    def test_step_size_adapts_to_clearance(self):
        n = self.hit(field(11, 960, 410))
        start = n.wall.began
        beside = field(11.1, 860, 410, bg=141)
        forward = n.tick(beside, start + 0.45)
        self.assertEqual(forward.key, "w")
        self.assertGreaterEqual(forward.value, 0.4)
        side = n.tick(beside, start + 1.1)
        self.assertEqual(side.key, "d")
        self.assertGreaterEqual(side.value, 0.4)
        clear_right = self.hit(field(11, 960, 410, road=(0, 16, 90)))
        self.assertGreaterEqual(clear_right.wall.pending.duration, 0.3)

    def test_open_path_steers_while_moving(self):
        f = field(12, 1185, 410, road=OPEN)
        n = Navigator(35)
        n.tick(f, 0)
        a = n.tick(f, 0.4)
        self.assertEqual(a.key, "w")
        self.assertTrue(a.continuous)
        self.assertGreater(a.steer, 5)

    def test_losing_marker_after_passing_gap_starts_road_check(self):
        n = self.hit(field(6.4, 960, 420))
        start = n.wall.began
        lane = field(None, road=(30, 79, 20), changed=True)
        route = [
            field(6.5, 822, 420, changed=True, bg=123),
            field(5.6, 804, 420, changed=True, bg=147),
        ] + [lane] * 10
        steps = [n.tick(f, start + i * 0.55) for i, f in enumerate(route, 1)]
        self.assertTrue(any("向左查看岔路" in a.note for a in steps))
        self.assertFalse(any(a.kind == "attack" for a in steps))
        self.assertEqual(steps[-1].key, "w")
        self.assertIsNone(n.wall)

    def test_blocked_return_does_not_stop(self):
        n = self.hit()
        began = n.wall.began
        route = [field(6.4, 560, bg=125)] * 3 + [field(7.2, 630, bg=144)] * 6
        actions = [n.tick(f, 8 + i * 0.6) for i, f in enumerate(route)]
        self.assertEqual([a.key for a in actions[-4:]], ["w", "w", "s", "a"])
        self.assertIn("回溯受阻", actions[-2].note)
        self.assertTrue(n.wall.switched)
        self.assertEqual(n.wall.began, began)

    def test_sealed_both_sides_uses_one_budget(self):
        n = self.hit()
        start = n.wall.began
        keys = set()
        for i in range(1, 150):
            action = n.tick(field(), start + i * 0.4)
            self.assertNotEqual(action.kind, "fail")
            keys.add(action.key)
        self.assertTrue({"a", "d"} <= keys)
        self.assertEqual(n.tick(field(), start + 60).kind, "fail")

    def test_independent_bypass_budget(self):
        self.assertEqual(Options.from_config({"search_seconds": 35}).bypass_seconds, 60)
        m = Mission(Options.from_config({"search_seconds": 35, "bypass_seconds": 75}))
        self.assertEqual(m.nav.bypass_seconds, 75)
        m.paused()
        self.assertEqual(m.nav.bypass_seconds, 75)
        for bad in (29, 121, False, "75"):
            with self.assertRaises(ValueError):
                Options.from_config({"bypass_seconds": bad})

    def test_stairs_geometry_and_replay_fields(self):
        img = np.full((1080, 1920, 3), 75, np.uint8)
        for i in range(9):
            y = 434 + 22 * i + 2 * i * i
            cv2.line(img, (1320 - i * 12, y), (1580 + i * 12, y + 4), (153,) * 3, 4)
        self.assertGreater(stair_x(img), 1200)
        self.assertLess(stair_x(cv2.flip(img, 1)), 720)
        img[280:844] = 55
        cv2.line(img, (120, 520), (1600, 520), (150,) * 3, 6)
        self.assertIsNone(stair_x(img))
        f = replace(field(stairs=1210), view=view_sample(scene_signature(img)))
        self.assertEqual(Frame.unpack(json.loads(json.dumps(asdict(f)))), f)

    def test_loop_and_enemy_preemption(self):
        n = self.hit()
        for i, f in enumerate(
            (
                field(6.6, 520, bg=120),
                field(6.6, 520, bg=120),
                field(8.5, 310, bg=139),
                field(8.5, 310, bg=139),
                field(9.1, 200, bg=160),
                field(9.1, 200, bg=160),
                field(),
            )
        ):
            a = n.tick(f, 8 + i * 0.52)
        self.assertEqual(n.wall.phase, "回溯")
        self.assertIn("同一位置", a.note)
        a = n.tick(replace(field(), bars=((520, 571),)), 12)
        self.assertEqual(a.kind, "wait")
        self.assertIsNone(n.wall)
