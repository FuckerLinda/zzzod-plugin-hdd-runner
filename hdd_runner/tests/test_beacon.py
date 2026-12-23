"""红色机器靠近、遮挡、变蓝、打断与恢复。"""

from dataclasses import asdict, replace
import json
import unittest

import cv2
import numpy as np

from ..beacon import red_machines
from ..navigation import Mission
from ..schema import Frame, Options, Target


LEFT = Frame(hud=True, machines=((470, 564, 92),), beams=(470,))
CENTRE = Frame(hud=True, machines=((960, 559, 97),), beams=(960,))
EMPTY = Frame(hud=True)


class MachineTests(unittest.TestCase):
    def test_light_colour_and_structure(self):
        img = np.full((1080, 1920, 3), 72, dtype=np.uint8)
        cv2.line(img, (900, 230), (900, 500), (255, 172, 125), 4)
        self.assertFalse(red_machines(img)[0])
        cv2.polylines(
            img,
            [np.array([[870, 550], [900, 520], [930, 550], [900, 580]])],
            True,
            (245, 72, 43),
            3,
        )
        cv2.rectangle(img, (857, 545), (943, 555), (250, 112, 32), -1)
        found, _ = red_machines(img)
        self.assertTrue(any(abs(x - 900) < 7 for x, _, _ in found))
        self.assertFalse(red_machines(img[:, :, ::-1].copy())[0])

    def test_two_frames_then_move_until_red_disappears(self):
        m = Mission(Options())
        first = replace(LEFT, stamp=0)
        self.assertEqual(m.tick(first, 0).kind, "wait")
        self.assertEqual(m.tick(first, 0.1).kind, "wait")
        a = m.tick(LEFT, 0.3)
        self.assertTrue(a.kind == "turn" and a.value < 0)
        a = m.tick(CENTRE, 0.6)
        self.assertTrue(a.kind == "move" and a.continuous and a.key == "w")
        self.assertEqual(m.tick(replace(EMPTY, beams=(962,)), 0.9).key, "w")
        self.assertEqual(m.tick(EMPTY, 1.2).kind, "wait")
        self.assertIsNone(m.machine.target)
        mark = replace(EMPTY, targets=(Target(958, 410, "距离", 0.92, 8),))
        m.tick(mark, 1.5)
        self.assertEqual(m.tick(mark, 1.8).note, "沿路标连续前进")

    def test_battle_yields_only_to_confirmed_device(self):
        m = Mission(Options())
        m.live = 3
        m.fighting = True
        m.last_enemy = 0
        self.assertEqual(m.tick(CENTRE, 0.2).kind, "fight")
        self.assertEqual(m.tick(CENTRE, 0.5).kind, "stop")
        self.assertFalse(m.fighting)
        self.assertEqual(m.tick(CENTRE, 0.8).key, "w")
        modal = Frame(briefing=(977, 650))
        self.assertEqual(m.tick(modal, 1.2).kind, "wait")
        self.assertEqual(m.tick(modal, 1.6).point, (977, 650))
        self.assertIsNone(m.machine.target)

    def test_beam_alone_cannot_start_or_prolong_indefinitely(self):
        m = Mission(Options())
        beam = replace(EMPTY, beams=(960,))
        for t in (0, 0.3):
            self.assertNotEqual(m.tick(beam, t).key, "w")
        m.tick(CENTRE, 0.6)
        m.tick(CENTRE, 0.9)
        self.assertEqual(m.tick(beam, 1.4).key, "w")
        self.assertNotEqual(m.tick(beam, 2.8).key, "w")
        self.assertIsNone(m.machine.target)

    def test_unreachable_device_and_replay(self):
        m = Mission(Options())
        f = Frame.unpack(json.loads(json.dumps(asdict(LEFT))))
        self.assertEqual(f, LEFT)
        for i in range(25):
            m.tick(f, i * 0.5)
        self.assertTrue(m.machine.skip)
        m.paused()
        self.assertFalse(m.machine.skip)
