"""能量罐按发光环与排列识别，短暂清障不能触发自动战斗或打断上楼。"""

from dataclasses import asdict, replace
import unittest

import cv2
import numpy as np

from ..canister import ClearCanisters, energy_packs
from ..navigation import Mission
from ..schema import Frame, Options, Target

SIDE = Frame(
    hud=True,
    road=(72, 61, 48),
    targets=(Target(1434, 465, "距离", 0.9, 75.9),),
    canisters=((291, 576, 31),),
)
NEAR = replace(SIDE, canisters=((975, 605, 51),))


class CanisterTests(unittest.TestCase):
    def test_luminous_caps_require_stack_and_shell(self):
        for ring in ((125, 156, 255), (187, 255, 33)):
            img = np.full((1080, 1920, 3), 50, np.uint8)
            for i in range(2):
                center = (1460 - i * 7, 420 + i * 94)
                cv2.circle(img, center, 42, (149, 86, 62), -1)
                cv2.ellipse(img, center, (16, 19), 8, 0, 360, ring, 3)
                self.assertEqual(len(energy_packs(img)), i)
            blank = np.full_like(img, 50)
            for y in (420, 514):
                cv2.circle(blank, (705, y), 19, ring, 3)
            self.assertFalse(energy_packs(blank))
        self.assertEqual(Frame.unpack(asdict(SIDE)), SIDE)

    def test_turn_step_attack_and_resume(self):
        m = Mission(Options(mode="resume"))
        centre = replace(SIDE, canisters=((903, 576, 32),))
        frames = (SIDE, SIDE, SIDE, centre, NEAR, NEAR, NEAR, NEAR, NEAR)
        actions = [m.tick(f, i * 0.32) for i, f in enumerate(frames)]
        self.assertLess(actions[2].value, 0)
        self.assertEqual(
            [a.kind for a in actions[2:6]], ["turn", "move", "attack", "attack"]
        )
        self.assertEqual(sum(a.kind == "attack" for a in actions), 2)
        self.assertFalse(m.fighting)
        self.assertEqual(m.waves, 0)
        self.assertNotIn("能量罐", actions[-1].note)

    def test_no_turn_while_bypassing_and_no_repeat(self):
        c = ClearCanisters()
        self.assertIsNone(c.tick(SIDE, 0, True))
        self.assertEqual(c.tick(NEAR, 0.2, True).kind, "wait")
        self.assertEqual(c.tick(NEAR, 0.4, True).kind, "attack")
        self.assertEqual(c.tick(NEAR, 0.8, True).kind, "attack")
        for i in range(1, 10):
            self.assertIsNone(c.tick(NEAR, i, True))
        self.assertIsNone(c.tick(replace(NEAR, canisters=()), 10, True))
        self.assertEqual(c.tick(NEAR, 11.5, True).kind, "wait")

    def test_interrupts_and_stale_frames(self):
        for kw in (
            dict(bars=((811, 307),)),
            dict(boss=True),
            dict(interact=True),
            dict(indicators=((20, 40),)),
            dict(machines=((465, 412, 80),)),
            dict(targets=(Target(961, 381, "交互点", 0.9, None),)),
            dict(road=None),
        ):
            c = ClearCanisters()
            c.tick(NEAR, 0.0, False)
            self.assertIsNone(c.tick(replace(NEAR, **kw), 0.2, False))
            self.assertIsNone(c.target)
        c = ClearCanisters()
        f = replace(NEAR, stamp=50.0)
        c.tick(f, 0.0, False)
        self.assertEqual(c.tick(f, 0.5, False).kind, "wait")
        self.assertIsNone(c.tick(f, 2.7, False))

    def test_after_turn_occluded_only_once(self):
        c = ClearCanisters()
        empty = replace(SIDE, canisters=())
        c.tick(SIDE, 0.0, False)
        self.assertEqual(c.tick(SIDE, 0.2, False).kind, "turn")
        self.assertEqual(c.tick(empty, 0.4, False).kind, "attack")
        self.assertIsNone(c.tick(empty, 0.9, False))
        c = ClearCanisters()
        c.tick(SIDE, 0.0, False)
        self.assertIsNone(c.tick(empty, 0.4, False))

    def test_return_view_only_if_previous_marker_was_lost(self):
        c = ClearCanisters()
        c.tick(SIDE, 0, False)
        turn = c.tick(SIDE, 0.2, False)
        lost = replace(SIDE, targets=(), canisters=())
        self.assertEqual(c.tick(lost, 0.45, False).kind, "attack")
        self.assertEqual(c.tick(lost, 0.85, False).value, -turn.value)
        self.assertIsNone(c.tick(lost, 1.0, False))
