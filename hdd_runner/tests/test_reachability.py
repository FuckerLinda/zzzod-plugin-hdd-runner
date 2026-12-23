"""只用合成地面和模拟时钟，不调用游戏或系统输入。"""

from dataclasses import replace
import unittest
import cv2
import numpy as np

from ..local_grid import local_map
from ..navigation import Navigator
from ..reachability import _flood
from ..road_vision import accessible_scores
from ..schema import Frame, Passage
from .test_problem_a import ROAD


def surface():
    img = np.full((1080, 1920, 3), 90, np.uint8)
    img[:400] = 150
    img[653:762] = 36
    return img


class ReachabilityTests(unittest.TestCase):
    def test_narrow_crack_does_not_connect_the_floor(self):
        terrain = np.ones((45, 65), bool)
        origin = np.zeros_like(terrain)
        origin[36:40, 28:36] = True
        terrain[18:23, :] = False
        terrain[18:23, 25:27] = True
        self.assertFalse(_flood(terrain, origin)[:18].any())
        terrain[18:23, 20:30] = True
        self.assertTrue(_flood(terrain, origin)[8, 18])
        self.assertIsNone(_flood(terrain, np.zeros_like(origin)))

    def test_matching_floor_behind_solid_barrier_and_open_door(self):
        img = surface()
        closed = local_map(img, draw=True)
        self.assertFalse(closed.reachable[18:50].any())
        self.assertTrue(closed.reachable[107, 160])
        self.assertFalse(np.isin(closed.front[15:41, :, 0], (1, 4)).any())
        self.assertFalse(np.isin(closed.state[6:], (1, 4)).any())
        img[651:765, 1030:1400] = 90
        for scene, sign in ((img, 1), (img[:, ::-1].copy(), -1)):
            m = local_map(scene, draw=True)
            self.assertTrue(m.reachable[37, 160])
            self.assertLess((m.passage.right - m.passage.left) * sign, 0)
            for x, z in m.left + m.right:
                self.assertIn(m.state[z, x], (1, 4))

    def test_diagonal_paint_rejoins_but_wall_blocks(self):
        img = np.full((1080, 1920, 3), 70, np.uint8)
        for x in range(-550, 1900, 115):
            cv2.line(img, (x, 1100), (x + 520, 640), (141, 141, 141), 57)
        img[624:676] = 24
        m = local_map(img, draw=True)
        self.assertGreater(m.reachable[81:108, 30:290].mean(), 0.9)
        self.assertFalse(m.reachable[:48].any())
        self.assertFalse(m.passage.closed)
        self.assertTrue(
            np.array_equal(m.reachable, local_map(img, draw=False).reachable)
        )

    def test_side_exit_beats_blind_step_and_stops_sprint(self):
        p = Passage(86, 148, 2, 1, 48, 80, 0, False)
        for sign in (-1, 1):
            costs = p if sign == -1 else replace(p, left=p.right, right=p.left)
            road, lanes = (80, 50, 0), (45, 33, 8, 2, 0)
            if sign == 1:
                road, lanes = road[::-1], lanes[::-1]
            turn = Frame(hud=True, passage=costs, road=road, lanes=lanes)
            nav = Navigator()
            nav.tick(turn, 0)
            action = nav.tick(turn, 0.3)
            self.assertEqual(action.kind, "turn")
            self.assertGreater(sign * action.value, 0)
            nav = Navigator()
            for i in range(3):
                a = nav.tick(ROAD, i * 0.4)
            self.assertTrue(a.sprint)
            self.assertEqual(nav.tick(replace(turn, stamp=1.2), 1.2).kind, "wait")
            self.assertEqual(nav.tick(replace(turn, stamp=1.2), 1.3).kind, "wait")
            self.assertEqual(nav.tick(replace(turn, stamp=1.5), 1.5).kind, "wait")
            action = nav.tick(replace(turn, stamp=1.8), 1.8)
            self.assertEqual(action.kind, "turn")
            self.assertGreater(sign * action.value, 0)

    def test_no_road_reward_for_detached_texture(self):
        connected = np.zeros((122, 320), bool)
        connected[67:, :] = True
        connected[25:115, 12:134] = True
        near, far = accessible_scores(connected, (80, 80, 80), (72, 72, 72, 72, 72))
        self.assertGreater(near[0], near[-1])
        self.assertGreater(far[0], 50)
        self.assertEqual(far[-1], 0)
        self.assertEqual(
            accessible_scores(None, (95, 95, 95), (75,) * 5), ((0, 0, 0), (0,) * 5)
        )
