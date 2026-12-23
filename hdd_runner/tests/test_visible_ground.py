"""小窗与识别帧隔离、遮挡恢复和冲刺制动。只用数组、模拟时钟及控制器。"""

from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

from ..ground import GroundHistory
from ..local_grid import local_map
from ..navigation import Navigator
from ..screen_regions import GameView, overlay_rects
from .test_problem_a import ROAD
from .test_local_route import field


def scene():
    img = np.full((1080, 1920, 3), 94, np.uint8)
    img[:856] = (47, 50, 52)
    return img


class VisibleGroundTests(unittest.TestCase):
    def test_barrier_and_center_opening(self):
        img = scene()
        img[388:930, 858:1060] = (34, 55, 182)
        m = local_map(img, draw=True)
        self.assertTrue(m.passage.closed)
        self.assertFalse(m.left or m.right)
        self.assertFalse(np.isin(m.state[2:], [1, 4]).any())
        self.assertTrue(np.isin(m.state[0, [0, -1]], [1, 4]).all())
        self.assertTrue(np.isin(m.front[:65, :, 0], [2, 5]).all())
        img[:, 778:1128] = 94
        self.assertFalse(local_map(img).passage.closed)
        img[:856] = 94
        img[:390] = (47, 50, 52)
        img[830:858, :] = 181
        self.assertFalse(local_map(img).passage.closed)

    def test_only_recent_direct_observations_are_carried(self):
        h = GroundHistory()
        gray = np.random.default_rng(18).integers(30, 130, (122, 320), dtype=np.uint8)
        seen = np.ones_like(gray, bool)
        risk = np.full_like(gray, 0.25, dtype="f")
        self.assertIsNone(h.update(1.0, gray, risk, seen))
        seen[:, 140:180] = False
        self.assertIsNone(h.update(1.0, gray, risk, seen))
        _, valid = h.update(1.22, gray, risk, seen)
        self.assertTrue(valid[72, 155])
        _, valid = h.update(1.43, gray, risk, seen)
        self.assertFalse(valid[72, 155])
        self.assertIsNone(h.update(2.4, gray, risk, seen))
        h.clear()
        self.assertIsNone(h.update(2.52, gray, risk, seen))

    def test_overlay_is_not_part_of_recognition(self):
        original = scene()
        shown = original.copy()
        shown[125:460, 1554:1902] = 20
        for x, c in [
            (1567, (89, 231, 194)),
            (1637, (255, 128, 100)),
            (1799, (255, 220, 98)),
        ]:
            shown[440:448, x : x + 8] = c
        self.assertFalse(overlay_rects(original))
        self.assertTrue(overlay_rects(shown))
        cam = Mock()
        cam.screenshot.return_value = (1.03, original)
        gv = GameView()
        clean, stamp = gv.read(cam, shown, 1.0)
        self.assertIs(clean, original)
        self.assertEqual(stamp, 1.03)
        cam.screenshot.assert_called_once_with(independent=True)
        cam.screenshot.return_value = (2.04, shown)
        fallback, stamp = gv.read(cam, shown, 2.0)
        self.assertFalse(fallback[125:460, 1554:1902].any())
        self.assertTrue(np.array_equal(fallback[:, 0:1480], original[:, 0:1480]))
        self.assertTrue(overlay_rects(shown))
        gv.read(cam, shown, 2.1)
        self.assertEqual(cam.screenshot.call_count, 2)

    def test_log_presence_and_absence(self):
        img = scene()
        img[756:791, :524] = (255, 217, 16)
        img[791:1076, :524] = 21
        self.assertTrue(overlay_rects(img))
        self.assertFalse(overlay_rects(scene()))
        controller = Mock()
        controller.screenshot.return_value = (1.2, None)
        masked, _ = GameView().read(controller, img, 1.0)
        self.assertTrue(local_map(masked).passage.closed)
        m = local_map(scene(), draw=True)
        self.assertTrue(np.all(m.state[0, [0, -1]] == 1))

    def test_closed_beats_even_high_road_scores(self):
        p = local_map(scene()).passage
        for sign, expected in [(-1, "a"), (1, "d"), (0, "s")]:
            nav = Navigator()
            for i in range(3):
                a = nav.tick(ROAD, 0.4 * i)
            self.assertTrue(a.sprint)
            f = replace(ROAD, passage=replace(p, escape=sign), stamp=1.2)
            self.assertEqual(nav.tick(f, 1.2).kind, "wait")
            self.assertEqual(nav.tick(f, 1.3).kind, "wait")
            move = nav.tick(replace(f, stamp=1.5), 1.5)
            self.assertEqual(move.key, expected)
            self.assertFalse(move.sprint)
            self.assertEqual(nav.tick(replace(f, stamp=2.2), 2.2).kind, "turn")
            self.assertNotEqual(nav.tick(ROAD, 2.6).kind, "move")

    def test_marker_stays_behind_obstruction(self):
        p = replace(local_map(scene()).passage, escape=1)
        nav = Navigator()
        actions = [nav.tick(field(p, 0.3 * i), 0.3 * i) for i in range(12)]
        self.assertEqual(actions[1].key, "d")
        self.assertFalse(any("w" in a.key or a.sprint for a in actions))
        self.assertTrue(any("s" in a.key for a in actions))
