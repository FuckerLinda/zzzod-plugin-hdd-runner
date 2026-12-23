"""只构造几何纹理，不打包游戏画面。"""

import unittest

import cv2
import numpy as np

from ..motion import ApproachTracker


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(45)
        cls.bg = cv2.GaussianBlur(
            rng.integers(28, 135, (360, 640), np.uint8), (5, 5), 0
        )
        cls.patch = rng.integers(65, 220, (49, 27), np.uint8)

    def frame(self, x=145, y=149, w=27, h=49):
        img = self.bg.copy()
        img[y : y + h, x : x + w] = self.patch[:h, :w]
        return cv2.cvtColor(cv2.resize(img, (1920, 1080)), cv2.COLOR_GRAY2RGB)

    def series(self, frames):
        t = ApproachTracker()
        hits = [t.sample(im, 0.25 * i) for i, im in enumerate(frames)]
        self.assertEqual(hits[:2], [None, None])
        return hits[-1]

    def test_approach_from_left_and_right(self):
        for x, dx in [(145, 6), (486, -6)]:
            hit = self.series(self.frame(x + dx * i, 150 + 3 * i) for i in range(3))
            self.assertIsNotNone(hit)
            self.assertLess(abs(hit[0] - 3 * (x + dx * 2 + 13)), 42)
            self.assertTrue(440 < hit[1] < 636)

    def test_idle_receding_reversing_and_different_objects(self):
        for xs in [(145, 145, 145), (145, 139, 133), (145, 151, 145), (145, 151, 500)]:
            self.assertIsNone(self.series(self.frame(x) for x in xs))

    def test_overlay_player_and_particles(self):
        for x, y in [(306, 149), (240, 202), (95, 40), (46, 252), (527, 95)]:
            self.assertIsNone(
                self.series(self.frame(x + i * 6, y + i * 2) for i in range(3))
            )
        self.assertIsNone(
            self.series(self.frame(160 + i * 6, 155, 5, 6) for i in range(3))
        )

    def test_pan_and_flash(self):
        f = self.frame()
        self.assertIsNone(self.series(np.roll(f, i * 21, axis=1) for i in range(3)))
        self.assertIsNone(self.series(cv2.add(f, (30 * i,) * 3) for i in range(3)))

    def test_stale_frames_and_reset(self):
        for mode in ("stale", "late", "reset"):
            t = ApproachTracker()
            t.sample(self.frame(145), 10.0)
            t.sample(self.frame(151), 10.3)
            if mode == "reset":
                t.clear()
            self.assertIsNone(
                t.sample(
                    self.frame(157), {"stale": 10.3, "late": 13.1, "reset": 10.6}[mode]
                )
            )
