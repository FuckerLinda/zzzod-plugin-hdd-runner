"""丢失目标后的时限、镜头方向、弱信号与战斗切换。所有输入均为离线读数。"""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from ..journal import Journal
from ..navigation import Mission, Navigator
from ..schema import Frame, Options, Target
from ..signals import direction_markers
from ..vision import bar_groups

BLANK = Frame(hud=True)
CUE = replace(BLANK, indicators=((740, 815),))
FAINT = replace(BLANK, short_bars=((565, 355),))
ROAD = replace(BLANK, targets=(Target(960, 440, "距离", 0.97, 15.0),))


class SearchTests(unittest.TestCase):
    def test_config_default_and_limits(self):
        self.assertEqual(Options.from_config({}).search_seconds, 45)
        for t in (15, 55, 120):
            self.assertEqual(
                Options.from_config({"search_seconds": t}).search_seconds, t
            )
        for bad in (True, 12, 121, "45"):
            with self.assertRaises(ValueError):
                Options.from_config({"search_seconds": bad})

    def test_second_sweep_smaller_opposite_with_pause(self):
        n = Navigator(first_step=False)
        seq = [n.tick(BLANK, i * 0.4) for i in range(22)]
        turns = [a.value for a in seq if a.kind == "turn"]
        self.assertEqual(turns[:12], [30] * 12)
        self.assertEqual(turns[12:14], [-10, -20])
        self.assertEqual(seq[15].kind, "wait")
        self.assertFalse(any(a.kind in ("move", "fail", "fight") for a in seq))

    def test_time_limit_independent_of_capture_rate(self):
        for dt in (0.05, 0.3, 1.3, 2.5):
            n = Navigator(35)
            t = 0
            while t < 35:
                self.assertNotEqual(n.tick(BLANK, t).kind, "fail")
                t += dt
            self.assertEqual(n.tick(BLANK, 35).kind, "fail")

    def test_late_target_resets_clock_only_once_stable(self):
        n = Navigator(15)
        n.tick(BLANK, 100)
        self.assertEqual(n.tick(ROAD, 114).kind, "wait")
        self.assertEqual(n.search.start, 100)
        self.assertEqual(n.tick(ROAD, 114.5).kind, "move")
        self.assertIsNone(n.search.start)
        self.assertEqual(n.tick(BLANK, 116).kind, "wait")
        self.assertEqual(n.search.start, 116)

    def test_single_target_or_indicator_does_not_extend_deadline(self):
        n = Navigator(15)
        n.tick(BLANK, 0)
        n.tick(ROAD, 14)
        n.tick(CUE, 14.7)
        self.assertEqual(n.tick(CUE, 15).kind, "fail")

    def test_single_cue_does_not_steer(self):
        n = Navigator()
        self.assertEqual(n.tick(CUE, 0).kind, "wait")
        n.tick(BLANK, 0.3)
        self.assertEqual(n.search.guided, 0)

    def test_duplicate_stamp_not_two_observations(self):
        n = Navigator()
        cue = replace(CUE, stamp=10.0)
        n.tick(cue, 0)
        self.assertEqual(n.tick(cue, 0.3).kind, "wait")
        self.assertEqual(n.search.guided, 0)

    def test_hints_on_both_sides(self):
        for x, sign in [(725, -1), (1150, 1)]:
            n = Navigator()
            n.tick(replace(CUE, indicators=((x, 803),)), 0)
            a = n.tick(replace(CUE, indicators=((x + 11, 825),)), 0.3)
            self.assertEqual(a.kind, "turn")
            self.assertGreater(a.value * sign, 0)
            self.assertEqual(n.tick(BLANK, 0.75).kind, "wait")

    def test_stale_direction_samples_allow_normal_scan(self):
        n = Navigator(first_step=False)
        for i in range(8):
            n.tick(replace(CUE, stamp=4.0 * i), 4.0 * i)
        self.assertEqual(n.search.guided, 0)
        self.assertGreater(n.search.turns, 0)

    def test_slow_first_capture_still_rechecks_short_bar(self):
        m = Mission(Options())
        for i in range(6):
            m.tick(BLANK, 0.4 * i)
        for t in (2.4, 4.5, 4.9):
            self.assertEqual(m.tick(replace(FAINT, stamp=t), t).kind, "wait")
        self.assertEqual(m.tick(replace(FAINT, stamp=5.3), 5.3).kind, "fight")

    def test_persistent_cue_is_bounded_and_never_attacks(self):
        m = Mission(Options(search_seconds=15))
        path = [m.tick(CUE, i * 0.25) for i in range(62)]
        self.assertEqual(m.waves, 0)
        self.assertEqual(path[-1].kind, "fail")
        self.assertLessEqual(m.nav.search.guided, 3)
        self.assertFalse(any(a.kind in ("fight", "attack", "move") for a in path))

    def test_route_takes_priority_over_cue(self):
        n = Navigator()
        f = replace(ROAD, indicators=CUE.indicators)
        n.tick(f, 0)
        self.assertTrue(n.tick(f, 0.4).continuous)
        self.assertEqual(n.search.guided, 0)

    def test_search_survives_the_old_cutoff_and_late_enemy(self):
        m = Mission(Options())
        for i in range(26):
            self.assertNotEqual(m.tick(BLANK, i * 0.55).kind, "fail")
        self.assertGreater(m.nav.scans, 12)
        self.assertEqual(m.tick(FAINT, 14.9).kind, "wait")
        self.assertEqual(
            m.tick(replace(FAINT, short_bars=((541, 367),)), 15.2).kind, "wait"
        )
        self.assertEqual(m.tick(FAINT, 15.5).kind, "fight")
        self.assertIn("残血", m.fight_reason)

    def test_after_wave_no_blind_first_step(self):
        m = Mission(Options())
        m.tick(BLANK, 0)
        m.tick(replace(BLANK, contact="受击"), 0.2)
        self.assertEqual(m.tick(replace(BLANK, advance=True), 1).kind, "stop")
        seq = [m.tick(BLANK, 1.3 + i * 0.4).kind for i in range(8)]
        self.assertIn("turn", seq)
        self.assertNotIn("move", seq)

    def test_unstable_short_bars_do_not_start_battle(self):
        m = Mission(Options())
        for i in range(40):
            r = replace(FAINT, short_bars=((420 + 600 * (i % 2), 444),))
            self.assertNotEqual(m.tick(r, i * 0.35).kind, "fight")
        self.assertTrue(m.nav.scans)

    def test_one_faint_frame_does_not_cancel_movement(self):
        m = Mission(Options())
        for i in range(3):
            m.tick(ROAD, i * 0.3)
        a = m.tick(replace(ROAD, short_bars=FAINT.short_bars), 1.0)
        self.assertTrue(a.continuous)
        self.assertFalse(m.fighting)

    def test_roundtrip_and_periodic_evidence(self):
        f = replace(CUE, short_bars=FAINT.short_bars)
        self.assertEqual(Frame.unpack(json.loads(json.dumps(asdict(f)))), f)
        n = Navigator()
        with tempfile.TemporaryDirectory() as tmp:
            j = Journal(Path(tmp), Options(), 0)
            img = np.zeros((64, 64, 3), np.uint8)
            for i in range(10):
                a = n.tick(BLANK, i * 0.5)
                j.add("field", i * 0.5, BLANK, a, img, search=n.search.status(i * 0.5))
            rows = [json.loads(line) for line in j.log.read_text().splitlines()][1:]
            self.assertGreaterEqual(sum("image" in r for r in rows), 3)
            self.assertGreater(rows[-1]["search"]["turns"], 0)


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((1080, 1920, 3), [84, 121, 138], np.uint8)

    def test_low_hp_without_numbers_or_specific_icon(self):
        for x, y, h in [(146, 521, 10), (710, 338, 17), (1720, 590, 22)]:
            gray = self.img[y - 4 : y + h + 4, x - 3 : x + 6 * h]
            gray[:] = 4
            self.img[y : y + h, x : x + h] = [70, 232, 96]
            self.img[y : y + round(0.4 * h), x + h : x + 6 * h] = [75, 75, 75]
            self.img[y + round(0.6 * h) : y + h, x + h : x + 6 * h] = [72, 72, 72]
        self.assertEqual(len(bar_groups(self.img)[1]), 3)

    def test_translucent_bar(self):
        self.img[500:514, 680:763] = [70, 98, 112]
        self.img[500:514, 680:691] = [95, 159, 104]
        self.img[508:512, 698:710] = [115, 144, 119]
        self.assertEqual(bar_groups(self.img)[1], ((685, 507),))

    def test_small_green_features_without_track(self):
        for x in range(260, 1480, 140):
            self.img[519:534, x : x + 14] = [43, 227, 72]
        self.assertEqual(bar_groups(self.img), ((), ()))

    def quad(self, vertices, inner=(91, 108, 127)):
        v = np.array(vertices, dtype=np.float32)
        center = np.array((887, 759))
        cv2.fillConvexPoly(self.img, (center + 1.55 * v).astype(np.int32), (14, 22, 34))
        cv2.fillConvexPoly(self.img, (center + v).astype(np.int32), inner)

    def test_different_quadrilaterals_without_red_annotation(self):
        for shape in (
            ((0, -14), (16, 0), (0, 14), (-16, 0)),
            ((-7, -10), (18, -9), (12, 12), (-17, 8)),
            ((-12, -8), (8, -14), (18, 8), (-6, 16)),
        ):
            self.img[:] = [84, 121, 138]
            self.quad(shape)
            points = direction_markers(self.img)
            self.assertEqual(len(points), 1, shape)
            self.assertLess(abs(points[0][0] - 887), 8)

    def test_coloured_diamond_and_solid_patch_ignored(self):
        self.img[641:668, 789:822] = [120, 120, 120]
        self.quad(((0, -14), (16, 0), (0, 14), (-16, 0)), (210, 141, 10))
        self.assertFalse(direction_markers(self.img))
