"""自动选关与批量流程的离线回归。只用读数或合成色块，不包含玩家截图。"""

import unittest
from dataclasses import replace

import cv2
import numpy as np

from ..plan import Plan
from ..schema import Frame, Menu, Options, Word
from ..selection import Selector, eligible
from ..vision import badge_states, highlighted

OPT = Options(mode="auto", batch=2)
WORLD = Menu(world=True)
ONE = Word("[作战]力士从无退路!", 1136, 230, 0.95, True, 91, "灰灰灰")
TWO = Word("[作战]实力演技派", 1115, 353, 0.99, False, 0, "灰灰灰")
OTHER = Word("[拉力]清道夫行动第一阶段", 1176, 477, 0.99, False, 0, "亮亮亮", "全搜集")
PAGE = Menu(street=True, rows=(ONE, TWO, OTHER), next_btn=(1704, 1027), back=(115, 52))
FULL = replace(PAGE, rows=(OTHER,))
READY = Menu(deploy=(1700, 1028))
HOME = Menu(
    street=True, chapter=Word("第一章", 1620, 55), combat=Word("战斗委托", 900, 418)
)
END = Frame(finish=(1650, 1023))
RETURN = Frame(returned="HDD")
HUD = Frame(hud=True)


class AutoTests(unittest.TestCase):
    def test_all_supported_selection_colors_and_text(self):
        a = np.zeros((1080, 1920, 3), np.uint8)
        for c in [(0, 181, 234), (241, 43, 0), (255, 15, 161)]:
            a[206:255, 990:1450] = c
            a[329:377, 990:1072] = c
            self.assertTrue(highlighted(a, 230))
            self.assertFalse(highlighted(a, 353))

    def test_badges_require_three_circles(self):
        a = np.zeros((1080, 1920, 3), np.uint8)
        self.assertEqual(badge_states(a, 231), "???")
        for x in (1656, 1722, 1788):
            cv2.circle(a, (x, 231), 26, (76, 76, 76), -1)
            cv2.circle(a, (x, 231), 20, (0, 0, 0), 2)
            cv2.line(a, (x - 20, 231), (x + 20, 231), (0, 0, 0), 5)
            cv2.line(a, (x, 211), (x, 251), (0, 0, 0), 5)
        self.assertEqual(badge_states(a, 231), "灰灰灰")
        cv2.circle(a, (1656, 231), 25, (236, 55, 158), -1)
        self.assertTrue(badge_states(a, 231).startswith("亮"))

    def test_conflicting_signals_skip(self):
        for change in [
            dict(label="全搜集"),
            dict(label="未解锁"),
            dict(badges="灰灰亮"),
            dict(badges="灰?灰"),
            dict(badges="亮亮亮", label="未完成"),
            dict(score=0.7),
            dict(text="[探索]其他任务"),
            dict(label="不明"),
        ]:
            self.assertFalse(eligible(replace(ONE, **change)))

    def test_explicit_status_allowed(self):
        self.assertTrue(eligible(replace(ONE, badges="???", label="未完成")))

    def test_world_travel_only_after_confirmation(self):
        p = Plan(OPT)
        frames = [
            WORLD,
            Menu(),
            WORLD,
            WORLD,
            WORLD,
            WORLD,
            HOME,
            PAGE,
            PAGE,
            READY,
            READY,
        ]
        self.assertEqual(
            [p.tick(m, i).kind for i, m in enumerate(frames)],
            [
                "wait",
                "wait",
                "wait",
                "transport",
                "wait",
                "use",
                "click",
                "wait",
                "click",
                "wait",
                "click",
            ],
        )
        self.assertIsNotNone(p.mission)

    def test_interactions_bounded(self):
        p = Plan(OPT)
        acts = [p.tick(WORLD, i).kind for i in range(7)]
        self.assertEqual(acts.count("transport"), 1)
        self.assertEqual(acts.count("use"), 3)
        self.assertEqual(acts[-1], "fail")

    def test_no_unexpected_travel(self):
        p = Plan(OPT)
        p.tick(HOME, 0)
        self.assertTrue(all(p.tick(WORLD, i).kind == "wait" for i in range(4)))

    def test_legacy_seek_becomes_auto(self):
        p = Plan(Options.from_config({"mode": "seek", "mission": OTHER.text}))
        self.assertEqual(p.tick(PAGE, 0).kind, "wait")
        self.assertEqual(p.tick(PAGE, 1).point, PAGE.next_btn)
        self.assertEqual(p.selector.chosen, ONE.text)

    def test_missed_click(self):
        s = Selector(OPT, exclude=("作战力士从无退路",))
        acts = [s.tick(PAGE) for _ in range(4)]
        self.assertEqual(acts[0].point, TWO.point)
        self.assertIn(ONE.text, acts[-1].note)
        self.assertEqual(acts[-1].kind, "fail")

    def test_unreliable_recheck(self):
        s = Selector(OPT)
        s.tick(PAGE)
        m = replace(PAGE, rows=(replace(ONE, badges="亮灰灰"), TWO))
        self.assertEqual([s.tick(m).kind for _ in range(3)], ["wait", "wait", "fail"])

    def test_duplicate_rejected(self):
        s = Selector(OPT)
        self.assertEqual(s.tick(replace(PAGE, rows=(ONE, ONE))).kind, "fail")

    def test_batch_of_two(self):
        p = Plan(OPT)
        for i, m in enumerate([PAGE, PAGE, READY, READY, HUD, HUD, END]):
            p.tick(m, i)
        self.assertEqual(p.tick(END, 7).point, END.finish)
        self.assertEqual(p.tick(Frame(), 8).kind, "wait")
        self.assertEqual(p.tick(RETURN, 8.3).kind, "wait")
        self.assertEqual(len(p.completed), 0)
        self.assertEqual(p.tick(RETURN, 8.8).kind, "wait")
        self.assertEqual(len(p.completed), 1)
        self.assertEqual(p.tick(PAGE, 9).point, TWO.point)
        page2 = replace(
            PAGE,
            rows=(replace(ONE, selected=False), replace(TWO, selected=True), OTHER),
        )
        for i, m in enumerate([page2, page2, READY, READY, HUD, HUD, END], start=10):
            p.tick(m, i)
        self.assertEqual(p.tick(END, 17).point, END.finish)
        self.assertEqual(p.tick(RETURN, 18).kind, "wait")
        self.assertEqual(p.tick(RETURN, 19).kind, "done")
        self.assertEqual(len(p.completed), 2)

    def test_scan_empty_single(self):
        s = Selector(replace(OPT, other_chapters=False))
        acts = [s.tick(FULL) for _ in range(4)]
        self.assertEqual(acts[-1].kind, "done")
        self.assertNotIn("click", [a.kind for a in acts])

    def test_cross_chapter(self):
        s = Selector(OPT)
        for _ in range(4):
            a = s.tick(FULL)
        self.assertEqual(a.point, FULL.back)
        self.assertEqual(s.tick(HOME).point, HOME.chapter.point)
        item = Word("第二章", 1610, 236)
        self.assertEqual(
            s.tick(replace(HOME, choices=(Word("第一章", 1610, 131), item))).point,
            item.point,
        )
        self.assertEqual(s.tick(HOME).kind, "wait")
        self.assertEqual(
            s.tick(replace(HOME, chapter=replace(item, y=54))).point, HOME.combat.point
        )
        self.assertEqual(s.tick(PAGE).kind, "wait")
        self.assertEqual(s.tick(PAGE).point, PAGE.next_btn)

    def test_back_missing_stops(self):
        s = Selector(OPT)
        for _ in range(4):
            a = s.tick(replace(FULL, back=None))
        self.assertEqual(a.kind, "fail")

    def test_bounded_chapter_scroll(self):
        s = Selector(OPT)
        for _ in range(4):
            s.tick(FULL)
        s.tick(HOME)
        m = replace(HOME, choices=(Word("第一章", 1610, 131),))
        for _ in range(5):
            a = s.tick(m)
        self.assertEqual(a.kind, "done")

    def test_fail_no_continuation(self):
        p = Plan(OPT)
        for i, m in enumerate([PAGE, PAGE, READY, READY, HUD, HUD]):
            p.tick(m, i)
        self.assertEqual(p.tick(Frame(failed="失败"), 7).kind, "fail")
        self.assertEqual(len(p.completed), 0)

    def test_limit(self):
        with self.assertRaises(ValueError):
            Options.from_config({"mode": "auto", "batch": 12})
