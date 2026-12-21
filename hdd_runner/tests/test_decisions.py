"""不连接游戏的状态机回归。"""

import unittest
from dataclasses import replace

from ..navigation import Mission, Navigator, pick
from ..schema import Frame, Menu, Options, Target, Word, clean, title_key
from ..selection import Selector, locate

ROLE = Word("战斗委托", 872, 620)
ROW = Word("[作战] 一切的基石", 1120, 722, 0.97)
PICKED = replace(ROW, selected=True)
PAGE = Menu(street=True, next_btn=(1705, 1029), rows=(ROW,))
OK = replace(PAGE, rows=(PICKED,))
READY = Menu(deploy=(1730, 1025))
N = Options(mode="run", mission="一切的基石")
T = Target(961, 342, "距离", 0.96, 11.8)
BLANK = Frame(hud=True)
ROAD = replace(BLANK, targets=(T,))
MOB = replace(BLANK, contact="受击", bars=((735, 412),))
END = Frame(finish=(1700, 1026))


class MenuTests(unittest.TestCase):
    def test_config_defaults_to_auto_once(self):
        self.assertEqual(Options.from_config({}).mode, "auto")
        self.assertEqual(Options.from_config({}).batch, 1)
        for wrong in (
            {"mode": "other"},
            {"mode": "run"},
            {"mode": "select", "mission": "[作战]"},
            {"mode": "resume", "script": "../a"},
            {"limit": -1},
            {"dialogue": "false"},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                Options.from_config(wrong)

    def test_exact_match(self):
        self.assertEqual(title_key("【作战】真·拿命验收"), "真拿命验收")
        self.assertEqual(clean("ＨＤＤ"), "hdd")
        self.assertEqual(locate((ROW,), "[作战]一切的基石"), [ROW])
        self.assertFalse(locate((ROW,), "恶战一切的基石"))
        self.assertFalse(locate((ROW,), "基石"))
        self.assertFalse(locate((Word("真·拿命验收", 1, 2),), "拿命验收"))

    def test_chapter_to_deploy(self):
        s = Selector(replace(N, chapter="第二章间章"))
        base = Menu(street=True, chapter=Word("第二章", 1650, 54), combat=ROLE)
        self.assertEqual(s.tick(base).point, (1650, 54))
        item = Word("第二章间章", 1655, 287)
        self.assertEqual(s.tick(replace(base, choices=(item,))).point, item.point)
        self.assertEqual(s.tick(replace(base, chapter=item)).point, ROLE.point)
        self.assertEqual(s.tick(PAGE).point, ROW.point)
        self.assertEqual(s.tick(OK).kind, "wait")
        self.assertEqual(s.tick(OK).point, OK.next_btn)
        self.assertEqual(s.tick(READY).kind, "wait")
        self.assertEqual(s.tick(READY).point, READY.deploy)
        self.assertEqual(s.step, "entering")

    def test_unknown_screen_has_no_input(self):
        s = Selector(N)
        self.assertEqual({s.tick(Menu()).kind for _ in range(11)}, {"wait", "fail"})

    def test_list_cannot_verify_chapter(self):
        self.assertEqual(Selector(replace(N, chapter="第一章")).tick(OK).kind, "fail")

    def test_never_guess(self):
        other = replace(PICKED, text="[作战]一切的基石2", y=504)
        s = Selector(N)
        a = [s.tick(replace(OK, rows=(other,))) for _ in range(7)]
        self.assertEqual(a[-1].kind, "fail")
        self.assertTrue(all(o.kind in ("drag", "fail") for o in a))

    def test_failed_highlight(self):
        s = Selector(N)
        self.assertEqual(
            [s.tick(PAGE).kind for _ in range(4)], ["click"] * 3 + ["fail"]
        )

    def test_ambiguous_names(self):
        s = Selector(N)
        row = replace(ROW, text="【恶战】一切的基石", y=302)
        self.assertEqual(s.tick(replace(OK, rows=(row, PICKED))).kind, "fail")

    def test_legacy_select_keeps_title(self):
        opt = Options.from_config({"mode": "select", "mission": N.mission})
        self.assertEqual(opt.mode, "run")
        s = Selector(opt)
        self.assertEqual([s.tick(OK).kind for _ in range(2)], ["wait", "click"])
        self.assertEqual(s.chosen, ROW.text)

    def test_stop_on_dialog(self):
        s = Selector(N)
        s.tick(OK)
        s.tick(OK)
        self.assertEqual(s.tick(replace(READY, blocked="确认消耗")).kind, "fail")

    def test_scroll_then_match(self):
        s = Selector(N)
        wrong = replace(OK, rows=(replace(ROW, text="[作战]另一关"),))
        self.assertEqual(s.tick(wrong).kind, "drag")
        self.assertEqual(s.tick(PAGE).point, ROW.point)


class FieldTests(unittest.TestCase):
    def test_targets_and_steering(self):
        self.assertEqual(pick((T, replace(T, x=1440)), None), T)
        for x, sign in ((450, -1), (1320, 1)):
            n = Navigator()
            f = replace(ROAD, targets=(replace(T, x=x),))
            self.assertEqual(n.tick(f).kind, "wait")
            a = n.tick(f)
            self.assertEqual(a.kind, "turn")
            self.assertGreater(a.value * sign, 0)
            self.assertLessEqual(abs(a.value), 26)

    def test_stuck_recovers_and_stops(self):
        n = Navigator()
        history = []
        for _ in range(32):
            history.append(n.tick(ROAD))
            if history[-1].kind == "fail":
                break
        self.assertEqual(
            [a.key for a in history if a.key in ("a", "s", "d")],
            ["a", "a", "s", "d", "d"],
        )
        self.assertIn("fail", [a.kind for a in history])

    def test_stuck_without_metres(self):
        n = Navigator()
        f = replace(ROAD, changed=False, targets=(replace(T, metres=None),))
        self.assertIn("a", [n.tick(f).key for _ in range(8)])

    def test_shorter_walk_when_near(self):
        n = Navigator()
        n.tick(ROAD)
        a = n.tick(ROAD)
        self.assertEqual(a.kind, "move")
        self.assertLess(
            n.tick(replace(ROAD, targets=(replace(T, metres=2.3),))).value, a.value
        )

    def test_scan_is_bounded(self):
        n = Navigator()
        actions = [n.tick(BLANK, i * 0.5) for i in range(90)]
        self.assertGreater(sum(a.kind == "turn" for a in actions), 12)
        self.assertFalse(any(a.kind == "fail" for a in actions))
        self.assertEqual(n.tick(BLANK, 45).kind, "fail")

    def test_two_waves_and_end(self):
        p = Mission(N)
        path = [
            (0, BLANK, "wait"),
            (0.1, ROAD, "wait"),
            (0.3, ROAD, "move"),
            (1, MOB, "fight"),
            (1.6, ROAD, "fight"),
            (2.1, ROAD, "fight"),
            (3.2, ROAD, "stop"),
            (3.4, ROAD, "wait"),
            (3.7, ROAD, "move"),
            (4, MOB, "fight"),
            (5, END, "stop"),
            (5.5, END, "click"),
            (6.5, Frame(returned="HDD"), "wait"),
            (7.0, Frame(returned="HDD"), "done"),
        ]
        for t, f, k in path:
            self.assertEqual(p.tick(f, t).kind, k, msg=f"t={t}")
        self.assertEqual(p.waves, 2)

    def test_simultaneous_enemy_has_priority(self):
        p = Mission(N)
        p.tick(BLANK, 0)
        self.assertEqual(
            p.tick(replace(MOB, targets=ROAD.targets, interact=True), 1).kind, "fight"
        )

    def test_hud_does_not_mean_enemy(self):
        p = Mission(N)
        self.assertTrue(all(p.tick(BLANK, t).kind != "fight" for t in range(5)))

    def test_interact_not_spammed(self):
        p = Mission(N)
        p.tick(BLANK, 0)
        f = replace(BLANK, interact=True)
        self.assertEqual(p.tick(f, 1).kind, "use")
        self.assertEqual(p.tick(f, 1.5).kind, "wait")
        self.assertEqual([p.tick(f, t).kind for t in (2, 3, 4, 5)][-1], "fail")

    def test_dialogue_and_pause(self):
        p = Mission(N)
        p.tick(BLANK, 0)
        p.tick(BLANK, 0.3)
        self.assertEqual(p.tick(Frame(talk=(802, 910)), 1).kind, "click")
        p.paused()
        self.assertEqual(p.tick(MOB, 2).kind, "wait")
        self.assertEqual(p.tick(MOB, 3).kind, "fight")

    def test_finish_requires_live_and_two_frames(self):
        p = Mission(N)
        for i in range(3):
            self.assertEqual(p.tick(END, i).kind, "wait")
        p.tick(BLANK, 3)
        p.tick(BLANK, 4)
        self.assertEqual(p.tick(END, 5).kind, "wait")
        self.assertEqual(p.tick(Frame(), 6).kind, "wait")
        self.assertEqual(p.tick(END, 7).kind, "wait")
        self.assertEqual(p.tick(END, 8).point, END.finish)

    def test_old_config_cannot_disable_final_click(self):
        p = Mission(Options.from_config({"mode": "resume", "finish_click": False}))
        p.tick(BLANK, 0)
        p.tick(BLANK, 1)
        p.tick(END, 2)
        self.assertEqual(p.tick(END, 3).point, END.finish)
        self.assertEqual(p.tick(END, 3.5).kind, "wait")
        self.assertEqual(p.tick(Frame(), 4).kind, "wait")
        self.assertEqual(p.tick(Frame(returned="街区"), 4.5).kind, "wait")
        self.assertEqual(p.tick(Frame(returned="街区"), 5).kind, "done")

    def test_failure_dominates_finish(self):
        self.assertEqual(Mission(N).tick(replace(END, failed="失败"), 3).kind, "fail")

    def test_unknown_and_time_limit(self):
        p = Mission(N)
        self.assertEqual(p.tick(Frame(), 0).kind, "wait")
        self.assertEqual(p.tick(Frame(), 77).kind, "fail")
        self.assertEqual(Mission(N).tick(ROAD, 601).kind, "fail")

    def test_activator(self):
        n = Navigator()
        f = replace(BLANK, activate=True)
        self.assertEqual([n.tick(f).kind for _ in range(3)][-1], "attack")

    def test_blocked_dialogue(self):
        p = Mission(replace(N, dialogue=False))
        p.tick(BLANK, 0)
        p.tick(BLANK, 1)
        self.assertEqual(p.tick(Frame(talk=(700, 900)), 2).kind, "fail")
