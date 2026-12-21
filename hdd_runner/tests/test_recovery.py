"""可脱离宿主运行的前台流程回归。"""

import unittest
from dataclasses import replace
from unittest.mock import MagicMock

from ..controls import Controls
from ..navigation import Mission
from ..plan import Plan
from ..schema import MODES, Action, Frame, Menu, Options, Word

PROMPT = Frame(briefing=(978, 664))
SUCCESS = Frame(victory=True, finish=(1700, 1028))
LIST = Frame(returned="HDD")
TOWN = Frame(returned="街区")
HOME = Menu(
    street=True, chapter=Word("第一章", 1600, 50), combat=Word("战斗委托", 900, 500)
)
LIST_MENU = Menu(
    street=True,
    rows=(Word("[作战]委托甲", 1100, 230, selected=True, badges="灰灰灰"),),
    next_btn=(1700, 1028),
    back=(116, 51),
)


class StartupTests(unittest.TestCase):
    def test_only_three_modes(self):
        self.assertEqual(
            list(MODES.values()),
            ["从 HDD 自动执行一项委托", "接管已进入的战斗副本", "自动找未完成并出战"],
        )
        for key in ("inspect", "seek"):
            self.assertEqual(Options.from_config({"mode": key}).mode, "auto")

    def test_layers_to_travel(self):
        p = Plan(Options())
        close = Menu(dismiss=(1368, 227))
        back = Menu(back=(116, 51))
        world = Menu(world=True)
        path = [close, close, back, back, Menu(), world, world, world, world, HOME]
        acts = [p.tick(m, i) for i, m in enumerate(path)]
        self.assertEqual(
            [a.kind for a in acts],
            [
                "wait",
                "click",
                "wait",
                "click",
                "wait",
                "wait",
                "transport",
                "wait",
                "use",
                "click",
            ],
        )
        self.assertEqual(
            [a.point for a in acts if a.kind == "click"],
            [close.dismiss, back.back, HOME.combat.point],
        )

    def test_warehouse_street_text_is_not_world(self):
        p = Plan(Options())
        m = Menu(street=True, home=(305, 53))
        self.assertEqual(p.tick(m, 0).kind, "wait")
        self.assertEqual(p.tick(m, 1).point, m.home)
        self.assertFalse(p.transported)

    def test_wrong_list_goes_back(self):
        other = replace(LIST_MENU, rows=(Word("[探索]回家", 1100, 230),))
        p = Plan(Options())
        self.assertEqual(p.tick(other, 0).kind, "wait")
        self.assertEqual(p.tick(other, 1).point, other.back)
        self.assertEqual(p.tick(HOME, 2).point, HOME.combat.point)

    def test_chapter_is_rechecked_via_home(self):
        p = Plan(Options(chapter="第二章"))
        self.assertEqual(p.tick(LIST_MENU, 0).kind, "wait")
        self.assertEqual(p.tick(LIST_MENU, 1).point, LIST_MENU.back)
        self.assertEqual(p.tick(HOME, 2).point, HOME.chapter.point)
        self.assertTrue(p.selector.opened)

    def test_success_already_open_on_start(self):
        m = Menu(victory=True, finish=SUCCESS.finish)
        p = Plan(Options())
        self.assertEqual(p.tick(m, 0).kind, "wait")
        self.assertEqual(p.tick(m, 1).point, SUCCESS.finish)
        self.assertEqual(p.tick(LIST_MENU, 2).kind, "wait")
        self.assertEqual(p.tick(LIST_MENU, 3).point, LIST_MENU.next_btn)
        self.assertFalse(p.completed)

    def test_pause_and_transitions_cancel_old_click(self):
        p = Plan(Options())
        m = Menu(back=(116, 51))
        p.tick(m, 0)
        p.paused()
        self.assertEqual(p.tick(m, 1).kind, "wait")
        self.assertEqual(p.tick(Menu(dismiss=(1031, 612)), 2).kind, "wait")
        self.assertEqual(p.tick(HOME, 3).point, HOME.combat.point)

    def test_escape_only_bounded(self):
        p = Plan(Options())
        seq = [p.tick(Menu(escape=True), i).kind for i in range(12)]
        self.assertEqual(seq[:3], ["wait", "wait", "escape"])
        self.assertEqual(seq.count("escape"), 3)
        self.assertEqual(seq[-1], "fail")

    def test_loading_never_gets_clicks(self):
        p = Plan(Options())
        self.assertEqual(
            [p.tick(Menu(), t).kind for t in (0, 10, 25, 61)], ["wait"] * 3 + ["fail"]
        )

    def test_repeated_click_gets_fallback(self):
        p = Plan(Options())
        acts = [p.tick(Menu(back=(116, 51)), i) for i in range(6)]
        self.assertEqual(acts[-1].kind, "escape")

    def test_blocked_overrides_navigation(self):
        p = Plan(Options())
        self.assertEqual(
            p.tick(
                Menu(victory=True, finish=(1700, 1028), blocked="需要人工确认"), 1
            ).kind,
            "fail",
        )

    def test_start_on_briefing_only_completes_existing_stage(self):
        p = Plan(Options(batch=4))
        path = [Menu(briefing=PROMPT.briefing), PROMPT, SUCCESS, SUCCESS, LIST, LIST]
        acts = [p.tick(f, i) for i, f in enumerate(path)]
        self.assertEqual(
            [a.kind for a in acts], ["wait", "click", "wait", "click", "wait", "done"]
        )
        self.assertFalse(p.completed)
        self.assertFalse(p.transported)


class PopupTests(unittest.TestCase):
    def test_before_hud_all_modes_dialogue_off(self):
        for mode in MODES:
            p = Mission(Options(mode=mode, dialogue=False))
            self.assertEqual(p.tick(PROMPT, 0).kind, "wait")
            self.assertEqual(p.tick(PROMPT, 1).point, PROMPT.briefing)
            self.assertFalse(p.seen)
            self.assertEqual(p.tick(Frame(hud=True), 2).kind, "wait")
            self.assertEqual(p.tick(Frame(hud=True, contact="受击"), 3).kind, "fight")

    def test_battle_stop_before_popup(self):
        p = Mission(Options())
        p.tick(Frame(hud=True), 0)
        p.tick(Frame(hud=True, contact="受击"), 1)
        self.assertEqual(p.tick(PROMPT, 2).kind, "stop")
        self.assertEqual(p.tick(PROMPT, 3).point, PROMPT.briefing)

    def test_popup_stale_position(self):
        p = Mission(Options())
        p.tick(PROMPT, 0)
        self.assertEqual(p.tick(Frame(briefing=(970, 730)), 1).kind, "wait")
        p.paused()
        self.assertEqual(p.tick(PROMPT, 2).kind, "wait")
        self.assertEqual(p.tick(PROMPT, 3).kind, "click")

    def test_popup_with_risk(self):
        p = Mission(Options())
        p.tick(PROMPT, 0)
        self.assertEqual(p.tick(replace(PROMPT, blocked="确认购买"), 1).kind, "fail")

    def test_stuck_buttons_retry_slowly_then_stop(self):
        for f in [PROMPT, SUCCESS]:
            p = Mission(Options(mode="resume"))
            actions = [p.tick(f, i) for i in range(10)]
            self.assertEqual(
                [a.kind for a in actions], ["wait", "click"] * 4 + ["wait", "fail"]
            )
            self.assertTrue(all(a.wait >= 1 for a in actions if a.kind == "click"))
            self.assertEqual(actions[7].key, "alt")

    def test_resume_at_result_and_ocr_dropout(self):
        p = Mission(Options(mode="resume"))
        path = [
            SUCCESS,
            SUCCESS,
            Frame(),
            Frame(),
            LIST,
            Frame(victory=True),
            SUCCESS,
            SUCCESS,
            TOWN,
            LIST,
            LIST,
        ]
        actions = [p.tick(f, i) for i, f in enumerate(path)]
        self.assertEqual(
            [a.kind for a in actions],
            [
                "wait",
                "click",
                "wait",
                "wait",
                "wait",
                "wait",
                "wait",
                "click",
                "wait",
                "wait",
                "done",
            ],
        )

    def test_no_false_success_in_loading_or_dialogue(self):
        p = Mission(Options())
        p.tick(SUCCESS, 0)
        p.tick(SUCCESS, 1)
        for t in (2, 3, 5, 14, 28, 49, 60):
            self.assertEqual(p.tick(Frame(talk=(930, 910)), t).kind, "wait")
        self.assertEqual(p.tick(Frame(), 61).kind, "fail")

    def test_reward_during_exit(self):
        p = Mission(Options())
        reward = Frame(reward=(978, 730))
        path = [SUCCESS, SUCCESS, LIST, reward, reward, LIST, LIST]
        actions = [p.tick(f, i) for i, f in enumerate(path)]
        self.assertEqual(actions[4].point, reward.reward)
        self.assertEqual([a.kind for a in actions[5:]], ["wait", "done"])

    def test_pause_during_exit(self):
        p = Mission(Options())
        p.tick(SUCCESS, 0)
        p.tick(SUCCESS, 1)
        p.tick(LIST, 2)
        p.paused()
        self.assertEqual(p.tick(LIST, 3).kind, "wait")
        self.assertEqual(p.tick(LIST, 4).kind, "done")

    def test_failed_during_exit(self):
        p = Mission(Options())
        p.tick(SUCCESS, 0)
        p.tick(SUCCESS, 1)
        self.assertEqual(p.tick(replace(SUCCESS, failed="挑战失败"), 2).kind, "fail")

    def test_esc_key_while_active(self):
        ctx = MagicMock()
        ctx.controller.background_mode = False
        io = Controls(ctx)
        io.apply(Action("escape", "返回"), None, 0, io.epoch)
        ctx.controller.btn_press.assert_called_once_with("esc", press_time=0.10)
        ctx.controller.game_win.is_win_active = False
        with self.assertRaises(RuntimeError):
            io.apply(Action("escape", "返回"), None, 0, io.epoch)
        self.assertEqual(ctx.controller.btn_press.call_count, 1)
