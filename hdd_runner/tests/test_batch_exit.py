"""连打和限时退出。只用离线时间及读数。"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import unittest

from ..navigation import Mission
from ..plan import Plan
from ..replay import replay
from ..retreat import Retreat
from ..schema import Frame, Menu, Options, clean
from .test_auto import PAGE, ONE, TWO, READY, RETURN, WORLD, HOME, HUD

LOOT = Frame(loot=(960, 846))
WIN = Frame(victory=True, finish=(1700, 1028))
PAUSE = Frame(exit_battle=(1725, 1028))
CONFIRM = Frame(exit_confirm=(1129, 627))
BLACK = Frame(loading=True)


def deployed(**kw):
    p = Plan(Options(**kw))
    for i, m in enumerate([PAGE, PAGE, READY, READY, HUD, HUD]):
        p.tick(m, i)
    assert p.mission and p.mission.seen
    return p


def stalled(**kw):
    p = deployed(search_seconds=15, **kw)
    assert p.tick(HUD, 20).kind == "stop"
    assert p.retreat
    return p


class BatchExitTests(unittest.TestCase):
    def test_closed_dialogue_does_not_block_loot(self):
        for mode in ("auto", "resume", "run"):
            m = Mission(Options(mode=mode, dialogue=False))
            self.assertEqual(m.tick(LOOT, 0).kind, "wait")
            self.assertEqual(m.tick(LOOT, 1).point, LOOT.loot)
            self.assertEqual(m.dialog_steps, 0)
            self.assertEqual(m.tick(HUD, 2).kind, "wait")
            m.tick(HUD, 3)
            self.assertEqual(m.loot.attempts, 0)
            self.assertEqual(m.tick(LOOT, 4).kind, "wait")
            self.assertEqual(m.tick(LOOT, 5).point, LOOT.loot)

    def test_stop_fight_before_loot(self):
        p = deployed()
        self.assertEqual(p.tick(Frame(hud=True, contact="受击"), 6).kind, "fight")
        self.assertEqual(p.tick(LOOT, 7).kind, "stop")
        self.assertEqual(p.tick(LOOT, 8).kind, "wait")
        p.paused()
        self.assertEqual(p.tick(LOOT, 9).kind, "wait")
        self.assertEqual(p.tick(LOOT, 10).point, LOOT.loot)

    def test_repeated_loot_cannot_be_treated_as_dialogue(self):
        p = deployed()
        a = [p.tick(replace(LOOT, talk=(700, 920)), t) for t in range(6, 16)]
        self.assertEqual([x.point for x in a if x.kind == "click"], [LOOT.loot] * 4)
        self.assertEqual(a[-1].kind, "stop")
        self.assertTrue(p.retreat)

    def test_same_dialogue_times_out_but_new_lines_continue(self):
        p = deployed()
        f = Frame(talk=(1020, 923))
        for i in range(52):
            self.assertEqual(p.tick(replace(f, talk_key=str(i)), i + 6).kind, "click")
        for i in range(7):
            a = p.tick(replace(f, talk_key="same"), i + 58)
        self.assertEqual(a.kind, "stop")
        self.assertIn("对话", a.note)

    def test_declared_blocked_and_manual_actions_never_abandon(self):
        for f in (Frame(blocked="确认消耗"), PAUSE, CONFIRM, Frame(talk=(700, 900))):
            p = deployed(dialogue=False)
            self.assertEqual(p.tick(f, 6).kind, "fail")
            self.assertIsNone(p.retreat)

    def test_no_map_even_if_list_read_fails(self):
        p = deployed(batch=2)
        for t, f in enumerate([WIN, WIN, RETURN, RETURN], 6):
            p.tick(f, t)
        self.assertFalse(p.can_travel)
        unclear = Menu(street=True, back=(110, 52), home=(315, 53))
        for t, m in enumerate([unclear, unclear, WORLD, WORLD, Menu()], 10):
            self.assertEqual(p.tick(m, t).kind, "wait")
        self.assertEqual(p.tick(PAGE, 15).point, TWO.point)

    def test_return_to_world_does_allow_travel(self):
        p = deployed(batch=2)
        for t, f in enumerate(
            [WIN, WIN, Frame(returned="街区"), Frame(returned="街区")], 6
        ):
            p.tick(f, t)
        self.assertTrue(p.can_travel)
        self.assertEqual(p.tick(WORLD, 10).kind, "wait")
        self.assertEqual(p.tick(WORLD, 11).kind, "transport")

    def test_skip_then_count_only_real_win(self):
        p = stalled(batch=1)
        acts = [
            p.tick(f, t)
            for t, f in enumerate(
                [HUD, PAUSE, PAUSE, CONFIRM, CONFIRM, BLACK, RETURN], 21
            )
        ]
        self.assertEqual(
            [a.kind for a in acts],
            ["escape", "wait", "click", "wait", "click", "wait", "wait"],
        )
        self.assertEqual(
            [a.point for a in acts if a.kind == "click"],
            [PAUSE.exit_battle, CONFIRM.exit_confirm],
        )
        self.assertFalse(p.skipped or p.completed)
        self.assertEqual(p.tick(RETURN, 28).kind, "wait")
        self.assertIn(clean(ONE.text), p.skipped)
        self.assertFalse(p.completed)
        self.assertFalse(p.can_travel)
        self.assertEqual(p.tick(PAGE, 29).point, TWO.point)
        pg = replace(
            PAGE, rows=(replace(ONE, selected=False), replace(TWO, selected=True))
        )
        for t, r in enumerate(
            [pg, pg, READY, READY, HUD, HUD, WIN, WIN, RETURN, RETURN], 30
        ):
            a = p.tick(r, t)
        self.assertEqual(a.kind, "done")
        self.assertEqual(p.completed, {clean(TWO.text)})
        self.assertIn("跳过 1 项", a.note)
        self.assertEqual(Plan(Options()).skipped, {})

    def test_exhausted_is_not_reported_as_completed(self):
        p = stalled(other_chapters=False)
        p.tick(RETURN, 21)
        p.tick(RETURN, 22)
        only = replace(PAGE, rows=(ONE,))
        for t in range(23, 27):
            a = p.tick(only, t)
        self.assertEqual(a.kind, "fail")
        self.assertIn("已结算 0 项", a.note)
        self.assertNotIn("已完成 1 项", a.note)

    def test_exit_budget_survives_retries_and_pause(self):
        p = stalled()
        self.assertEqual(p.tick(PAUSE, 21).kind, "wait")
        p.paused()
        self.assertEqual(p.tick(PAUSE, 22).kind, "wait")
        self.assertEqual(p.tick(PAUSE, 23).kind, "click")
        self.assertEqual(p.tick(CONFIRM, 39.99).kind, "wait")
        a = p.tick(CONFIRM, 40)
        self.assertEqual(a.kind, "fail")
        self.assertIn("20 秒", a.note)
        self.assertFalse(p.completed or p.skipped)

    def test_unknown_exit_retries_but_does_not_spam_esc(self):
        r = Retreat(0, "卡关")
        actions = [r.tick(Frame(), i / 10).kind for i in range(201)]
        self.assertGreater(actions.count("escape"), 2)
        self.assertLess(actions.count("escape"), 16)
        self.assertEqual(actions[-1], "fail")

    def test_no_escape_during_loading_or_after_confirmation(self):
        r = Retreat(0, "卡关")
        for t, f in enumerate(
            [
                BLACK,
                PAUSE,
                PAUSE,
                CONFIRM,
                CONFIRM,
                Frame(),
                BLACK,
                RETURN,
                Frame(),
                RETURN,
                RETURN,
            ]
        ):
            a = r.tick(f, t)
            self.assertNotEqual(a.kind, "escape")
            self.assertEqual(a.kind == "done", t == 10)

    def test_spurious_confirmation_no_click(self):
        for f in (CONFIRM, replace(CONFIRM, blocked="购买")):
            p = stalled()
            self.assertEqual(p.tick(f, 21).kind, "fail")

    def test_pause_and_changed_coordinate_clear_verification(self):
        p = stalled()
        self.assertEqual(p.tick(PAUSE, 21).kind, "wait")
        self.assertEqual(
            p.tick(replace(PAUSE, exit_battle=(1640, 1028)), 22).kind, "wait"
        )
        self.assertEqual(p.tick(PAUSE, 23).kind, "wait")
        self.assertEqual(p.tick(PAUSE, 24).point, PAUSE.exit_battle)
        self.assertEqual(p.tick(CONFIRM, 25).kind, "wait")
        p.paused()
        self.assertEqual(p.tick(CONFIRM, 26).kind, "wait")

    def test_chapter_goes_to_list_without_travel(self):
        p = stalled()
        home = Frame(returned="HDD首页", combat_entry=HOME.combat.point)
        self.assertEqual(p.tick(home, 21).kind, "wait")
        self.assertEqual(p.tick(home, 22).point, HOME.combat.point)
        self.assertEqual(p.tick(RETURN, 23).kind, "wait")
        self.assertEqual(p.tick(RETURN, 24).kind, "wait")
        self.assertEqual(p.tick(PAGE, 25).point, TWO.point)

    def test_victory_supersedes_retreat(self):
        p = stalled()
        for t, f in enumerate([WIN, WIN, RETURN, RETURN], 21):
            a = p.tick(f, t)
        self.assertEqual(a.kind, "done")
        self.assertEqual(p.completed, {clean(ONE.text)})
        self.assertFalse(p.skipped)

    def test_manual_return_without_victory_does_not_count(self):
        p = deployed()
        self.assertEqual(p.tick(RETURN, 7).kind, "wait")
        self.assertEqual(p.tick(RETURN, 8).kind, "wait")
        self.assertFalse(p.completed)
        self.assertIn(clean(ONE.text), p.skipped)

    def test_single_mode_never_autodeploys_another(self):
        p = Plan(Options(mode="resume", search_seconds=15))
        for t, f in [(0, HUD), (1, HUD), (16, HUD), (17, RETURN), (18, RETURN)]:
            a = p.tick(f, t)
        self.assertEqual(a.kind, "fail")
        self.assertFalse(p.completed)

    def test_serialized_frames_and_batch_replay(self):
        for f in [PAUSE, CONFIRM, LOOT, BLACK, Frame(combat_entry=(890, 257))]:
            self.assertEqual(Frame.unpack(json.loads(json.dumps(asdict(f)))), f)
        sample = Path(__file__).parents[1] / "docs" / "batch_skip.jsonl"
        self.assertEqual(
            replay(sample.read_text(encoding="utf-8").splitlines(), lambda _: None), 0
        )
