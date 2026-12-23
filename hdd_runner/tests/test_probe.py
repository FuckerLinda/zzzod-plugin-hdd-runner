"""只喂入可复现的识别读数，检查停镜、出招、确认和取消。"""

from dataclasses import asdict, replace
import unittest
from unittest.mock import MagicMock

import numpy as np

from ..controls import Controls
from ..navigation import Mission
from ..reader import Reader
from ..schema import Action, Frame, Options, Target, Word

READY = Frame(
    hud=True, can_probe=True, points=148, special_ready=True, ultimate_ready=True
)
HUD = Frame(hud=True)
ROAD = (Target(960, 410, "距离", 0.9, 11.1),)


def play(m, frames, start=0):
    return [
        m.tick(replace(f, stamp=round(i * 0.3, 2)), round(i * 0.3, 2)).kind
        for i, f in enumerate(frames, start)
    ]


def strike(f=READY):
    m = Mission(Options())
    actions = play(m, [f] * 8)
    assert actions[-1] == "attack"
    return m


class ProbeTests(unittest.TestCase):
    def test_approach_ends_watch_without_casting(self):
        m = Mission(Options())
        seq = play(m, [READY] * 7 + [replace(READY, approach=(689, 480))])
        self.assertEqual(seq[-1], "fight")
        self.assertNotIn("attack", seq)
        self.assertIn("靠近", m.fight_reason)
        self.assertTrue(m.fighting)
        self.assertFalse(m.nav.search.probe.phase)

    def test_score_increase_preempts_special_and_ultimate(self):
        m = strike()
        self.assertEqual(
            play(m, [replace(READY, points=153)] * 2, 8), ["wait", "fight"]
        )
        self.assertIn("148 → 153", m.fight_reason)
        self.assertTrue(m.fighting)
        self.assertEqual(m.waves, 1)

    def test_skill_then_growing_score_without_bars(self):
        m = strike()
        self.assertEqual(
            play(m, [READY, replace(READY, points=160), replace(READY, points=173)], 8),
            ["special", "wait", "fight"],
        )
        self.assertIn("148 → 173", m.fight_reason)

    def test_unknown_and_hidden_are_different(self):
        hit = replace(READY, points=13)
        for hidden, expected in [(True, True), (False, False)]:
            m = strike(replace(READY, points=None, score_hidden=hidden))
            play(m, [hit, hit], 8)
            self.assertEqual(m.fighting, expected)
            if not expected:
                play(m, [replace(READY, points=24)] * 2, 10)
                self.assertTrue(m.fighting)

    def test_idle_score_alone_and_noisy_baseline(self):
        m = Mission(Options())
        play(m, [replace(READY, points=100 + i) for i in range(8)])
        self.assertFalse(m.fighting)
        play(m, [READY] * 4, 8)
        self.assertFalse(m.fighting)

    def test_unreadable_same_lower_reversal_and_single_ocr_blip(self):
        for numbers in [
            (None,) * 6,
            (148,) * 6,
            (100, 98, 100, 148, 121, 148),
            (149, 148, 148, 148, 148, 148),
            (9448, 153, None, 148, 148, 148),
        ]:
            m = strike()
            seq = play(m, [replace(READY, points=v) for v in numbers], 8)
            self.assertNotIn("fight", seq)

    def test_all_misses_budget_and_ultimate_once_per_search(self):
        m = Mission(Options(search_seconds=45))
        seq = play(m, [READY] * 152)
        self.assertEqual(seq.count("ultimate"), 1)
        self.assertEqual(seq.count("attack"), 4)
        self.assertEqual(seq.count("special"), 4)
        self.assertNotIn("fight", seq)
        self.assertGreater(seq.count("turn"), 10)
        self.assertEqual(seq[-1], "fail")
        self.assertNotIn("fail", seq[:-1])

    def test_no_ready_or_flashing_skill_only_normal_attacks(self):
        m = Mission(Options())
        off = replace(READY, special_ready=False, ultimate_ready=False)
        seq = play(m, [READY, off] * 8)
        self.assertEqual(seq.count("attack"), 2)
        self.assertNotIn("special", seq)
        self.assertNotIn("ultimate", seq)

    def test_disabled_button_never_probes(self):
        m = Mission(Options())
        seq = play(m, [replace(READY, can_probe=False)] * 25)
        self.assertFalse(set(seq) & {"special", "attack", "ultimate", "fight"})

    def test_immediate_cancel_from_navigation_and_overlays(self):
        for change in (
            dict(interact=True),
            dict(targets=ROAD),
            dict(briefing=(960, 660)),
            dict(advance=True),
            dict(loot=(960, 845)),
            dict(hud=False, loading=True),
            dict(hud=False, finish=(1700, 1027), victory=True),
            dict(can_probe=False),
            dict(bars=((680, 440),)),
            dict(hud=False, talk=(960, 780)),
        ):
            m = strike()
            a = play(m, [replace(READY, **change)], 8)
            self.assertNotIn(a[0], ("attack", "special", "ultimate", "fight"))
            self.assertFalse(m.nav.search.probe.phase)

    def test_clearing_obstacle_never_arms_probe(self):
        m = Mission(Options())
        seq = play(m, [replace(READY, targets=ROAD, points=148 + i) for i in range(13)])
        self.assertIn("attack", seq)
        self.assertFalse(set(seq) & {"special", "ultimate", "fight"})
        self.assertFalse(m.nav.search.probe.phase)

    def test_fresh_bar_or_alarm_preempts_pending_skill(self):
        for trigger in (replace(HUD, bars=((470, 520),)), replace(HUD, alarm="敌袭")):
            m = strike()
            self.assertEqual(play(m, [trigger, trigger], 8)[-1], "fight")
            self.assertFalse(m.nav.search.probe.phase)

    def test_new_approach_requires_path_progress_after_empty_motion_wave(self):
        m = Mission(Options())
        closing = replace(READY, approach=(1480, 543))
        play(m, [READY] * 7 + [closing], 0)
        self.assertEqual(m.tick(HUD, 8.4).kind, "stop")
        self.assertNotIn("fight", play(m, [READY] * 7 + [closing], 30))
        self.assertEqual(m.waves, 1)

    def test_stale_late_and_duplicate_stamps(self):
        m = strike()
        high = replace(READY, points=153, stamp=2.4)
        for t in (2.4, 2.6, 2.8):
            self.assertEqual(m.tick(high, t).kind, "wait")
        self.assertNotEqual(m.tick(replace(high, stamp=5.4), 5.4).kind, "fight")
        self.assertFalse(m.nav.search.probe.phase)

    def test_pause_and_reload_discard_baseline(self):
        m = strike()
        m.paused()
        seq = play(m, [replace(READY, points=188)] * 3, 9)
        self.assertFalse(set(seq) & {"fight", "special", "ultimate"})

    def test_slow_ocr_does_not_consume_the_hit_confirmation_window(self):
        m = Mission(Options())
        actions = []
        # 进入观察前读图耗时 3 秒。最后一帧在第二击后 2 秒已截到，OCR 完成时已过 3 秒。
        for sampled, decided in [
            (0, 1),
            (1.2, 3),
            (3.3, 4.8),
            (5, 7),
            (7.5, 10.5),
            (10.8, 12.3),
            (12.6, 14),
            (14.2, 15.6),
            (16, 17.5),
            (17.9, 19.3),
            (19.5, 21),
        ]:
            f = replace(
                READY,
                sampled=sampled,
                stamp=100 + sampled,
                points=153 if sampled > 17.5 else 148,
            )
            actions.append(m.tick(f, decided).kind)
        self.assertEqual(actions[-4:], ["attack", "special", "wait", "fight"])

    def test_score_after_time_limit_is_not_a_hit(self):
        m = strike()
        late = replace(READY, stamp=3.5, sampled=5.1, points=153)
        self.assertNotEqual(m.tick(late, 5.3).kind, "fight")
        self.assertFalse(m.nav.search.probe.phase)

    def test_same_alarm_after_cooldown_still_needs_two_fresh_reads(self):
        m = Mission(Options())
        alert = replace(HUD, alarm="敌袭")
        m.tick(alert, 0)
        m.tick(alert, 0.3)
        m.tick(HUD, 7)
        m.tick(HUD, 8)
        m.tick(HUD, 9)
        for t in (10, 10.2):
            self.assertNotEqual(m.tick(replace(alert, stamp=10), t).kind, "fight")
        self.assertEqual(m.tick(replace(alert, stamp=10.6), 10.6).kind, "fight")

    def test_round_trip(self):
        f = replace(READY, approach=(438, 612))
        self.assertEqual(Frame.unpack(asdict(f)), f)


class AfterWaveTests(unittest.TestCase):
    def quiet(self):
        m = Mission(Options())
        alarm = replace(HUD, alarm="敌袭")
        m.tick(alarm, 0.0)
        self.assertEqual(m.tick(alarm, 0.4).kind, "fight")
        self.assertEqual(m.tick(HUD, 7.0).kind, "stop")
        return m

    def test_repeated_damage_can_recover_without_walking(self):
        m = self.quiet()
        hit = replace(HUD, contact="受击")
        self.assertNotEqual(m.tick(hit, 10).kind, "fight")
        self.assertEqual(m.tick(hit, 10.8).kind, "fight")

    def test_only_actual_scans_can_rearm_alarm(self):
        for checked in (True, False):
            m = self.quiet()
            for t in (8, 9):
                m.tick(replace(HUD, alarm_checked=checked), t)
            alert = replace(HUD, alarm="敌袭", indicators=((702, 794),))
            m.tick(alert, 10)
            self.assertEqual(m.tick(alert, 10.4).kind == "fight", checked)


class ProbeAdapterTests(unittest.TestCase):
    def test_score_requires_pts_and_plate(self):
        r = Reader(MagicMock())
        for label, expected in [
            ("0013PTS", 13),
            ("1351 PTS", 1351),
            ("UPROAR", None),
            ("456", None),
            ("0013PTS90", None),
        ]:
            r.text = lambda *a: [Word(label, 310, 180)]
            self.assertEqual(r._points(None), expected)
        img = np.full((1080, 1920, 3), 111, dtype=np.uint8)
        self.assertTrue(r._hidden(img))
        img[154:204, 215:416] = 0
        img[160:184, 225:406] = 255
        self.assertFalse(r._hidden(img))

    def test_mapped_single_inputs_and_focus_guard(self):
        ctx = MagicMock()
        ctx.controller.background_mode = False
        io = Controls(ctx)
        for kind, fn in [
            ("attack", "normal_attack"),
            ("special", "special_attack"),
            ("ultimate", "ultimate"),
        ]:
            io.apply(Action(kind, "测试"), None, 5, io.epoch)
            getattr(ctx.controller, fn).assert_called_once_with()
        ctx.controller.game_win.is_win_active = False
        with self.assertRaises(RuntimeError):
            io.apply(Action("ultimate", "失焦"), None, 6, io.epoch)
        self.assertEqual(ctx.controller.ultimate.call_count, 1)
        ctx.auto_battle_context.start_auto_battle.assert_not_called()
