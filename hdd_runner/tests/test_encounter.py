"""退战、转镜、接近路标、下一波。使用假时钟与模拟宿主，不发送实际输入。"""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from ..controls import Controls
from ..navigation import Mission
from ..reader import Reader
from ..schema import Frame, Options, Target, Word

HUD = Frame(hud=True)
BAR = replace(HUD, bars=((811, 435),))
GROUP = replace(BAR, bars=BAR.bars + ((1314, 425),))
WAY = Target(960, 517, "距离", 0.94, 8.7)


def road(x=960, metres=8.7, **kw):
    return Frame(hud=True, targets=(replace(WAY, x=x, metres=metres),), **kw)


def after_wave():
    m = Mission(Options(mode="resume"))
    for t, f in (
        (0, GROUP),
        (0.2, GROUP),
        (0.8, GROUP),
        (1, road()),
        (2, road()),
        (3, road()),
    ):
        a = m.tick(f, t)
    assert a.kind == "stop" and not m.fighting and m.waves == 1
    return m


class EncounterTests(unittest.TestCase):
    def test_same_loop_no_restarts_and_next_wave(self):
        m = after_wave()
        nav = m.nav
        path = [
            road(470),
            road(470),
            road(730, enemy=True),
            road(960, contact="红光"),
            road(960, 6.1, notice="战斗开始"),
            road(960, 4.2, enemy=True),
        ]
        actions = [m.tick(f, 3.4 + i * 0.4).kind for i, f in enumerate(path)]
        self.assertEqual(actions, ["wait", "turn", "turn", "move", "move", "move"])
        self.assertEqual(m.waves, 1)
        self.assertIs(m.nav, nav)
        self.assertEqual(nav.best, 4.2)
        self.assertNotEqual(m.tick(GROUP, 6).kind, "fight")
        self.assertEqual(m.tick(GROUP, 6.2).kind, "fight")
        self.assertEqual(m.waves, 2)

    def test_no_marker_during_camera_sweep(self):
        m = after_wave()
        noisy = replace(HUD, enemy=True, notice="发现敌人", contact="黄光")
        actions = [m.tick(noisy, 3.3 + i * 0.32).kind for i in range(10)]
        self.assertGreaterEqual(actions.count("turn"), 5)
        self.assertEqual(m.waves, 1)
        self.assertEqual(m.tick(road(), 7).kind, "wait")
        self.assertEqual(m.tick(road(), 7.5).kind, "move")

    def test_weak_signals_never_start_while_aligning(self):
        for kw in (
            dict(enemy=True),
            dict(contact="红光"),
            dict(contact="黄光"),
            dict(notice="将敌人推出指示范围"),
            dict(bars=BAR.bars),
            dict(contact="受击"),
        ):
            with self.subTest(kw=kw):
                m = after_wave()
                m.tick(road(690), 4)
                self.assertEqual(m.tick(road(690), 5).kind, "turn")
                self.assertEqual(m.tick(road(**kw), 5.3).kind, "move")
                self.assertEqual(m.waves, 1)

    def test_notice_and_fuzzy_ocr_cannot_refresh_battle(self):
        m = Mission(Options())
        m.tick(BAR, 0)
        self.assertEqual(m.tick(BAR, 0.2).kind, "fight")
        for i in range(1, 4):
            a = m.tick(road(enemy=True, notice="战斗开始"), 0.2 + i)
        self.assertEqual(a.kind, "stop")
        self.assertEqual(m.last_enemy, 0.2)

    def test_same_stamp_cannot_confirm_twice(self):
        m = Mission(Options())
        same = replace(BAR, stamp=500)
        for t in range(4):
            self.assertNotEqual(m.tick(same, t).kind, "fight")
        self.assertEqual(m.tick(replace(BAR, stamp=500.4), 4).kind, "fight")

    def test_unrelated_bars_never_form_a_track(self):
        m = Mission(Options())
        for i in range(10):
            f = replace(BAR, bars=((726 + 535 * (i % 2), 501),))
            self.assertNotEqual(m.tick(f, i * 0.2).kind, "fight")
        self.assertGreater(m.nav.scans, 0)

    def test_one_bar_split_does_not_confirm_a_group(self):
        m = after_wave()
        m.tick(BAR, 3.1)
        split = replace(BAR, bars=((774, 436), (865, 434)))
        self.assertNotEqual(m.tick(split, 3.3).kind, "fight")

    def test_lone_mob_after_turn(self):
        m = after_wave()
        m.tick(road(500), 3.2)
        m.tick(road(520), 3.4)
        self.assertEqual(m.tick(BAR, 3.7).kind, "wait")
        self.assertEqual(m.tick(replace(BAR, bars=((880, 448),)), 3.85).kind, "wait")
        self.assertEqual(m.tick(replace(BAR, bars=((957, 425),)), 4.0).kind, "fight")
        self.assertIn("3 帧", m.fight_reason)

    def test_actual_boss_in_guard_window(self):
        m = after_wave()
        boss = road(boss=True)
        self.assertEqual(m.tick(boss, 3.1).kind, "wait")
        self.assertEqual(m.tick(boss, 3.3).kind, "fight")

    def test_actual_hit_with_bar_needs_no_cooldown(self):
        m = after_wave()
        self.assertEqual(m.tick(replace(BAR, contact="受击"), 3.1).kind, "fight")

    def test_corroborated_damage_without_visible_enemy(self):
        m = after_wave()
        hit = replace(HUD, enemy=True, contact="受击")
        self.assertNotEqual(m.tick(hit, 3.1).kind, "fight")
        self.assertEqual(m.tick(hit, 3.9).kind, "fight")

    def test_hit_only_cannot_cycle_after_empty_fight(self):
        m = Mission(Options())
        hit = replace(HUD, enemy=True, contact="受击")
        m.tick(HUD, 0)
        self.assertEqual(m.tick(hit, 1).kind, "fight")
        self.assertEqual(m.tick(road(advance=True), 2).kind, "stop")
        for t in range(3, 10):
            self.assertNotEqual(m.tick(road(contact="受击"), t).kind, "fight")
        self.assertGreater(m.encounter.empty_waves, 0)
        m.tick(road(metres=6.1), 10)
        self.assertEqual(m.encounter.empty_waves, 0)
        self.assertEqual(m.tick(hit, 11).kind, "fight")

    def test_repeated_short_unconfirmed_waves_require_progress(self):
        m = Mission(Options())
        for t in (0, 3):
            for dt in (0, 0.2, 0.4):
                m.tick(BAR, t + dt)
            self.assertTrue(m.fighting)
            self.assertEqual(m.tick(road(advance=True), t + 1.3).kind, "stop")
        for i in range(9):
            self.assertNotEqual(m.tick(road(bars=BAR.bars), 5 + i * 0.4).kind, "fight")
        self.assertEqual(m.waves, 2)
        self.assertEqual(m.tick(replace(BAR, contact="受击"), 9).kind, "fight")

    def test_gap_pause_popup_and_outside_invalidate_tracks(self):
        for interruption in (None, Frame(), Frame(briefing=(960, 664)), "pause"):
            m = Mission(Options())
            m.tick(BAR, 0)
            if interruption == "pause":
                m.paused()
            elif interruption:
                m.tick(interruption, 0.2)
            delta = 0.4 if interruption else 4
            self.assertNotEqual(m.tick(BAR, delta).kind, "fight")
            self.assertEqual(m.tick(BAR, delta + 0.2).kind, "fight")

    def test_visible_route_plus_isolated_noise_does_not_restart_host(self):
        ctx = MagicMock()
        ctx.controller.background_mode = False
        ctx.controller.game_win.is_win_active = True
        ctx.run_context.is_context_running = True
        io = Controls(ctx)
        m = Mission(Options())
        seq = [
            GROUP,
            GROUP,
            GROUP,
            road(),
            road(),
            road(),
            road(530),
            road(530),
            road(720, enemy=True),
            road(contact="红光"),
            road(notice="战斗开始"),
        ]
        for t, f in enumerate(seq):
            a = m.tick(f, t)
            io.apply(a, None, t, io.epoch)
        ctx.auto_battle_context.start_auto_battle.assert_called_once()
        ctx.auto_battle_context.stop_auto_battle.assert_called_once()
        self.assertGreater(ctx.controller.move_w.call_count, 0)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.ctx = MagicMock()
        self.ctx.lost_void.check_battle_encounter.return_value = True
        self.states = {}
        self.ctx.auto_battle_context.state_record_service.get_state_recorder.side_effect = self.states.get
        self.r = Reader(self.ctx)
        self.r._briefing = lambda img: None
        self.r.hud = lambda img: (True, False)
        self.r.template = lambda *args: False
        self.r.text = lambda *args: [Word("战斗开始", 1430, 211)]
        self.r._targets = lambda *args: (WAY,)
        self.img = np.zeros((1080, 1920, 3), np.uint8)

    def test_generic_host_ocr_retains_targets_and_no_cached_positive(self):
        f = self.r.field(self.img, 101)
        self.assertTrue(f.enemy)
        self.assertEqual(f.notice, "战斗开始")
        self.assertEqual(f.contact, "")
        self.assertEqual(f.targets, (WAY,))
        again = self.r.field(self.img, 101.4)
        self.assertFalse(again.enemy or again.notice)
        self.assertEqual(again.targets, (WAY,))

    def test_stale_or_zero_damage_not_accepted(self):
        self.states["前台-血量扣减"] = SimpleNamespace(
            last_record_time=100, last_value=5
        )
        self.assertEqual(self.r.field(self.img, 101).contact, "")
        self.states["前台-血量扣减"] = SimpleNamespace(
            last_record_time=102, last_value=0
        )
        self.assertEqual(self.r.field(self.img, 102).contact, "")
        self.states["前台-血量扣减"] = SimpleNamespace(
            last_record_time=103, last_value=3
        )
        self.assertEqual(self.r.field(self.img, 103).contact, "受击")

    def test_flash_only_has_its_own_source(self):
        self.states["闪避识别-红光"] = SimpleNamespace(last_record_time=101)
        f = self.r.field(self.img, 101)
        self.assertEqual(f.contact, "红光")
        self.assertEqual(f.targets, (WAY,))

    def test_short_bar_fast_path_retains_current_hit_and_restores_ocr(self):
        self.img[500:514, 680:763] = [70, 98, 112]
        self.img[500:514, 680:691] = [95, 159, 104]
        self.img[508:512, 698:710] = [115, 144, 119]
        self.img[490:500, 680:763] = self.img[514:524, 680:763] = [84, 121, 138]
        self.states["前台-血量扣减"] = SimpleNamespace(
            last_record_time=101, last_value=3
        )
        first = self.r.field(self.img, 101)
        self.assertEqual(first.short_bars, ((685, 507),))
        self.assertEqual(first.contact, "受击")
        self.assertEqual(self.r.field(self.img, 102).contact, "")
        self.r.field(self.img, 103)
        self.ctx.lost_void.check_battle_encounter.assert_not_called()
        self.r.field(self.img, 104)
        self.ctx.lost_void.check_battle_encounter.assert_called_once()

    def test_visual_candidate_keeps_target_and_round_trips(self):
        from dataclasses import asdict

        self.img[450:457, 770:874] = [37, 211, 75]
        self.img[450:467, 770:797] = [37, 211, 75]
        f = self.r.field(self.img, 101)
        self.assertEqual(f.targets, (WAY,))
        self.assertEqual(f.bars, ((822, 458),))
        self.assertEqual(Frame.unpack(asdict(f)), f)
