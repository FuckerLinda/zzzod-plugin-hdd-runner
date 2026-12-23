"""退出结算、无血条敌袭、交互过渡和可破坏障碍的离线回归。"""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from ..landmarks import (
    alert_word,
    bubble_boxes,
    guide_point,
    interaction_pin,
    ring_position,
)
from ..navigation import Mission, Navigator
from ..reader import Reader
from ..replay import replay
from ..schema import Frame, Options, Target, Word, clean
from ..signals import direction_markers
from .test_auto import HUD, ONE, PAGE, RETURN, TWO
from .test_batch_exit import PAUSE, CONFIRM, BLACK, WIN, stalled

LOST = Frame(failed="退出后的未完成结算", finish=(1699, 1028))
ALERT = replace(HUD, alarm="敌袭")
TIP = replace(HUD, indicators=((700, 790),))
USE = replace(HUD, interact=True)
ROAD = Target(977, 395, "距离", 1.0, 11.1)
TALK = Target(736, 617, "引导气泡", 0.68)
PIN = Target(1004, 316, "交互点", 0.81)


def field(t=ROAD, **kw):
    return replace(HUD, targets=(t,), **kw)


def exited():
    p = stalled(batch=2)
    for i, f in enumerate((PAUSE, PAUSE, CONFIRM, CONFIRM, BLACK), 21):
        p.tick(f, i)
    return p


class LossAfterExit(unittest.TestCase):
    def test_click_and_skip_only_after_return(self):
        p = exited()
        self.assertEqual(p.tick(LOST, 26).kind, "wait")
        self.assertEqual(p.tick(LOST, 27).point, LOST.finish)
        self.assertEqual(p.tick(BLACK, 28).kind, "wait")
        self.assertEqual(p.tick(RETURN, 29).kind, "wait")
        self.assertFalse(p.skipped or p.completed)
        p.tick(RETURN, 30)
        self.assertIn(clean(ONE.text), p.skipped)
        self.assertFalse(p.completed)
        self.assertEqual(p.tick(PAGE, 31).point, TWO.point)

    def test_recheck_and_total_time(self):
        p = exited()
        p.tick(LOST, 26)
        p.paused()
        self.assertEqual(p.tick(LOST, 27).kind, "wait")
        self.assertEqual(p.tick(LOST, 28).kind, "click")
        self.assertEqual(p.tick(replace(LOST, finish=None), 29).kind, "wait")
        self.assertEqual(p.tick(LOST, 39.8).kind, "wait")
        self.assertEqual(p.tick(LOST, 40).kind, "fail")
        self.assertFalse(p.completed or p.skipped)

    def test_no_false_win_from_post_exit_summary(self):
        p = exited()
        for i, f in enumerate((WIN, WIN, RETURN, RETURN), 26):
            p.tick(f, i)
        self.assertFalse(p.completed)
        self.assertTrue(p.skipped)

    def test_no_retry_or_manual_defeat_click(self):
        p = stalled()
        for i in (21, 22):
            self.assertNotEqual(p.tick(LOST, i).kind, "click")
        self.assertEqual(Mission(Options()).tick(LOST, 1).kind, "fail")
        self.assertEqual(
            exited().tick(replace(LOST, blocked="需要确认消费"), 26).kind, "fail"
        )

    def test_stats_and_lone_finish(self):
        r = Reader(MagicMock())
        r.hud = lambda img: (False, False)
        r._result = lambda *a, **k: Frame(failed="未成功")
        r.in_world = lambda img: False
        r.button = lambda *a: None
        words = {(1488, 974, 1880, 1070): [Word("完成", 1699, 1028)]}
        r.text = lambda im, rect, *a: words.get(rect, [])
        img = np.full((1080, 1920, 3), 60, np.uint8)
        self.assertFalse(r.recovery(img).finish)
        words[(52, 375, 659, 620)] = [Word("总计用时", 145, 411)]
        words[(1310, 200, 1720, 470)] = [Word("收集进度", 1380, 404)]
        self.assertEqual(r.recovery(img), LOST)
        words[(1488, 974, 1880, 1070)] = [Word("重试", 1699, 1028)]
        self.assertFalse(r.recovery(img).finish)


class Unbarred(unittest.TestCase):
    def test_alert_filters(self):
        self.assertEqual(alert_word([Word("别聊天了！有敌袭！！", 1490, 410)]), "敌袭")
        for s, x, y in (
            ("没有敌袭", 850, 412),
            ("敌袭", 1500, 265),
            ("敌袭", 380, 794),
            ("战斗开始", 780, 340),
            ("消灭敌人", 760, 350),
        ):
            self.assertFalse(alert_word([Word(s, x, y)]))
        self.assertFalse(alert_word([Word("敌袭", 885, 402, 0.71)]))

    def test_two_fresh_alerts_one_wave(self):
        m = Mission(Options())
        a = [m.tick(replace(ALERT, stamp=i * 0.3), i * 0.3) for i in range(80)]
        self.assertEqual(a[1].kind, "fight")
        self.assertEqual(m.waves, 1)
        self.assertTrue(any(v.kind == "stop" for v in a))
        self.assertNotEqual(a[-1].kind, "fight")

    def test_alarm_does_not_preempt_other_cues(self):
        for f in (
            replace(ALERT, interact=True),
            field(alarm="敌袭"),
            replace(ALERT, advance=True),
            replace(ALERT, activate=True),
        ):
            m = Mission(Options())
            self.assertNotIn("fight", [m.tick(f, i).kind for i in range(5)])

    def test_slow_and_stale_samples(self):
        m = Mission(Options())
        m.tick(replace(ALERT, stamp=42), 0)
        self.assertNotEqual(m.tick(replace(ALERT, stamp=42), 1).kind, "fight")
        self.assertEqual(m.tick(replace(ALERT, stamp=44.1), 2.1).kind, "fight")
        n = Mission(Options(search_seconds=15))
        path = [n.tick(replace(ALERT, stamp=10 + 3 * i), i * 3) for i in range(10)]
        self.assertEqual(path[-1].kind, "fail")
        self.assertEqual(n.waves, 0)

    def test_indicator_and_flash(self):
        m = Mission(Options())
        m.tick(TIP, 0)
        self.assertEqual(m.tick(replace(TIP, contact="黄光"), 0.35).kind, "fight")
        m = Mission(Options())
        self.assertNotIn("fight", [m.tick(TIP, i * 0.2).kind for i in range(40)])

    def test_score_only_sustains_and_never_starts(self):
        m = Mission(Options())
        scored = replace(HUD, contact="战斗得分上升")
        m.tick(scored, 0)
        self.assertNotEqual(m.tick(scored, 0.2).kind, "fight")
        m.tick(ALERT, 0.5)
        self.assertEqual(m.tick(ALERT, 0.8).kind, "fight")
        self.assertEqual(m.tick(scored, 6.0).kind, "fight")
        self.assertEqual(m.tick(HUD, 9.0).kind, "fight")
        self.assertEqual(m.tick(HUD, 12.1).kind, "stop")

    def test_only_new_points_and_damage(self):
        r = Reader(MagicMock())
        scores = iter(["0148PTS", "0148PTS", "0153PTS", "0120PTS", "0153PTS", "999"])
        r.text = lambda *args: [Word(next(scores), 311, 181)]
        self.assertEqual(
            [r._increasing_score(None, n) for n in range(6)],
            [False, False, True, False, False, False],
        )
        rec = r.ctx.auto_battle_context.state_record_service.get_state_recorder.return_value
        rec.last_record_time = 10
        rec.last_value = 7
        self.assertEqual(r._combat_contact(10.2), "受击")
        self.assertFalse(r._combat_contact(10.4))
        rec.last_record_time = 12
        self.assertFalse(r._combat_contact(13))

    def test_no_arrow_retrigger_after_wave(self):
        m = Mission(Options())
        m.tick(ALERT, 0)
        m.tick(ALERT, 0.5)
        self.assertEqual(m.tick(HUD, 7).kind, "stop")
        for i in range(8, 14):
            self.assertNotEqual(m.tick(replace(TIP, contact="红光"), i).kind, "fight")
        self.assertEqual(m.tick(USE, 14).kind, "use")
        m.tick(ALERT, 15)
        self.assertEqual(m.tick(ALERT, 16).kind, "fight")


class Approaching(unittest.TestCase):
    def test_guide_to_pin_then_confirmed_key(self):
        m = Mission(Options())
        path = [
            HUD,
            field(),
            field(),
            field(TALK),
            field(TALK),
            field(replace(TALK, x=963)),
            field(PIN),
            field(PIN),
            USE,
        ]
        acts = [m.tick(f, 0.4 * i) for i, f in enumerate(path)]
        self.assertEqual(
            [a.kind for a in acts],
            ["wait", "wait", "move", "wait", "turn", "move", "move", "move", "use"],
        )
        self.assertLess(acts[4].value, 0)
        self.assertTrue(all(a.continuous for a in acts[5:8]))
        self.assertEqual(m.tick(Frame(talk=(1045, 912)), 4).kind, "click")
        self.assertEqual(
            [m.tick(field(), t).kind for t in range(5, 8)], ["wait", "wait", "move"]
        )

    def test_fade_one_step_then_scan(self):
        n = Navigator(first_step=False)
        n.tick(field(PIN), 0)
        n.tick(field(PIN), 0.2)
        self.assertEqual(n.tick(HUD, 0.4).kind, "move")
        self.assertEqual(n.tick(HUD, 0.7).kind, "wait")
        self.assertEqual(n.tick(HUD, 0.9).kind, "wait")
        self.assertEqual(n.tick(HUD, 1.3).kind, "turn")

    def test_no_blind_interact_or_unbounded_guidance(self):
        n = Navigator()
        actions = [n.tick(field(PIN), 0.25 * i).kind for i in range(15)]
        self.assertNotIn("use", actions)
        self.assertNotIn("fail", actions)
        self.assertNotEqual(n.tick(field(PIN), 29.9).kind, "fail")
        self.assertEqual(n.tick(field(PIN), 30).kind, "fail")
        self.assertNotIn("attack", actions)

    def test_loss_while_turned(self):
        n = Navigator()
        n.tick(field(TALK), 0)
        self.assertEqual(n.tick(field(TALK), 0.2).kind, "turn")
        self.assertEqual(n.tick(HUD, 0.4).kind, "wait")

    def test_guidance_tail_and_text(self):
        im = np.full((1080, 1920, 3), 110, np.uint8)
        cv2.rectangle(im, (600, 520), (874, 600), (14, 14, 14), -1)
        cv2.rectangle(im, (610, 551), (804, 563), (246, 246, 246), -1)
        self.assertFalse(list(bubble_boxes(im)))
        cv2.fillConvexPoly(
            im, np.array([(725, 600), (749, 600), (737, 616)]), (14, 14, 14)
        )
        ((rect, tip),) = bubble_boxes(im)
        self.assertEqual(
            guide_point(rect, tip, [Word("这里！操作台！", 710, 560)], False).kind,
            "引导气泡",
        )
        self.assertIsNone(guide_point(rect, tip, [Word("有敌袭", 710, 560)], True))
        self.assertIsNone(guide_point(rect, tip, [Word("你好", 710, 560)], False))
        self.assertIsNotNone(guide_point(rect, tip, [Word("你好", 710, 560)], True))

    def test_gray_triangle_and_solid(self):
        im = np.full((1080, 1920, 3), 124, np.uint8)
        v = np.array([[-21, 1], [12, -11], [12, 11]])
        center = np.array([700, 790])
        cv2.fillConvexPoly(im, (center + v * 1.65).astype(np.int32), (12, 18, 25))
        self.assertFalse(direction_markers(im))
        cv2.fillConvexPoly(im, center + v, (98, 105, 132))
        self.assertTrue(direction_markers(im))

    def test_ring_requires_bright_center(self):
        im = np.full((1080, 1920, 3), 116, np.uint8)
        t = replace(ROAD, x=905, y=448)
        for radius, color in [(30, 203), (25, 8)]:
            cv2.circle(im, (977, 395), radius, (color,) * 3, -1)
        self.assertEqual(ring_position(im, t), t)
        cv2.circle(im, (977, 395), 12, (231,) * 3, -1)
        self.assertEqual(ring_position(im, t), ROAD)

    def test_pin_requires_dot(self):
        im = np.full((1080, 1920, 3), 28, np.uint8)
        cv2.circle(im, (1004, 316), 23, (44, 181, 243), 3)
        cv2.rectangle(im, (1001, 303), (1007, 320), (53, 175, 245), -1)
        self.assertIsNone(interaction_pin(im))
        cv2.circle(im, (1004, 326), 3, (157, 131, 247), -1)
        self.assertIsNotNone(interaction_pin(im))


class Obstruction(unittest.TestCase):
    def test_box_with_small_camera_corrections(self):
        for x in (977, 1014, 906):
            n = Navigator(35)
            box = field(replace(ROAD, x=x), road=(62, 52, 0), changed=False)
            actions = [n.tick(replace(box, stamp=i * 0.45)) for i in range(8)]
            self.assertEqual(
                [i for i, a in enumerate(actions) if a.kind == "attack"], [4, 7]
            )
            self.assertFalse(any(a.key in ("a", "d") for a in actions))
            self.assertEqual(n.tick(field(replace(ROAD, metres=9), stamp=3.6)).key, "w")

    def test_no_attack_on_gentle_progress_or_large_turn(self):
        for x, speed in ((1014, 0.15), (1067, 0)):
            n = Navigator(35)
            for i in range(12):
                t = replace(ROAD, metres=11.1 - i * speed, x=x)
                self.assertNotEqual(
                    n.tick(field(t, road=(62, 52, 0), stamp=i * 0.45)).kind, "attack"
                )

    def test_break_then_resume(self):
        n = Navigator()
        path = [n.tick(field(stamp=0.28 * i)) for i in range(6)]
        self.assertEqual(path[-1].kind, "attack")
        self.assertFalse(any(a.kind == "fight" for a in path))
        for i in range(6, 14):
            self.assertEqual(
                n.tick(
                    field(replace(ROAD, metres=11 - (i - 6) * 0.62), stamp=i * 0.28)
                ).kind,
                "move",
            )

    def test_two_attempts_then_wall(self):
        n = Navigator()
        seq = [n.tick(field(stamp=i * 0.37, changed=False)) for i in range(23)]
        self.assertEqual(sum(a.kind == "attack" for a in seq), 2)
        self.assertTrue(any(a.key in ("a", "d") for a in seq))

    def test_steering_or_no_distance(self):
        for t in (
            replace(ROAD, x=1067),
            replace(ROAD, metres=None),
            replace(ROAD, metres=1.3),
        ):
            nav = Navigator()
            self.assertNotIn(
                "attack", [nav.tick(field(t, stamp=i * 0.4)).kind for i in range(12)]
            )

    def test_stale_or_changing_distance(self):
        n = Navigator()
        self.assertNotIn("attack", [n.tick(field(stamp=7)).kind for i in range(8)])
        n = Navigator()
        self.assertNotIn(
            "attack",
            [
                n.tick(field(replace(ROAD, metres=11 - i * 0.15), stamp=0.32 * i)).kind
                for i in range(18)
            ],
        )

    def test_replay_new_samples(self):
        for name in ("field_cues", "failed_exit"):
            p = Path(__file__).parents[1] / "docs" / (name + ".jsonl")
            with p.open(encoding="utf-8") as fp:
                self.assertEqual(replay(fp, lambda _: None), 0)
