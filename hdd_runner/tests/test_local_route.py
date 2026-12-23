"""局部网格、组合按键与可打断绕行。只用模拟画面和控制器。"""

from dataclasses import asdict
import unittest
from unittest.mock import MagicMock, call

import numpy as np
from ..controls import Controls
from ..local_grid import _path, passages
from ..local_route import LocalBypass
from ..navigation import Navigator
from ..schema import Action, DRIVE_KEYS, Frame, Passage, Target
from ..wall import Place

RAIL = Passage(87, 151, 2, 2, 34, 81, -1, False)
GATE = Passage(54, 43, 1, 0, 48, 10, 0, False)
CORNER = Passage(196, 120, 5, 4, 96, 82, 0, False)


def field(p, t, x=960, d=18.0, **kw):
    return Frame(
        hud=True,
        targets=(Target(x, 360, "距离", 0.92, d),),
        road=(60, 60, 60),
        stamp=t,
        passage=p,
        changed=False,
        **kw,
    )


class LocalRoutes(unittest.TestCase):
    def test_mirrored_clearance(self):
        grid = np.zeros((17, 27), np.float32)
        grid[3:10, :14] = 1.0
        for view, side in ((grid, 1), (grid[:, ::-1], -1)):
            self.assertLess(_path(view, side)[0], _path(view, -side)[0])
        self.assertIsNone(passages(np.zeros((1080, 1920, 3), np.uint8)))

    def test_launch_and_missing_update(self):
        for p, x, key, sec in [(RAIL, 765, "wa", 0.7), (GATE, 1042, "d", 0.4)]:
            nav = Navigator()
            nav.tick(field(p, 0, x))
            self.assertEqual(nav.tick(field(p, 0.15, x)).key, key)
            self.assertEqual(nav.tick(field(p, 0.15, x)).kind, "wait")
            self.assertEqual(nav.tick(field(p, 0.15 + sec, x)).key, "w")

    def test_no_early_bypass_on_progress(self):
        n = Navigator()
        for i in range(14):
            n.tick(field(CORNER, i * 0.17, 950, 21 - i * 0.56))
            self.assertIsNone(n.wall)

    def test_corner_and_new_baseline(self):
        nav = Navigator()
        seq = [nav.tick(field(CORNER, k * 0.25, 836, 27.1)).key for k in range(5)]
        self.assertEqual(seq[-1], "sd")
        self.assertEqual(nav.tick(field(CORNER, 1.50, 700, 30)).key, "wd")
        self.assertEqual(nav.tick(field(GATE, 2.21, 640, 29.8)).key, "w")
        # 明显向前，但横移后仍比起点远。
        self.assertEqual(nav.tick(field(GATE, 2.46, 655, 29.1)).key, "w")
        nav.tick(field(GATE, 2.72, 665, 28.1))
        self.assertIsNone(nav.wall)

    def test_compensate_before_switch(self):
        f = field(RAIL, 0, 765)
        route = LocalBypass(Place(f.targets[0], ()), f, 0, 40, "")
        total = dict.fromkeys(DRIVE_KEYS, 0.0)
        keys = []
        for k in range(80):
            # 即使识别耗时超过实按时长也不能把超时当成位移。
            # 回程横移有效，路标随向右实走时间向左滑动。
            f = field(
                RAIL,
                k * 0.41,
                765 - round(185 * total["d"]),
                drive=tuple(total.values()),
            )
            a = route.tick(f, f.targets[0], f.stamp)
            if route.switches and a.key == "w":
                self.assertGreaterEqual(route.offset, 0.50)
                self.assertIn("sd", keys)
                self.assertIn("d", keys)
                self.assertIn("wa", keys)
                return
            keys.append(a.key)
            total[a.key] += min(a.value, 0.27)
        self.fail("没有完成换边")

    def test_interrupts_and_roundtrip(self):
        for trigger in (
            dict(bars=((22, 30),)),
            dict(interact=True),
            dict(activate=True),
        ):
            nav = Navigator()
            nav.tick(field(GATE, 0, 1042))
            nav.tick(field(GATE, 0.2, 1042))
            self.assertIsNotNone(nav.wall)
            f = field(GATE, 0.4, 1042, drive=(0.0,) * 7, **trigger)
            self.assertEqual(f, Frame.unpack(asdict(f)))
            self.assertEqual(nav.tick(f).kind, "wait")
            self.assertIsNone(nav.wall)

    def test_continuous_diagonal_and_release(self):
        ctx = MagicMock()
        c = ctx.controller
        c.background_mode = False
        c.game_win.is_win_active = True
        ctx.run_context.is_context_running = True
        io = Controls(ctx)
        self.addCleanup(io.release)
        for key in ("d", "wd", "wd", "w"):
            io.apply(
                Action("move", "走", key=key, continuous=True, value=0.65),
                None,
                0,
                io.epoch,
            )
        self.assertEqual(
            c.method_calls,
            [
                call.move_d(press=True),
                call.move_w(press=True),
                call.move_d(release=True),
            ],
        )
        io.stop_forward()
        io.apply(
            Action("move", "退", key="sa", continuous=True, value=0.5),
            None,
            0,
            io.epoch,
        )
        token = io.forward
        c.game_win.is_win_active = False
        self.assertTrue(token.wait(1))
        with io.lock:
            c.move_s.assert_called_with(release=True)
            c.move_a.assert_called_with(release=True)
            self.assertGreater(io.travel()[DRIVE_KEYS.index("sa")], 0)
