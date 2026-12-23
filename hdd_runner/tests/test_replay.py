import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..journal import Journal
from ..navigation import Mission
from ..replay import replay
from ..schema import Action, Frame, Options


class ReplayTests(unittest.TestCase):
    def test_probe_samples(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        for name, expected in (
            ("approach", ["fight"]),
            ("probe_score", ["attack", "special", "fight"]),
            ("probe_ultimate", ["attack", "special", "ultimate"]),
        ):
            rows = (docs / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()
            self.assertEqual(replay(rows, lambda _: None), 0)
            kinds = [json.loads(s)["action"]["kind"] for s in rows[1:]]
            self.assertEqual(
                [k for k in kinds if k in ("attack", "special", "ultimate", "fight")],
                expected,
            )

    def test_turn_noise_and_two_confirmed_waves(self):
        sample = Path(__file__).resolve().parents[1] / "docs" / "two_waves.jsonl"
        rows = sample.read_text(encoding="utf8").splitlines()
        log = []
        self.assertEqual(replay(rows, log.append), 0)
        fights = [idx for idx, row in enumerate(log) if "自动战斗 ·" in row]
        self.assertEqual(len(fights), 2)
        self.assertIn("沿路标连续前进", "".join(log[fights[0] : fights[1]]))
        noisy = [
            json.loads(row) for row in rows[1:] if json.loads(row)["reading"]["enemy"]
        ]
        self.assertGreaterEqual(len(noisy), 2)
        self.assertTrue(all(r["action"]["kind"] in ("turn", "move") for r in noisy))

    def test_sample(self):
        sample = Path(__file__).resolve().parents[1] / "docs" / "sample.jsonl"
        data = sample.read_text(encoding="utf-8").splitlines()
        out = []
        self.assertEqual(replay(data, out.append), 0)
        self.assertIn("已完成 1 项并退出结算", "\n".join(out))
        self.assertIn("点击挑战说明的确认", "\n".join(out))
        self.assertIn("点击结算完成（第 2 次）", "\n".join(out))
        d = json.loads(data[-1])
        d["action"]["kind"] = "fail"
        data[-1] = json.dumps(d)
        self.assertEqual(replay(data, out.append), 1)

    def test_only_twelve_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.zeros((18, 20, 3), np.uint8)
            j = Journal(root, Options(mode="resume"), 0.0)
            for i in range(20):
                j.add("field", i * 2, Frame(), Action("wait", str(i)), img)
            self.assertEqual(len(list(root.glob("*.jpg"))), 12)
            self.assertTrue((root / "frame_000019.jpg").exists())
            self.assertFalse((root / "frame_000000.jpg").exists())

    def test_resume_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = Options(mode="resume")
            j = Journal(Path(tmp), opt, 0.0)
            sim = Mission(opt)
            img = np.zeros((18, 20, 3), np.uint8)
            for t in range(6):
                f = Frame(hud=True, bars=((855, 412),), stamp=200 + t)
                if t == 3:
                    sim.paused()
                j.add("field", t, f, sim.tick(f, t), img, resumed=t == 3)
            with j.log.open(encoding="utf-8") as stream:
                self.assertEqual(replay(stream, lambda _: None), 0)
