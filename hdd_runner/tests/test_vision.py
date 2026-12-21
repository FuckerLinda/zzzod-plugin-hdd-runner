import unittest
from types import SimpleNamespace

import numpy as np

from ..schema import Word
from ..vision import (
    collect_targets,
    health_bars,
    highlighted,
    read_metres,
    scene_changed,
    scene_signature,
)


def box(x=470, y=518, score=0.92, name="0001-距离"):
    return SimpleNamespace(
        center=(x, y), score=score, detect_class=SimpleNamespace(class_name=name)
    )


class VisionTests(unittest.TestCase):
    def test_units(self):
        for s in ["8.7m", "８．７Ｍ", "8,7 米", "8.7 m"]:
            self.assertEqual(read_metres(s), 8.7)
        for s in ["55", "Lv.55", "1234m", "02:18", "5/9", "0m", "8.7秒"]:
            self.assertIsNone(read_metres(s))

    def test_metre_fusion(self):
        (t,) = collect_targets([box()], [Word("8.7m", 535, 519)])
        self.assertEqual((t.x, t.metres), (470, 8.7))
        self.assertEqual(collect_targets([], [Word("8.7m", 535, 519)])[0].x, 473)
        self.assertFalse(collect_targets([box(score=0.61)], []))

    def test_enemy_level_is_not_waypoint(self):
        for s in ["55", "Lv.55", "等级55", "55级"]:
            self.assertFalse(collect_targets([box()], [Word(s, 538, 523)]))

    def test_ignored_ui(self):
        self.assertFalse(
            collect_targets(
                [box(1603, 177), box(name="0002-未知")], [Word("9m", 1726, 200)]
            )
        )

    def test_highlight_gradient(self):
        img = np.zeros((1080, 1920, 3), dtype="uint8")
        img[384:436, 1015:1050, 0] = 225
        self.assertFalse(highlighted(img, 410))
        img[384:436, 1015:1340] = [230, 89, 17]
        self.assertTrue(highlighted(img, 410))
        self.assertFalse(highlighted(img, 800))

    def test_health_not_party(self):
        img = np.zeros((1080, 1920, 3), dtype="uint8")
        for x, y in ((358, 417), (320, 30), (1530, 229)):
            img[y : y + 7, x : x + 101] = [45, 237, 91]
            img[y : y + 17, x : x + 26] = [45, 237, 91]
        self.assertEqual(len(health_bars(img)), 1)

    def test_solid_green_light_is_not_a_health_bar(self):
        img = np.zeros((1080, 1920, 3), dtype="uint8")
        img[417:428, 358:459] = [110, 220, 60]
        self.assertFalse(health_bars(img))

    def test_green_to_yellow_health_bar(self):
        img = np.zeros((1080, 1920, 3), dtype="uint8")
        img[417:425, 358:459] = np.linspace([21, 220, 79], [189, 220, 47], 101)
        self.assertEqual(health_bars(img), [(408, 421)])

    def test_stuck_frame_ignores_central_character(self):
        img = np.zeros((1080, 1920, 3), dtype="uint8")
        s = scene_signature(img)
        img[425:650, 815:1115] = 200
        self.assertFalse(scene_changed(s, scene_signature(img)))
        img[325:790, 280:729] = 200
        self.assertTrue(scene_changed(s, scene_signature(img)))
