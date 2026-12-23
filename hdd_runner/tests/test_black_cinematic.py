"""黑底剧情识别：必须同时具备高黑屏比例和中央剧情文字。"""
from unittest import TestCase
from unittest.mock import MagicMock

import numpy as np

from ..reader import Reader
from ..schema import Word


class BlackCinematicTests(TestCase):
    def setUp(self):
        self.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.reader = Reader(MagicMock())
        self.ocr = {}
        self.reader.text = lambda img, rect, *args: self.ocr.get(rect, [])
        self.center = (480, 367, 1459, 734)

    def test_black_screen_with_centered_story_text_is_dialogue(self):
        self.ocr[self.center] = [
            Word("首领模样的人向前一步，按下了控制器。", 960, 450),
            Word("汉流塔重新开启，之前平息的以太激流再度坠落。", 960, 500),
            Word("单挑环节可以请一座塔来当外援吗？", 960, 550),
        ]
        frame = self.reader._black_cinematic(self.image)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.talk, (960, 561))
        self.assertTrue(frame.talk_key.startswith("black:"))

    def test_black_loading_without_story_text_is_not_clicked(self):
        self.assertIsNone(self.reader._black_cinematic(self.image))

    def test_non_black_scene_with_text_is_not_clicked(self):
        self.image[:] = 110
        self.ocr[self.center] = [Word("剧情文字足够长用于验证", 960, 500)]
        self.assertIsNone(self.reader._black_cinematic(self.image))
