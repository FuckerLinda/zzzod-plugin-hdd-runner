"""鸣徽、战况与退出时的 OCR 语义约束。全程不调用游戏控制器。"""

import unittest
from unittest.mock import MagicMock

import numpy as np

from ..field_panels import exit_question, hdd_list, loot_panel, pause_panel
from ..reader import Reader
from ..schema import Word


class FieldPanelTests(unittest.TestCase):
    def setUp(self):
        self.r = Reader(MagicMock())
        self.img = np.full((1080, 1920, 3), 65, np.uint8)
        self.r.hud = lambda img: (False, False)
        self.r._icon = lambda *args: None
        self.r.in_world = lambda img: False
        self.r.area = lambda img, screen, area, *args: self.box.get(area, [])
        self.box = {}
        self.r.text = lambda img, rect, *args: self.box.get(rect, [])

    def set_loot(self):
        self.box[(760, 115, 1150, 227)] = [Word("获得战利品", 960, 169)]
        self.box[(360, 685, 1560, 758)] = [Word("同类持有", 485, 719)]
        self.box[(603, 781, 1302, 924)] = [
            Word("确定1.00", 958, 816),
            Word("确定", 960, 846),
        ]

    def set_confirm(self, question):
        self.box[(640, 443, 1275, 696)] = [
            Word(question, 960, 524),
            Word("取消", 826, 627),
            Word("确认", 1129, 627),
        ]

    def test_loot_center_and_debug_labels(self):
        self.set_loot()
        self.assertEqual(loot_panel(self.r, self.img).loot, (960, 846))
        self.box[(360, 685, 1560, 758)] = []
        self.assertIsNone(loot_panel(self.r, self.img).loot)
        self.box[(760, 115, 1150, 227)] = [Word("选择鸣徽", 960, 169)]
        self.assertIsNone(loot_panel(self.r, self.img))

    def test_loot_with_alternative_or_purchase(self):
        for option in ("取消", "确认消耗", "选择", "购买"):
            self.set_loot()
            self.box[(603, 781, 1302, 924)].append(Word(option, 806, 846))
            self.assertTrue(loot_panel(self.r, self.img).blocked)

    def test_right_confirm_needs_exact_opposite_label_and_title(self):
        self.set_confirm("是否确认退出战斗？")
        self.assertEqual(self.r.recovery(self.img).exit_confirm, (1129, 627))
        self.box[(640, 443, 1275, 696)].pop(1)
        self.assertIsNone(exit_question(self.r, self.img, recovering=True).exit_confirm)
        for q in (
            "是否确认退出游戏？",
            "是否消耗电量？",
            "是否确认退出战斗并购买？",
            "是否重新开始？",
            "",
        ):
            self.set_confirm(q)
            self.assertTrue(self.r.recovery(self.img).blocked)

    def test_battle_menu_needs_context(self):
        exit_label = Word("退出战斗", 1725, 1028)
        self.assertIsNone(pause_panel(self.r, self.img, [exit_label]).exit_battle)
        self.box[(1375, 8, 1859, 96)] = [Word("战况", 1520, 52)]
        self.assertEqual(
            pause_panel(self.r, self.img, [exit_label]).exit_battle, exit_label.point
        )
        self.assertIsNone(pause_panel(self.r, self.img, [Word("重新开始", 1400, 1028)]))

    def test_hdd_footer_and_deploy_are_different(self):
        self.box["街区"] = [Word("街区", 313, 52)]
        self.box["下一步"] = [Word("下一步", 1706, 1029)]
        self.assertFalse(hdd_list(self.r, self.img).returned)
        self.box[(965, 985, 1550, 1068)] = [
            Word("关键敌情", 1116, 1029),
            Word("委托详情", 1410, 1029),
        ]
        self.assertEqual(hdd_list(self.r, self.img).returned, "HDD")
        self.box["下一步"] = []
        self.box["出战"] = [Word("出战", 1710, 1028)]
        self.assertIsNone(hdd_list(self.r, self.img))

    def test_black_screen_even_with_log_overlay(self):
        self.img[:] = 0
        self.img[756:, :524] = 255
        self.assertTrue(self.r.recovery(self.img).loading)
