"""用像素形状和模拟 OCR 读数检查弹窗，不依赖游戏或玩家原图。"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

from ..reader import Reader
from ..schema import Word
from ..vision import briefing_badge, result_ribbon


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.r = Reader(MagicMock())
        self.by = 664
        self.text = {}
        self.r.text = lambda img, rect, *args: self.text.get(rect, [])

    def panel(self, title="限时挑战：实力派演技", by=664):
        self.by = by
        cv2.circle(self.img, (852, by), 16, (6, 211, 19), -1)
        cv2.line(self.img, (844, by - 1), (851, by + 5), (0, 0, 0), 3)
        cv2.line(self.img, (851, by + 5), (865, by - 8), (0, 0, 0), 3)
        self.text[(576, by - 43, 1344, by + 47)] = [Word("确认", 978, by)]
        self.text[(275, by - 274, 1645, by - 35)] = [Word(title, 962, by - 175)]

    def test_dark_band_and_round_badge(self):
        self.panel()
        self.assertEqual(briefing_badge(self.img), (852, 664))
        self.assertEqual(self.r._briefing(self.img).briefing, (978, 664))
        self.img[455:624] = 255
        self.assertIsNone(briefing_badge(self.img))

    def test_confirmation_cannot_stand_alone(self):
        self.panel("活动提示")
        self.assertTrue(self.r._briefing(self.img).blocked)
        self.img[:] = 0
        self.assertIsNone(self.r._briefing(self.img))

    def test_only_one_confirm(self):
        self.panel()
        self.text[(576, 621, 1344, 711)].append(Word("取消", 806, 665))
        result = self.r._briefing(self.img)
        self.assertTrue(result.blocked)
        self.assertIsNone(result.briefing)

    def test_banned_actions_not_confirmed(self):
        for title in (
            "挑战需要支付",
            "战斗失败，是否重试",
            "放弃委托",
            "是否退出挑战",
            "购买挑战次数",
            "确认消耗",
            "确定并出战",
        ):
            self.panel(title)
            self.assertTrue(self.r._briefing(self.img).blocked, title)

    def test_missing_title_waits(self):
        self.panel("")
        f = self.r._briefing(self.img)
        self.assertFalse(f.blocked or f.briefing)

    def test_small_crop_fallback(self):
        self.panel()
        self.text[(576, 621, 1344, 711)] = [Word("O确认", 968, 664)]
        self.text[(914, 633, 1045, 696)] = [Word("确认", 977, 665)]
        self.assertEqual(self.r._briefing(self.img).briefing, (977, 665))

    def test_separate_reward(self):
        self.panel("物品", 729)
        self.text[(820, 372, 1100, 478)] = [Word("获得", 959, 423)]
        f = self.r._briefing(self.img)
        self.assertEqual(f.reward, (978, 729))
        self.assertFalse(f.briefing)

    def test_ribbon_without_text_is_not_victory(self):
        self.img[48:77, 270:492] = (255, 200, 0)
        self.assertTrue(result_ribbon(self.img))
        self.assertIsNone(self.r._result(self.img, startup=True))

    def test_result_at_start_needs_success(self):
        self.text[(1488, 974, 1880, 1070)] = [Word("完成", 1700, 1028)]
        self.assertIsNone(self.r._result(self.img, startup=True))
        self.text[(35, 22, 1147, 96)] = [Word("MISSION COMPLETE", 375, 62)]
        f = self.r._result(self.img, startup=True)
        self.assertTrue(f.victory)
        self.assertEqual(f.finish, (1700, 1028))

    def test_failure_overrides_completion(self):
        self.text[(1488, 974, 1880, 1070)] = [Word("完成", 1700, 1028)]
        self.text[(35, 22, 1147, 96)] = [Word("MISSION FAILED", 375, 62)]
        self.assertTrue(self.r._result(self.img).failed)
        self.text[(35, 22, 1147, 96)] = [Word("MISSION COMPLETE", 375, 62)]
        self.text[(460, 817, 1468, 933)] = [Word("撤退", 830, 885)]
        self.assertTrue(self.r._result(self.img).failed)

    def test_only_success_can_use_exit(self):
        self.text[(1488, 974, 1880, 1070)] = [Word("退出", 1702, 1025)]
        self.assertTrue(self.r._result(self.img).blocked)
        self.text[(52, 375, 659, 620)] = [
            Word("总计用时", 151, 408),
            Word("完成委托", 155, 463),
        ]
        self.assertEqual(self.r._result(self.img).finish, (1702, 1025))

    def test_use_host_button_region_if_wide_ocr_misses(self):
        box = (1566, 1004, 1832, 1056)
        self.r.ctx.screen_loader.get_area.return_value = SimpleNamespace(rect=box)
        self.text[(35, 22, 1147, 96)] = [Word("MISSION COMPLETE", 375, 62)]
        self.text[box] = [Word("完成", 1698, 1027)]
        self.assertEqual(self.r._result(self.img, verify=True).finish, (1698, 1027))

    def test_crop_coordinates_offset(self):
        r = self.r
        r.ctx.screen_loader.get_area.return_value = SimpleNamespace(
            rect=SimpleNamespace(x1=120, y1=80),
            template_id="btn_close",
            template_sub_dir="menu",
        )
        r.ctx.tm.crop_and_match_template.return_value.max.center = SimpleNamespace(
            x=1248, y=147
        )
        self.assertEqual(r._icon(self.img, "菜单", "关闭", 0.85), (1368, 227))
