"""一条龙画面适配层，只读取当前帧，坐标均为一条龙的标准坐标。"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    from one_dragon.base.geometry.rectangle import Rect

from .field_panels import (
    exit_question,
    hdd_list,
    loot_panel,
    pause_panel,
    retreat_frame,
)
from .schema import Frame, Menu, Word, clean
from .landmarks import (
    alert_word,
    bubble_boxes,
    guide_point,
    interaction_pin,
    ring_position,
)
from .motion import ApproachTracker
from .beacon import red_machines
from .canister import energy_packs
from .road_vision import accessible_scores, corridor_scores, road_scores
from .ground import GroundHistory
from .local_grid import local_map
from .wall_vision import WallMotion, stair_x, view_sample
from .signals import direction_markers
from .vision import (
    badge_states,
    band_percent,
    briefing_badge,
    collect_targets,
    bar_groups,
    result_ribbon,
    scene_changed,
    scene_signature,
)


class Reader:
    def __init__(self, ctx, choice="pause"):
        self.ctx = ctx
        self.choice = choice
        self.previous = None
        self.last_hint = -10.0
        self.last_encounter = -10.0
        self.last_wide = -10.0
        self.bar_frames = 0
        self.last_distance = None
        self.last_hud = -10.0
        self.was_fighting = False
        self.ground = GroundHistory()
        self.draw_map = False
        self.local_map = None
        self.stop_forward = lambda: None
        self.advance_hint = False
        self.activate_hint = False
        self.alarm = ""
        self.near_until = -10.0
        self.last_damage = -10.0
        self.score_peak = None
        self.score_stamp = -10.0
        self.motion = ApproachTracker()
        self.wall_motion = WallMotion()
        self.normal_enabled = False

    def rect(self, screen: str, area: str) -> Rect:
        a = self.ctx.screen_loader.get_area(screen, area)
        if not a:
            raise ValueError(f"当前一条龙缺少识别区域 {screen} / {area}")
        return a.rect

    def text(self, img, rect, score=0.65):
        from one_dragon.base.geometry.rectangle import Rect

        if isinstance(rect, tuple):
            rect = Rect(*rect)
        entries = self.ctx.ocr_service.get_ocr_result_list(image=img, rect=rect)
        return sorted(
            (
                Word(str(r.data), int(r.center.x), int(r.center.y), float(r.confidence))
                for r in entries
                if r.data and r.confidence >= score
            ),
            key=lambda r: (r.y, r.x),
        )

    def area(self, img, screen, name, score=0.65):
        return self.text(img, self.rect(screen, name), score)

    def button(self, img, screen, name, label):
        words = self.area(img, screen, name, 0.76)
        return next((w.point for w in words if clean(w.text) == label), None)

    def template(self, img, tag, box, cut):
        from one_dragon.base.geometry.rectangle import Rect

        return (
            self.ctx.tm.crop_and_match_template(
                img, Rect(*box), "battle", tag, threshold=cut
            ).max
            is not None
        )

    def _marker(self, img, screen, area, binary=False):
        from one_dragon.base.screen.screen_utils import (
            FindAreaResultEnum,
            find_area,
            find_area_binary,
        )

        fn = find_area_binary if binary else find_area
        return fn(self.ctx, img, screen, area) == FindAreaResultEnum.TRUE

    def _icon(self, img, screen, name, cut):
        area = self.ctx.screen_loader.get_area(screen, name)
        if not area or not area.template_id:
            return None
        hit = self.ctx.tm.crop_and_match_template(
            img, area.rect, area.template_sub_dir, area.template_id, threshold=cut
        ).max
        if hit is None:
            return None
        # 宿主模板结果相对裁剪区，OCR 返回的则已是全图坐标。
        return int(hit.center.x + area.rect.x1), int(hit.center.y + area.rect.y1)

    def in_world(self, img):
        if self.hud(img)[0]:
            return False
        # 旧模板的默认阈值 0.50 会把结算页的奖励图标认成地图。
        if self._icon(img, "大世界", "地图", 0.82):
            return True
        if self._icon(img, "大世界-普通", "功能导览", 0.83) and (
            self._icon(img, "大世界-普通", "预备编队", 0.80)
            or self._icon(img, "大世界-普通", "快捷手册", 0.80)
        ):
            return True
        if self._icon(img, "大世界-勘域", "勘域-菜单", 0.83) and self._icon(
            img, "大世界-勘域", "功能导览", 0.8
        ):
            return True
        return self._marker(img, "大世界", "信息", True) or any(
            "星期" in w.text for w in self.area(img, "大世界", "星期", 0.77)
        )

    def _recover(self, img, street, back):
        from one_dragon.utils import cv2_utils

        if back:
            return Menu(street=bool(street), back=back, home=street)
        tabs = {clean(w.text) for w in self.text(img, (708, 140, 1636, 220), 0.79)}
        if len(tabs & {"目标", "日常", "训练", "作战", "战术"}) >= 2:
            return Menu(dismiss=(1760, 268))
        # 没有标准返回键时，先检查弹窗是否能取消，绝不点通用的「确认」。
        controls = self.text(img, (575, 570, 1345, 811), 0.74)
        cancel = [
            w.point
            for w in controls
            if clean(w.text) in ("取消", "暂不") and w.x < 1000
        ]
        center = self.text(img, (545, 248, 1380, 566), 0.69)
        content = "".join(clean(w.text) for w in center + controls)
        if any(
            k in content
            for k in (
                "登录",
                "登陆",
                "验证码",
                "账号密码",
                "切换账号",
                "其他账号",
                "扫码",
                "隐私政策",
                "进入游戏",
            )
        ):
            return Menu(blocked="请登录并进入游戏后再运行")
        if len(cancel) == 1:
            return Menu(dismiss=cancel[0])
        close = self._icon(img, "菜单", "关闭", 0.85)
        if close:
            return Menu(dismiss=close)
        if street:
            return Menu(street=True, home=street)
        if self._reward_title(img):
            return Menu(dismiss=(960, 914))
        if self.danger(center + controls):
            return Menu(blocked="当前弹窗需要人工确认，未代为操作")
        # 无返回键的普通子页才允许有限次 Esc。黑屏、载入及过场没有可操作的选项。
        words = self.text(img, (50, 812, 1880, 1054), 0.75)
        footer = "".join(clean(w.text) for w in words)
        if "nowloading" in footer or "加载中" in footer:
            return Menu()
        if "点击进入游戏" in footer or "登录" in footer:
            return Menu(blocked="请先进入游戏")
        if any(clean(w.text) in ("撤退", "重播", "倒带", "战斗失败") for w in words):
            return Menu(blocked="检测到失败或重试界面，不代为选择")
        options = self.area(img, "委托助手", "右侧选项区域", 0.83)
        leave = [
            w
            for w in options
            if clean(w.text)
            in ("再见", "离开", "不喝了", "先走了", "下次再说", "暂时不用")
        ]
        if len(leave) == 1:
            return Menu(dismiss=leave[0].point)
        # 普通单句对话有居中的姓名和台词。只推进正文，不选择多个选项。
        if not any(re.search(r"[一-鿿]", w.text) for w in options):
            names = self.area(img, "委托助手", "对话框标题", 0.85)
            body = self.rect("委托助手", "对话框内容")
            if (
                any(re.search(r"[一-鿿]", w.text) for w in names)
                and cv2_utils.is_in_gray_mask(img, rect=body)
                and not self.danger(words)
                and any(
                    857 <= w.y <= 963 and 500 <= w.x <= 1420 and len(clean(w.text)) >= 3
                    for w in words
                )
            ):
                return Menu(dismiss=(1020, 923))
        labels = (
            "详情",
            "返回",
            "筛选",
            "预览",
            "选择",
            "切换",
            "前往",
            "领取",
            "出战",
            "关闭",
            "排序",
            "退出",
            "设置",
            "取消",
            "挑战",
            "查看",
            "编辑",
            "展开",
            "替换",
        )
        footer_action = any(clean(w.text) in labels for w in words)
        panel_action = any(
            clean(w.text) in ("确认", "确定", "关闭", "取消") for w in controls
        )
        # 其他活动页可能只有标题和列表，没有标准返回模板。
        menu_words = [
            w
            for w in center + controls + words
            if w.score >= 0.84 and re.search(r"[一-鿿]{2}", w.text)
        ]
        return Menu(escape=footer_action or panel_action or len(menu_words) >= 4)

    def menu(self, img, step="entry", opened=False, check_world=False) -> Menu:
        if step == "deploy":
            b = self.button(img, "HDD", "出战", "出战")
            words = self.text(img, (565, 345, 1385, 757), 0.64)
            blocked = self.danger(words)
            return Menu(deploy=b, blocked=blocked)
        if check_world:
            prompt = self._briefing(img)
            if prompt:
                return Menu(
                    briefing=prompt.briefing,
                    blocked=prompt.blocked,
                    dismiss=prompt.reward,
                )
            if self.hud(img)[0]:
                return Menu(blocked="已在战斗中，请使用接管模式，不会自动放弃战斗")
            result = self._result(img, startup=True)
            if result:
                return Menu(
                    finish=result.finish,
                    victory=result.victory,
                    blocked=result.failed or result.blocked,
                )
        next_pos = self.button(img, "HDD", "下一步", "下一步")
        street = self.button(img, "HDD", "街区", "街区")
        back = self._icon(img, "菜单", "返回", 0.80)
        if next_pos:
            rows = self.area(img, "HDD", "副本区域", 0.68)
            marks = self.text(img, (1460, 174, 1624, 896), 0.66)
            rows = self.rows(img, rows, marks)
            return Menu(
                street=bool(street),
                next_btn=next_pos,
                rows=tuple(rows),
                back=back,
                home=street,
            )
        chapter_words = self.area(img, "HDD", "章节显示", 0.73)
        chapter = next((w for w in chapter_words if "章" in w.text), None)
        choices = ()
        if opened:
            choices = tuple(
                w for w in self.area(img, "HDD", "章节列表", 0.72) if "章" in w.text
            )
        combat = None
        if street or chapter:
            words = self.area(img, "HDD", "委托区域", 0.75)
            combat = next((w for w in words if clean(w.text) == "战斗委托"), None)
        if check_world and not (combat or choices):
            if not (street or back) and self.in_world(img):
                return Menu(world=True)
            return self._recover(img, street, back)
        return Menu(
            street=bool(street),
            chapter=chapter,
            choices=choices,
            combat=combat,
            back=back,
        )

    @staticmethod
    def rows(img, words, marks=()):
        lines = []
        for w in words:
            if not clean(w.text) or clean(w.text) in ("全搜集", "全收集", "已完成"):
                continue
            if lines and abs(lines[-1][-1].y - w.y) <= 23:
                lines[-1].append(w)
            else:
                lines.append([w])
        out = []
        for line in lines:
            line.sort(key=lambda w: w.x)
            y = round(sum(w.y for w in line) / len(line))
            band = band_percent(img, y)
            mark = "".join(clean(w.text) for w in marks if abs(w.y - y) <= 30)
            row = Word(
                "".join(w.text for w in line),
                line[-1].x,
                y,
                min(w.score for w in line),
                band >= 49,
                band,
                badge_states(img, y),
                mark,
            )
            out.append(row)
        return out

    @staticmethod
    def danger(words):
        s = "".join(clean(w.text) for w in words)
        if any(
            k in s
            for k in (
                "恢复电量",
                "补充电量",
                "消耗菲林",
                "确认消耗",
                "是否消耗",
                "退出战斗",
                "放弃委托",
                "确认退出",
                "重置进度",
                "退出委托",
                "放弃挑战",
                "确定并出战",
                "确认出战",
                "重新挑战",
                "退出游戏",
                "退出登录",
                "是否退出",
                "确认删除",
                "使用菲林",
            )
        ):
            return "发现消耗、购买或退出提示，请手动处理"
        return ""

    def hud(self, img):
        self.normal_enabled = False
        # 窗口裁切或缩放可能让菜单向左上偏移。保留原置信度和下方操作键复核。
        menu = self.template(img, "btn_menu", (24, 20, 162, 122), 0.78)
        if not menu:
            # 调试标注会覆盖菜单三道斜杠的一部分。辅以闪避和下方操作键双重校验。
            if not (
                self.template(img, "btn_menu", (58, 40, 142, 110), 0.60)
                and self.template(img, "btn_dodge", (1508, 916, 1613, 1018), 0.89)
            ):
                return False, False
        strip = (1403, 916, 1505, 1018)
        use = self.template(img, "btn_interact", strip, 0.85)
        attack = self.template(img, "btn_normal_attack", strip, 0.86)
        self.normal_enabled = attack and not use
        if not attack and not use:
            attack = self.template(img, "btn_ban_normal_attack", strip, 0.89)
        return (attack or use), use

    def _briefing(self, img) -> Frame | None:
        badge = briefing_badge(img)
        if badge is None:
            return None
        self.stop_forward()
        bx, by = badge
        buttons = self.text(img, (576, by - 43, 1344, by + 47), 0.69)
        confirm = [
            w
            for w in buttons
            if clean(w.text) in ("确认", "确定")
            and w.score >= 0.82
            and 918 <= w.x <= 1016
            and abs(w.y - by) <= 23
            and 84 <= w.x - bx <= 172
        ]
        if any(clean(w.text) in ("取消", "返回", "放弃", "暂不") for w in buttons):
            return Frame(blocked="弹窗含多个选项，请手动核实")
        if not confirm:
            # 大框容易把图标、按键提示与「确认」拼在一起。
            confirm = [
                w
                for w in self.text(img, (914, by - 31, 1045, by + 32), 0.82)
                if clean(w.text) in ("确认", "确定")
                and abs(w.y - by) <= 23
                and 84 <= w.x - bx <= 172
            ]
        if len(confirm) != 1:
            return None
        if by >= 700 and self._reward_title(img):
            return Frame(reward=confirm[0].point)
        words = self.text(img, (275, max(290, by - 274), 1645, by - 35), 0.61)
        danger = self.danger(words + buttons)
        if danger:
            return Frame(blocked=danger)
        # 标题与正文分行。说明正文中常有“离开范围”“重置计时”等任务规则。
        lines = [
            w
            for w in words
            if abs(w.x - 960) < 245
            and w.score >= 0.75
            and re.search(r"[一-鿿]", w.text)
        ]
        if not lines:
            return Frame()
        first_y = min(w.y for w in lines)
        title = "".join(clean(w.text) for w in lines if w.y - first_y <= 17)
        message = "".join(clean(w.text) for w in words)
        if any(
            term in message
            for term in (
                "是否",
                "确定要",
                "确认要",
                "确认离开",
                "确认放弃",
                "确认重置",
                "消耗电量",
                "消耗丁尼",
                "消耗体力",
                "花费",
                "等级过低",
                "队伍等级不足",
            )
        ) or any(
            k in title
            for k in (
                "是否",
                "消耗",
                "重试",
                "离开",
                "放弃",
                "撤退",
                "重置",
                "解锁",
                "退出",
            )
        ):
            return Frame(blocked="挑战说明中出现二次确认，请手动核实")
        if not any(
            k in title
            for k in (
                "挑战",
                "委托",
                "任务目标",
                "关卡",
                "作战",
                "战斗",
                "玩法说明",
                "特殊规则",
                "通关条件",
                "胜利条件",
                "作战目标",
            )
        ) and not self._scene_briefing(lines, words, first_y, by):
            return Frame(blocked="单按钮弹窗未识别为挑战说明，请手动核实")
        return Frame(briefing=confirm[0].point)

    @staticmethod
    def _scene_briefing(lines, words, first_y, button_y):
        """转场时标题可能只有关卡名。单绿勾、唯一确认和风险排查仍由上层完成。"""
        if not (605 <= button_y <= 695 and 105 <= button_y - first_y <= 205):
            return False
        heading = "".join(
            w.text
            for w in lines
            if w.y - first_y <= 17 and abs(w.x - 960) <= 135 and w.score >= 0.82
        )
        body = "".join(
            clean(w.text)
            for w in words
            if first_y + 23 <= w.y <= button_y - 40 and w.score >= 0.72
        )
        # 如“旷野之星：规模控制”。标题的冒号丢字时，改用完整关卡名校验。
        scene = bool(re.search(r"[一-鿿]{2,}\s*[:：]\s*[一-鿿]{2,}", heading))
        if not scene and clean(heading) != "旷野之星规模控制":
            return False
        if any(
            s in body
            for s in (
                "确认",
                "取消",
                "退出",
                "放弃",
                "重试",
                "重置",
                "消耗",
                "花费",
                "兑换",
                "购买",
            )
        ):
            return False
        return any(
            s in body
            for s in (
                "敌人",
                "敌方",
                "敌军",
                "速战速决",
                "消灭",
                "击败",
                "击退",
                "击破",
                "防守",
                "以骸",
            )
        )

    def _reward_title(self, img):
        return any(
            clean(w.text) in ("获得", "获得奖励") and abs(w.x - 960) < 90
            for w in self.text(img, (820, 372, 1100, 478), 0.83)
        )

    def _after_finish(self, img):
        # 先排除仍盖着的奖励和结算图层。新画面到达之后才结束这一关。
        overlay = self._briefing(img)
        if overlay is not None:
            return overlay
        result = self._result(img, verify=True)
        if result:
            return result
        if self._reward_title(img):
            return Frame(reward=(960, 914))
        street = self.button(img, "HDD", "街区", "街区")
        if self.button(img, "HDD", "下一步", "下一步") and (
            street or self._icon(img, "菜单", "返回", 0.80)
        ):
            return Frame(returned="HDD")
        if street and any(
            "章" in w.text for w in self.area(img, "HDD", "章节显示", 0.73)
        ):
            return Frame(returned="HDD")
        if street and self.button(img, "HDD", "委托区域", "战斗委托"):
            return Frame(returned="HDD")
        if self.in_world(img):
            return Frame(returned="街区")
        return Frame()

    def _result(self, img, *, verify=False, startup=False) -> Frame | None:
        bottom = self.text(img, (1488, 974, 1880, 1070), 0.74)
        finish = next((w.point for w in bottom if clean(w.text) == "完成"), None)
        leave = next((w.point for w in bottom if clean(w.text) == "退出"), None)
        retry = {"撤退", "重播", "倒带", "战斗失败", "挑战失败", "委托失败", "重试"}
        if startup and any("退出战斗" in w.text for w in bottom):
            return Frame(blocked="检测到战斗暂停菜单，请返回副本后使用接管模式")
        if not startup and not verify:
            # 角落里的宿主日志可能被看成多项对话。先确定是否已经手动返回列表。
            if "下一步" in "".join(
                clean(w.text) for w in sorted(bottom, key=lambda w: w.x)
            ):
                page = hdd_list(self, img)
                if page is not None:
                    return page
            pause = pause_panel(self, img, bottom)
            if pause is not None:
                return pause
        if startup and not (finish or leave or result_ribbon(img)):
            return None
        mid = self.text(img, (460, 817, 1468, 933), 0.71)
        if any(clean(w.text) in retry for w in mid + bottom):
            return Frame(failed="检测到失败或重试界面")
        if not (finish or leave or verify or result_ribbon(img)):
            return None
        upper = self.text(img, (35, 22, 1147, 96), 0.64)
        header = "".join(clean(w.text) for w in upper)
        victory = "missioncomplete" in header or "委托完成" in header
        if any(
            k in header for k in ("missionfail", "战斗失败", "委托失败", "挑战失败")
        ):
            return Frame(failed="挑战未成功，未确认完成")
        if not victory:
            # 避免把其他界面的同名按钮识别成已通关。兼容标题动画或 OCR 漏字。
            summary = "".join(
                clean(w.text) for w in self.text(img, (52, 375, 659, 620), 0.68)
            )
            victory = "总计用时" in summary and "完成委托" in summary
        if finish or leave or victory:
            top = "".join(
                clean(w.text) for w in self.text(img, (560, 94, 1375, 329), 0.65)
            )
            if "失败" in top:
                return Frame(failed="挑战未成功，未确认完成")
        if victory and not finish:
            # 鼠标悬停、UID 或动画可能影响大区域 OCR。只在成功页尝试小框复读。
            area = self.ctx.screen_loader.get_area("战斗画面", "战斗结果-完成")
            if area:
                words = self.text(img, area.rect, 0.71)
                finish = next((w.point for w in words if clean(w.text) == "完成"), None)
            if not finish:
                small = self.text(img, (1651, 996, 1755, 1056), 0.72)
                finish = next((w.point for w in small if clean(w.text) == "完成"), None)
        if victory:
            return Frame(victory=True, finish=finish or leave)
        if startup:
            return None
        if leave and not finish and not verify:
            return Frame(blocked="只识别到退出按钮，结果待人工确认")
        if finish:
            return Frame(finish=finish)
        return None

    def recovery(self, img) -> Frame:
        return retreat_frame(self, img)

    def _black_cinematic(self, img) -> Frame | None:
        """识别黑底剧情/过场：黑屏比例高且中央确有剧情文字才触发。

        只统计中央游戏画面，避开顶部 HUD、左下角插件日志和右下角宿主控件。
        纯黑加载页没有中央文字，不会被误当成可点击剧情。
        """
        import numpy as np

        h, w = img.shape[:2]
        if w < 1000 or h < 650:
            return None
        # 1920x1080 下约为 (260,130)-(1660,920)，按分辨率同比缩放。
        x1, x2 = int(w * 0.135), int(w * 0.865)
        y1, y2 = int(h * 0.12), int(h * 0.86)
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        dark_ratio = float(np.mean(gray <= 32))
        if dark_ratio < 0.78:
            return None

        # 剧情字幕位于画面中央；要求足够多的汉字，避免纯黑加载、转场误触。
        words = self.text(
            img,
            (int(w * 0.25), int(h * 0.34), int(w * 0.76), int(h * 0.68)),
            0.48,
        )
        message = "".join(clean(word.text) for word in words)
        han = sum("\u4e00" <= ch <= "\u9fff" for word in words for ch in word.text)
        if han < 8:
            return None
        key = hashlib.sha256(message.encode("utf-8")).hexdigest()[:16]
        return Frame(talk=(w // 2, int(h * 0.52)), talk_key="black:" + key)

    def outside(self, img, entering=False) -> Frame:
        from one_dragon.utils import cv2_utils

        panel = loot_panel(self, img) or exit_question(self, img, recovering=False)
        if panel is not None:
            return panel
        result = self._result(img)
        if result is not None:
            return result
        if entering:
            if self.button(img, "HDD", "确定并出战", "确定并出战"):
                return Frame(blocked="队伍等级或配置需要确认，请处理后用接管模式")
        cinematic = self._black_cinematic(img)
        if cinematic is not None:
            return cinematic
        body = self.rect("委托助手", "对话框内容")
        if not cv2_utils.is_in_gray_mask(img, rect=body):
            return Frame()
        lines = self.text(img, body)
        if not any(re.search(r"[\u4e00-\u9fff]", w.text) for w in lines):
            return Frame()
        options = [
            w
            for w in self.area(img, "委托助手", "右侧选项区域", 0.77)
            if re.search(r"[\u4e00-\u9fff]", w.text)
        ]
        danger = self.danger(options + lines)
        if danger:
            return Frame(blocked=danger)
        if len(options) > 1 and self.choice == "pause":
            return Frame(blocked="对话出现多个分支，请手动选择后接管")
        # 同一点击位置可以对应不同台词。只在诊断中保存可复现的摘要。
        message = "".join(clean(w.text) for w in lines + options)
        key = hashlib.sha256(message.encode("utf-8")).hexdigest()[:16]
        target = (
            options[-1 if self.choice == "last" else 0].point
            if options
            else (1020, 923)
        )
        return Frame(talk=target, talk_key=key)

    def _targets(self, img, stamp, probing=False):
        result = self.ctx.lost_void.detector.run(image=img, conf=0.55, run_time=stamp)
        words = []
        # 先取小窗读米数。每隔一段时间也查全区，覆盖检测器不认识的 HUD 样式。
        for d in [
            r for r in result.results if r.detect_class.class_name == "0001-距离"
        ][:3]:
            x, y = d.center
            if 105 < x < 1785 and 135 < y < 853 and not (x > 1490 and y < 340):
                # 距离可能在圆标正下方（约 50～65 像素），也可能在右侧。
                words += self.text(
                    img, (max(0, x - 86), y - 40, min(x + 200, 1920), y + 94), 0.60
                )
        targets = collect_targets(result.results, words)
        if not targets and not self.bar_frames:
            pin = interaction_pin(img)
            if pin:
                targets = (pin,)
        # 当模型不认识该关路标，下一帧仍要读米数才能通过连续两帧确认。
        # 只复用位置提示，每帧重新 OCR，不能将旧画面数值直接当成新证据。
        if not targets and self.last_distance:
            x, y = self.last_distance
            rect = (
                max(0, x - 155),
                max(120, y - 89),
                min(1920, x + 284),
                min(895, y + 89),
            )
            words = self.text(img, rect, 0.70)
            targets = collect_targets([], words)
        wide = []
        if (
            not targets
            and not (0 < self.bar_frames <= 3)
            and (
                # 停镜时相邻帧高度相似，降低大范围 OCR 频率。局部路标、F、气泡仍然逐帧查。
                stamp - self.last_wide >= (2.3 if probing else 0.85)
                or (self.alarm and not self.was_fighting)
            )
        ):
            self.last_wide = stamp
            wide = self.text(img, (132, 132, 1825, 855), 0.65)
            targets = collect_targets(result.results, wide)
        # 只复用本帧的 OCR 结果。上帧的敌袭喊话只能触发重读，不能充当第二帧。
        self.alarm = alert_word(wide) if not targets else ""
        if not (targets or self.alarm or self.bar_frames):
            for rect, tip in list(bubble_boxes(img))[:3]:
                x1, y1, x2, y2 = rect
                local = [
                    w for w in wide if x1 <= w.x < x2 and y1 <= w.y < y2
                ] or self.text(img, rect, 0.65)
                self.alarm = alert_word(local)
                if self.alarm:
                    break
                guide = guide_point(rect, tip, local, stamp <= self.near_until)
                if guide:
                    targets = (guide,)
                    break
        targets = tuple(ring_position(img, t) for t in targets)
        if any(t.metres is not None and t.metres <= 14 for t in targets):
            self.near_until = stamp + 4.0
        self.last_distance = next(
            ((t.x, t.y) for t in targets if t.metres is not None), None
        )
        return targets

    def reset_tracking(self):
        self.ground.clear()
        self.local_map = None
        self.motion.clear()
        self.wall_motion.clear()
        self.score_peak = None
        self.score_stamp = -10.0
        self.alarm = ""
        self.near_until = -10.0
        self.bar_frames = 0
        self.previous = self.last_distance = None
        self.last_hint = self.last_encounter = self.last_wide = -10.0
        self.advance_hint = self.activate_hint = False

    def _contact(self, stamp: float) -> str:
        """只拆解宿主在本次截图写入的状态。旧记录、模糊文字不代表受击。"""
        battle = getattr(self.ctx, "auto_battle_context", None)
        states = getattr(battle, "state_record_service", None)
        if states is None:
            return ""
        # 对应 CommonAgentStateEnum.LIFE_DEDUCTION_31/21 和 YoloStateEventEnum。
        hit = states.get_state_recorder("前台-血量扣减")
        if (
            hit is not None
            and hit.last_record_time == stamp
            and (hit.last_value or 0) > 0
        ):
            return "受击"
        for color in ("红光", "黄光"):
            state = states.get_state_recorder("闪避识别-" + color)
            if state is not None and state.last_record_time == stamp:
                return color
        return ""

    def _points(self, img):
        # 裁掉左侧喧响等级和下方 UPROAR，防止彩色面板合并为一行干扰 OCR。
        for w in self.text(img, (182, 150, 442, 206), 0.91):
            match = re.fullmatch(r"([0-9]{2,6})pts", clean(w.text))
            if match:
                return int(match[1])
        return None

    @staticmethod
    def _hidden(img):
        # 计分板有黑底和彩色或白色粗体字。没有读到数字但有底板时视为未知。
        plate = img[157:206, 205:421]
        dark = cv2.countNonZero(cv2.inRange(plate, (0, 0, 0), (45, 45, 45)))
        bright = 49 * 216 - cv2.countNonZero(
            cv2.inRange(plate, (0, 0, 0), (161, 161, 161))
        )
        return dark < 1200 and bright < 1100

    def _skills(self, img):
        # 与宿主角色状态检测使用相同的前台区域和阈值，只查询本帧，不取异步缓存。
        try:
            from zzz_od.auto_battle.agent_state.agent_state_checker import (
                check_cnt_by_color_range,
            )
            from zzz_od.game_data.agent import CommonAgentStateEnum as State

            special = (
                check_cnt_by_color_range(self.ctx, img, State.SPECIAL_31.value) > 0
            )
            ultimate = (
                check_cnt_by_color_range(self.ctx, img, State.ULTIMATE_31.value) > 0
            )
        except (ImportError, AttributeError):
            # 旧版宿主缺少状态接口时只试普攻。
            return False, False
        e = (1619, 916, 1721, 1018)
        q = (1727, 777, 1829, 879)
        return (
            special and not self.template(img, "btn_ban_special_attack", e, 0.82),
            ultimate
            and not self.template(img, "btn_ban_ultimate", q, 0.82)
            and self.template(img, "btn_ultimate_2", q, 0.72),
        )

    def _increasing_score(self, img, stamp):
        # 自动战斗期间，一次误读偏低不能令旧分数反复续战。
        if stamp - self.score_stamp < 0.80:
            return False
        self.score_stamp = stamp
        current = self._points(img)
        if current is None:
            return False
        old = self.score_peak
        self.score_peak = max(current, old or 0)
        return old is not None and old < current

    def _combat_contact(self, stamp):
        # 自动战斗异步写入上一帧状态。每个新受击事件只消费一次。
        battle = getattr(self.ctx, "auto_battle_context", None)
        states = getattr(battle, "state_record_service", None)
        hit = states.get_state_recorder("前台-血量扣减") if states is not None else None
        when = getattr(hit, "last_record_time", None)
        if (
            isinstance(when, (int, float))
            and 0 <= stamp - when <= 0.65
            and when > self.last_damage
            and (hit.last_value or 0) > 0
        ):
            self.last_damage = when
            return "受击"
        return ""

    def field(
        self,
        img,
        stamp,
        fighting=False,
        entering=False,
        leaving=False,
        probe="",
        bypass=False,
    ) -> Frame:
        self.local_map = None
        if fighting != self.was_fighting:
            self.reset_tracking()
            self.was_fighting = fighting
        if leaving:
            # 结算退场时只看结果，不能将后面的委托列表、奖励层当作对话。
            return self._after_finish(img)
        prompt = self._briefing(img)
        if prompt is not None:
            self.reset_tracking()
            return prompt
        live, use = self.hud(img)
        if not live or use:
            self.stop_forward()
        if not live:
            self.reset_tracking()
            if fighting and stamp - self.last_hud < 0.4:
                return Frame(hud=True, stamp=stamp)
            return self.outside(img, entering)
        self.last_hud = stamp
        sig = scene_signature(img)
        changed = scene_changed(self.previous, sig)
        self.previous = sig
        machines, beams = red_machines(img)
        bars, short_bars = bar_groups(img)
        boss = self.template(img, "boss_life", (1620, 16, 1720, 106), 0.89)
        # 初见血条时优先取下一帧，仍查模型路标和上一次的米数窗口。
        # 暂缓昂贵的大范围 OCR，避免没来得及复核就转走镜头。
        self.bar_frames = self.bar_frames + 1 if bars or short_bars or boss else 0
        if boss or len(bars) >= 2:
            self.stop_forward()
        enemy = False
        contact = notice = ""
        if fighting and not (use or bars or short_bars or boss):
            contact = self._combat_contact(stamp)
        if (
            not boss
            and not use
            and not fighting
            and stamp - self.last_encounter >= 0.72
        ):
            # 首次加载角色识别可能超过血条证据的有效期。优先复核短血槽，
            # 只采纳宿主已写入本帧的受击状态。线索消失或三帧仍未开战就恢复综合检测。
            # 定镜取样也优先保证连续帧率。此时仍查血条、场景、操作键与本帧已写入的状态。
            if probe or (short_bars and not bars and self.bar_frames <= 3):
                contact = self._contact(stamp)
                enemy = bool(contact)
            else:
                self.last_encounter = stamp
                enemy = bool(self.ctx.lost_void.check_battle_encounter(img, stamp))
                if enemy:
                    contact = self._contact(stamp)
        if not (bars or short_bars or boss or use) and stamp - self.last_hint >= 1.1:
            self.last_hint = stamp
            msg = "".join(
                clean(w.text) for w in self.text(img, (1310, 104, 1890, 376), 0.70)
            )
            self.advance_hint = any(
                t in msg
                for t in (
                    "前往下一个",
                    "继续前进",
                    "到达目标点",
                    "前往指定",
                    "前往目标",
                )
            )
            self.activate_hint = any(
                t in msg
                for t in (
                    "攻击装置",
                    "攻击以启动",
                    "攻击数据回收",
                    "攻击以激活",
                    "击打装置",
                )
            )
            notice = next(
                (
                    t
                    for t in (
                        "战斗开始",
                        "发现敌人",
                        "侦测到最后的敌人",
                        "将敌人推出指示范围",
                    )
                    if t in msg
                ),
                "",
            )
        # 寻路时同帧读路标和血条，偶发提示或单帧疑似血条不能抹掉路标。
        targets = (
            ()
            if use or (fighting and (bars or short_bars or boss))
            else self._targets(img, stamp, bool(probe))
        )
        indicators = ()
        if not (fighting or use or targets or bars or short_bars or boss):
            indicators = direction_markers(img)
        if (
            fighting
            and not (contact or targets or bars or short_bars or boss or use)
            and self._increasing_score(img, stamp)
        ):
            contact = "战斗得分上升"
        fresh = stamp - self.last_hint < 1.2
        walking = self.normal_enabled and not (
            fighting
            or use
            or bars
            or short_bars
            or boss
            or (fresh and self.activate_hint)
        )
        # “前往”提示允许探路，但沿用原规则禁止寻敌试射。
        can_probe = walking and not (targets or (fresh and self.advance_hint))
        road = stairs = passage = excluded = None
        lanes = ()
        view = ()
        marker = any(t.kind == "距离" for t in targets)
        if (
            walking
            and (not targets or marker)
            and not (probe or indicators or contact or self.alarm or notice)
        ):
            view = view_sample(sig)
            self.local_map = local_map(
                img, draw=self.draw_map, history=self.ground, stamp=stamp
            )
            passage = self.local_map.passage if self.local_map else None
            excluded = self.local_map.excluded if self.local_map else None
            road = road_scores(img, excluded)
            if not targets:
                lanes = corridor_scores(img, excluded)
            if self.local_map is not None:
                road, lanes = accessible_scores(self.local_map.reachable, road, lanes)
            if marker or bypass:
                if (
                    bypass
                    or road[1] < 45
                    or any(t.kind == "距离" and t.y < 308 for t in targets)
                ):
                    stairs = stair_x(img)
            if passage and passage.closed and stairs is None:
                road = (0, 0, 0)
        else:
            self.ground.clear()
            if self.draw_map:
                self.local_map = local_map(img, draw=True)
        canisters = energy_packs(img) if road is not None and not machines else ()
        if bypass and road is not None:
            motion = self.wall_motion.sample(img, stamp)
        else:
            self.wall_motion.clear()
            motion = None
        approach = points = None
        hidden = special = ultimate = False
        if can_probe and probe == "watch":
            approach = self.motion.sample(img, stamp)
        else:
            self.motion.clear()
        if can_probe and probe:
            points = self._points(img)
            hidden = points is None and self._hidden(img)
            special, ultimate = self._skills(img)
        return Frame(
            hud=True,
            wall_motion=motion,
            wall_flow=self.wall_motion.flow,
            canisters=canisters,
            machines=machines,
            beams=beams,
            road=road,
            lanes=lanes,
            stairs=stairs,
            view=view,
            passage=passage,
            can_probe=can_probe,
            approach=approach,
            points=points,
            score_hidden=hidden,
            special_ready=special,
            ultimate_ready=ultimate,
            alarm_checked=self.last_wide == stamp,
            enemy=enemy,
            contact=contact,
            alarm=self.alarm
            if not (fighting or use or targets or boss or bars or short_bars)
            else "",
            notice=notice,
            bars=bars,
            short_bars=short_bars,
            indicators=indicators,
            boss=boss,
            stamp=stamp,
            interact=use,
            targets=targets,
            changed=changed,
            advance=fresh and self.advance_hint,
            activate=fresh and self.activate_hint,
        )
