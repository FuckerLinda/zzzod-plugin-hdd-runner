"""非战斗 HUD 下的鸣徽、战况和退出提示。只解析画面，不发送按键。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .schema import Frame, clean
from .vision import result_ribbon

if TYPE_CHECKING:
    from .reader import Reader


def loot_panel(r: Reader, img) -> Frame | None:
    """只领取已经获得的战利品。含卡片和确定按钮的选择页不能盲选。"""
    header = r.text(img, (760, 115, 1150, 227), 0.78)
    if not any(clean(w.text) == "获得战利品" and abs(w.x - 960) < 80 for w in header):
        return None
    buttons = r.text(img, (603, 781, 1302, 924), 0.72)
    found = [
        w.point
        for w in buttons
        if clean(w.text) in ("确定", "确认")
        and w.score >= 0.83
        and abs(w.x - 960) <= 65
        and 826 <= w.y <= 868
    ]
    if r.danger(header + buttons) or any(
        label in clean(w.text)
        for w in buttons
        for label in ("取消", "选择", "放弃", "花费", "消耗", "替换")
    ):
        return Frame(blocked="战利品页面存在其他操作，请手动核实")
    if len(found) == 1:
        # 整排检查，兼容数量和位置变化。忽略卡面关键词和画面左下角日志。
        row = r.text(img, (360, 685, 1560, 758), 0.76)
        if any("同类持有" in clean(w.text) for w in row):
            return Frame(loot=found[0])
    # 可能是动画中的半帧。不能退回到常规对话处理。
    return Frame()


def exit_question(r: Reader, img, *, recovering: bool) -> Frame | None:
    """完整提问和左右按钮必须同帧出现，单个“确认”没有确定含义。"""
    words = r.text(img, (640, 443, 1275, 696), 0.68)
    title = "".join(
        clean(w.text) for w in sorted(words, key=lambda w: w.x) if w.y < 580
    )
    buttons = [w for w in words if 590 <= w.y <= 670 and w.score >= 0.8]
    right = [
        w for w in buttons if clean(w.text) in ("确定", "确认") and 1055 <= w.x <= 1208
    ]
    left = [w for w in buttons if clean(w.text) == "取消" and 760 <= w.x <= 900]
    if title in ("是否确认退出战斗", "是否退出战斗"):
        if r.danger(buttons) or any(
            k in w.text
            for w in buttons
            for k in ("重试", "消耗", "购买", "花费", "支付")
        ):
            return Frame(blocked="退出确认上有其他操作，已停止")
        if len(right) == len(left) == 1 and abs(right[0].y - left[0].y) <= 16:
            return Frame(exit_confirm=right[0].point)
        return Frame(loading=True)
    if recovering and (
        r.danger(words)
        or any(clean(w.text) in ("确认", "确定", "取消") for w in buttons)
    ):
        return Frame(blocked="未确认是退出战斗提示，停止操作")
    return None


def pause_panel(r: Reader, img, bottom) -> Frame | None:
    exits = [
        w.point
        for w in bottom
        if clean(w.text) == "退出战斗" and w.score >= 0.81 and 1590 <= w.x <= 1840
    ]
    if len(exits) != 1:
        return None
    tabs = {clean(w.text) for w in r.text(img, (1375, 8, 1859, 96), 0.76)}
    if "战况" in tabs or r.button(img, "战斗-菜单", "按钮-重新开始", "重新开始"):
        return Frame(exit_battle=exits[0])
    return Frame(loading=True)


def hdd_list(r: Reader, img) -> Frame | None:
    """只识别带战斗委托专用底栏和返回入口的列表，不能只靠“下一步”判断。"""
    if not r.button(img, "HDD", "下一步", "下一步"):
        return None
    footer = {clean(w.text) for w in r.text(img, (965, 985, 1550, 1068), 0.75)}
    if {"关键敌情", "委托详情"}.issubset(footer) and (
        r.button(img, "HDD", "街区", "街区") or r._icon(img, "菜单", "返回", 0.80)
    ):
        return Frame(returned="HDD")
    return Frame(loading=True)


def retreat_frame(r: Reader, img) -> Frame:
    """退出时不执行剧情、搜索或战斗逻辑，HUD、黑屏和过渡页分开读。"""
    if r.hud(img)[0]:
        return Frame(hud=True)
    # 取中部，避免悬浮日志令过场黑屏看起来仍有可操作内容。
    if (img[140:935:8, 580:1690:8].max(axis=2) < 20).mean() > 0.99:
        return Frame(loading=True)
    modal = exit_question(r, img, recovering=True)
    if modal is not None:
        return modal
    bottom = r.text(img, (1488, 974, 1880, 1070), 0.74)
    pause = pause_panel(r, img, bottom)
    if pause is not None:
        return pause
    if result_ribbon(img) or any(clean(w.text) in ("完成", "退出") for w in bottom):
        result = r._result(img, verify=True)
        if result and (result.victory or result.blocked):
            return result
        # 主动撤出后也会弹出 MISSION FAILED。普通失败页仍交给人工处理。
        # 只接受统计页右下角的“完成”，绝不拿“重试”或“退出”代替。
        finish = [
            w.point
            for w in bottom
            if clean(w.text) == "完成" and 1640 <= w.x <= 1770 and 995 <= w.y <= 1055
        ]
        if len(finish) == 1 and not r.danger(bottom):
            title = "".join(
                clean(w.text) for w in r.text(img, (52, 375, 659, 620), 0.68)
            )
            stats = "".join(
                clean(w.text) for w in r.text(img, (1310, 200, 1720, 470), 0.70)
            )
            if "总计用时" in title and ("收集进度" in stats or "绳网等级" in stats):
                return Frame(failed="退出后的未完成结算", finish=finish[0])
        if not result or not result.failed:
            return Frame(loading=True)
    # 只把明确含战斗委托列表特征的 HDD 认作已经退出，排除编队和普通菜单。
    page = hdd_list(r, img)
    if page is not None:
        return page
    if r.button(img, "HDD", "街区", "街区"):
        if any("章" in w.text for w in r.area(img, "HDD", "章节显示", 0.73)):
            combat = r.button(img, "HDD", "委托区域", "战斗委托")
            if combat:
                return Frame(returned="HDD首页", combat_entry=combat)
        return Frame(loading=True)
    options = r.text(img, (460, 817, 1468, 933), 0.78)
    retreat = [w.point for w in options if clean(w.text) == "撤退" and w.x < 960]
    if len(retreat) == 1 and any(
        clean(w.text) in ("重播", "倒带", "重试") for w in options
    ):
        return Frame(exit_battle=retreat[0])
    if r.danger(options + bottom):
        return Frame(blocked="发现其他二次确认，停止退出操作")
    # 消耗、合成等弹窗的按钮位置通常低于战斗退出按钮。
    other = r.text(img, (575, 570, 1345, 811), 0.74)
    if r.danger(other) or any(
        clean(w.text) in ("确定", "确认", "取消", "暂不") for w in other
    ):
        return Frame(blocked="有其他弹窗待人工确认，停止退出操作")
    if r.in_world(img):
        return Frame(returned="街区")
    # 灰度过场左侧黑栏及底部加载提示。避开悬浮日志和 UID。
    scene = img[60:920:12, 720:1760:12]
    if (np.ptp(scene, axis=2) < 12).mean() > 0.97 and (
        img[420:710:8, 36:540:8].max(axis=2) < 25
    ).mean() > 0.9:
        return Frame(loading=True)
    if any(
        "nowloading" in clean(w.text) or "加载中" in w.text
        for w in r.text(img, (1180, 735, 1912, 1060), 0.67)
    ):
        return Frame(loading=True)
    return Frame()
