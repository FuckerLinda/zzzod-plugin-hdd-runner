"""屏幕读数与动作协议。离线回放无需导入游戏控制器。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, fields
from typing import Literal

Point = tuple[int, int]
DRIVE_KEYS = ("w", "a", "d", "wa", "wd", "sa", "sd")
MODES = {
    "run": "从 HDD 自动执行一项委托",
    "resume": "接管已进入的战斗副本",
    "auto": "自动找未完成并出战",
}


def clean(text: str) -> str:
    return "".join(
        ch.lower() for ch in unicodedata.normalize("NFKC", text) if ch.isalnum()
    )


PREFIXES = ("攻坚战", "作战", "恶战", "拉力", "攻坚", "速战", "战斗委托")


def title_key(text: str) -> str:
    title = clean(text)
    for prefix in PREFIXES:
        if title.startswith(prefix):
            return title[len(prefix) :]
    return title


def configured_mode(cfg) -> str:
    """旧配置和设置面板使用同一映射。保留原来的指定标题。"""
    mode = cfg.get("mode", "auto")
    if mode == "select":
        return "run"
    if mode in ("inspect", "seek"):
        return "auto"
    return mode


@dataclass(frozen=True)
class Options:
    mode: str = "auto"
    chapter: str = ""
    mission: str = ""
    script: str = "全配队通用"
    dialogue: bool = True
    choice: str = "pause"
    diagnostics: bool = False
    limit: int = 600
    batch: int = 1
    other_chapters: bool = True
    search_seconds: int = 45
    bypass_seconds: int = 60
    show_map: bool = True

    @property
    def automatic(self) -> bool:
        return self.mode == "auto"

    @classmethod
    def from_config(cls, cfg):
        values = {f.name: cfg.get(f.name, f.default) for f in fields(cls)}
        values["mode"] = configured_mode(cfg)
        opt = cls(**values)
        if opt.choice not in ("pause", "first", "last"):
            raise ValueError("无效对话选项")
        if opt.mode not in MODES:
            raise ValueError("未知运行方式，请重新保存设置")
        if any(
            type(x) is not bool
            for x in (
                opt.dialogue,
                opt.diagnostics,
                opt.show_map,
                opt.other_chapters,
            )
        ):
            raise ValueError("开关配置格式异常")
        if type(opt.batch) is not int or not 1 <= opt.batch <= 10:
            raise ValueError("连续执行上限应在 1 至 10 之间")
        if not isinstance(opt.limit, int) or not 60 <= opt.limit <= 1800:
            raise ValueError("时限应在 60 至 1800 秒之间")
        if type(opt.search_seconds) is not int or not 15 <= opt.search_seconds <= 120:
            raise ValueError("单次搜索时限应在 15 至 120 秒之间")
        if type(opt.bypass_seconds) is not int or not 30 <= opt.bypass_seconds <= 120:
            raise ValueError("单次绕障时限应在 30 至 120 秒之间")
        if opt.mode == "run" and len(title_key(opt.mission)) < 2:
            raise ValueError("请在齿轮设置中填入委托完整名称")
        if not re.fullmatch(r"[^/\\:\x00]{1,100}", opt.script.strip()):
            raise ValueError("请填写一条龙中已有的战斗配置名")
        return opt


@dataclass(frozen=True)
class Word:
    text: str
    x: int
    y: int
    score: float = 1.0
    selected: bool = False
    band: int = 0
    badges: str = ""
    label: str = ""

    @property
    def progress(self) -> str:
        if self.label in ("全搜集", "全收集", "已完成", "已通关", "已达成"):
            return self.label
        if self.label in ("未开放", "未解锁", "锁定", "未开启"):
            return "锁定"
        if "亮" in self.badges:
            return "有进度"
        if self.label in ("未完成", "未通关") and "亮" not in self.badges:
            return "明确未完成"
        if self.badges == "灰灰灰" and not self.label:
            return "三灰候选"
        return "状态不明"

    @property
    def point(self) -> Point:
        return self.x, self.y


@dataclass(frozen=True)
class Menu:
    street: bool = False
    chapter: Word | None = None
    choices: tuple[Word, ...] = ()
    combat: Word | None = None
    rows: tuple[Word, ...] = ()
    next_btn: Point | None = None
    deploy: Point | None = None
    blocked: str = ""
    world: bool = False
    back: Point | None = None
    dismiss: Point | None = None
    home: Point | None = None
    escape: bool = False
    finish: Point | None = None
    victory: bool = False
    briefing: Point | None = None


@dataclass(frozen=True)
class Target:
    x: int
    y: int
    kind: str
    score: float
    metres: float | None = None


@dataclass(frozen=True)
class Passage:
    """两侧通行代价、起步横移格数、近处障碍占比，斜栏指向和箱体候选。"""

    left: float
    right: float
    left_slide: int
    right_slide: int
    left_risk: int
    right_risk: int
    rail: int
    box: bool
    opening: int = 0  # 身旁连续通道的优势，正为右、负为左，0 为看不清
    closed: bool = False  # 脚下与前方之间有连续横挡
    escape: int = 0  # -1 左，1 右，0 两侧也拥挤，先向后退出


@dataclass(frozen=True)
class Frame:
    hud: bool = False
    # 宿主的综合提示含模糊 OCR，只作诊断。进战必须另有证据。
    enemy: bool = False
    interact: bool = False
    targets: tuple[Target, ...] = ()
    failed: str = ""
    finish: Point | None = None
    talk: Point | None = None
    blocked: str = ""
    changed: bool = True
    advance: bool = False
    activate: bool = False
    briefing: Point | None = None
    victory: bool = False
    returned: str = ""
    reward: Point | None = None
    bars: tuple[Point, ...] = ()
    boss: bool = False
    contact: str = ""
    notice: str = ""
    stamp: float | None = None
    short_bars: tuple[Point, ...] = ()
    indicators: tuple[Point, ...] = ()
    loot: Point | None = None
    talk_key: str = ""
    exit_battle: Point | None = None
    exit_confirm: Point | None = None
    loading: bool = False
    combat_entry: Point | None = None
    alarm: str = ""
    alarm_checked: bool = True
    can_probe: bool = False
    sampled: float | None = None  # 本次截屏时的运行秒数，不含后续 OCR 耗时。
    approach: Point | None = None
    points: int | None = None
    score_hidden: bool = False
    special_ready: bool = False
    ultimate_ready: bool = False
    road: tuple[int, int, int] | None = None  # 左前、正前、右前的路面覆盖评分
    stairs: int | None = None  # 台阶候选中心的横坐标
    view: tuple[int, ...] = ()  # 绕障时比较人物两侧的背景

    passage: Passage | None = None
    lanes: tuple[int, ...] = ()  # 路面向远处延伸的评分，左至右五个方向
    drive: tuple[float, ...] = ()  # 截图时各组合键的累计实按秒数

    machines: tuple[tuple[int, int, int], ...] = ()  # 红色装置中心和发光环宽度
    beams: tuple[int, ...] = ()  # 仅供已锁定的机器短时跟随
    wall_flow: tuple[float, ...] = ()  # 左右背景的水平光流中位数（四分之一图像）
    canisters: tuple[tuple[int, int, int], ...] = ()  # 成组能量罐中心、环高
    wall_motion: bool | None = None  # 固定镜头下两侧背景是否移动，None 表示证据不足

    @classmethod
    def unpack(cls, raw: dict):
        d = dict(raw)
        if d.get("passage") is not None:
            d["passage"] = Passage(**d["passage"])
        d["targets"] = tuple(Target(**m) for m in d.get("targets", ()))
        for key in ("bars", "short_bars", "indicators", "machines", "canisters"):
            d[key] = tuple(tuple(p) for p in d.get(key, ()))
        for k in (
            "finish",
            "talk",
            "briefing",
            "reward",
            "loot",
            "exit_battle",
            "exit_confirm",
            "combat_entry",
            "approach",
            "road",
            "lanes",
            "beams",
            "view",
            "drive",
            "wall_flow",
        ):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)


@dataclass(frozen=True)
class Action:
    kind: Literal[
        "wait",
        "click",
        "drag",
        "move",
        "turn",
        "use",
        "transport",
        "escape",
        "space",
        "attack",
        "special",
        "ultimate",
        "fight",
        "stop",
        "done",
        "fail",
    ]
    note: str
    point: Point | None = None
    end: Point | None = None
    key: str = ""
    value: float = 0
    wait: float = 0.12
    continuous: bool = False
    steer: float = 0.0
    sprint: bool = False


def click(note: str, pos: Point, wait: float = 0.65) -> Action:
    return Action("click", note, point=pos, wait=wait)
