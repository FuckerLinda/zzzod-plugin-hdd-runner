"""屏幕读数与动作协议。离线回放无需导入游戏控制器。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, fields
from typing import Literal

Point = tuple[int, int]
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

    @classmethod
    def unpack(cls, raw: dict):
        d = dict(raw)
        d["targets"] = tuple(Target(**m) for m in d.get("targets", ()))
        for key in ("bars", "short_bars", "indicators"):
            d[key] = tuple(tuple(p) for p in d.get(key, ()))
        for k in ("finish", "talk", "briefing", "reward"):
            if d.get(k):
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
        "attack",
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


def click(note: str, pos: Point, wait: float = 0.65) -> Action:
    return Action("click", note, point=pos, wait=wait)
