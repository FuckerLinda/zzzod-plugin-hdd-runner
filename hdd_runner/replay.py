"""离线重算诊断日志中的决策。没有输入设备、模型或宿主依赖。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .plan import Plan
from .schema import Frame, Menu, Options, Word


def decode_menu(d):
    raw = dict(d)
    for key in ("rows", "choices"):
        raw[key] = tuple(Word(**w) for w in raw.get(key, ()))
    for key in ("chapter", "combat"):
        if raw.get(key):
            raw[key] = Word(**raw[key])
    for key in ("next_btn", "deploy", "back", "home", "dismiss", "finish", "briefing"):
        if raw.get(key):
            raw[key] = tuple(raw[key])
    return Menu(**raw)


def replay(stream, write=print):
    records = (json.loads(line) for line in stream if line.strip())
    meta = next(records, None)
    if (
        not meta
        or meta.get("stage") != "start"
        or meta.get("format")
        not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    ):
        raise ValueError("请输入 HDD Runner 诊断日志 latest.jsonl")
    opt = Options.from_config(meta["options"])
    plan = Plan(opt, meta["time"])
    n = errors = 0
    last = None
    for n, rec in enumerate(records, 1):
        now = rec["time"]
        if rec.get("resumed"):
            plan.paused()
        if rec["stage"] == "menu":
            reading = decode_menu(rec["reading"])
        elif rec["stage"] == "field":
            # 旧记录没有各检测器的原始输出，只能复现其已合并的判定。
            if meta["format"] < 4 and rec["reading"].get("enemy"):
                rec["reading"]["contact"] = "旧记录"
            reading = Frame.unpack(rec["reading"])
        else:
            raise ValueError(f"第 {n + 1} 行的阶段无效")
        a = plan.tick(reading, now)
        if meta["format"] < 4:
            rec["action"].setdefault("continuous", False)
            rec["action"].setdefault("steer", 0.0)
        if meta["format"] < 13:
            rec["action"].setdefault("sprint", False)
        if meta["format"] == 1 and rec["action"]["note"] == "再次确认橙红高亮及名称":
            rec["action"]["note"] = "再次确认选中底色及名称"
        if (a.kind, a.note) != last:
            write(f"{now:7.2f}s  {a.kind:6}  {a.note}")
            last = a.kind, a.note
        if json.loads(json.dumps(asdict(a))) != rec["action"]:
            errors += 1
            write(f"第 {n + 1} 行决策有差异，原记录为 {rec['action']}")
    if n == 0:
        raise ValueError("日志内没有帧")
    write(f"离线复核了 {n} 帧，发现 {errors} 处差异。仅检查决策复现性。")
    if last[0] not in ("done", "fail"):
        write("日志在结束决策前中断。")
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path, help="调试目录中的 latest.jsonl")
    args = p.parse_args()
    try:
        with args.log.open(encoding="utf-8-sig") as stream:
            return int(bool(replay(stream)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
