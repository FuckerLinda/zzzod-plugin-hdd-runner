"""可选本机诊断。记录决策和最多 12 张关键帧，仅保留最近一次启用诊断的记录。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import cv2


def save_still(folder: Path, name: str, img):
    """使用内存编码，兼容中文路径。"""
    folder.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    bgr[1043:, 1410:] = 0
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("截图编码失败")
    path = folder / name
    path.write_bytes(data.tobytes())
    return path


class Journal:
    def __init__(self, folder: Path, options, now):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = folder / "latest.jsonl"
        meta = {"stage": "start", "time": now, "options": asdict(options), "format": 5}
        self.log.write_text(
            json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self.serial = 0
        self.last = None
        self.last_img = -5.0
        for p in self.folder.glob("frame_*.jpg"):
            if re.fullmatch(r"frame_\d{6}\.jpg", p.name):
                p.unlink(missing_ok=True)

    def add(self, stage, now, reading, a, img, resumed=False, search=None):
        sig = (stage, a.kind, a.note)
        record = {
            "stage": stage,
            "time": now,
            "reading": asdict(reading),
            "action": asdict(a),
        }
        if resumed:
            record["resumed"] = True
        if search is not None:
            record["search"] = search
        if (
            a.kind in ("fail", "done")
            or (search is not None and now - self.last_img >= 3)
            or (
                sig != self.last
                and (
                    getattr(reading, "short_bars", ())
                    or getattr(reading, "indicators", ())
                )
                and now - self.last_img >= 0.55
            )
            or (a.kind == "fight" and sig != self.last)
            or (a.kind == "click" and a.value > 0)
            or (sig != self.last and now - self.last_img > 1.4)
        ):
            self.last_img = now
            path = self.folder / f"frame_{self.serial:06d}.jpg"
            save_still(self.folder, path.name, img)
            record["image"] = path.name
            if self.serial >= 12:
                (self.folder / f"frame_{self.serial - 12:06d}.jpg").unlink(
                    missing_ok=True
                )
            self.serial += 1
        self.last = sig
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
