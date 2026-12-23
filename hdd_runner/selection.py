"""HDD 的每个点击都要用后续截图确认。没有模糊兜底或默认第一行。"""

from __future__ import annotations

from .schema import PREFIXES, Action, Menu, Options, Word, clean, click, title_key


def locate(rows: tuple[Word, ...], name: str) -> list[Word]:
    # 保留“真”“挑战”等关名细节。用户输入完整类型时也要求类型相符。
    needle = clean(name)
    typed = any(needle.startswith(p) for p in PREFIXES)
    return [
        r
        for r in rows
        if r.score >= 0.78
        and (clean(r.text) == needle if typed else title_key(r.text) == needle)
    ]


def eligible(r: Word) -> bool:
    return (
        r.score >= 0.80
        and clean(r.text).startswith(PREFIXES)
        and len(title_key(r.text)) >= 2
        and r.progress in ("三灰候选", "明确未完成")
    )


class Selector:
    def __init__(
        self, opt: Options, exclude=(), visited=(), after_result=False, *, skipped=()
    ):
        self.exclude = set(exclude)
        self.skipped = set(skipped)
        self.visited = set(visited)
        self.after_result = after_result
        self.current_chapter = ""
        self.next_chapter = ""
        self.chapter_sig = None
        self.duplicates = 0
        self.inconclusive = set()
        self.opt = opt
        self.step = "entry"
        self.opened = False
        self.chapter_tried = 0
        self.category_tries = 0
        self.scrolls = 0
        self.rewind = True
        self.same_page = 0
        self.signature = None
        self.retries = 0
        self.verified_y = None
        self.chosen = ""
        self.clicks = 0
        self.verify_click = False
        self.seen = []
        self.chapter_scrolls = 0

    def _later(self, reason: str, cap: int = 9):
        self.retries += 1
        if self.retries > cap:
            return Action("fail", reason + "，请检查当前页面及 OCR")
        return Action("wait", reason, wait=0.48)

    def tick(self, m: Menu) -> Action:
        if m.blocked:
            return Action("fail", m.blocked)
        if self.step in ("back", "browse", "switch"):
            return self._chapter_loop(m)
        if self.step == "deploy":
            if not m.deploy or m.next_btn:
                self.verify_click = False
                return self._later("未识别到编队页的出战按钮")
            if not self.verify_click:
                self.verify_click = True
                return Action("wait", "复核出战按钮", wait=0.35)
            self.step = "entering"
            return click("使用当前游戏编队出战", m.deploy, 0.85)
        if m.next_btn and m.rows:
            if (
                self.step == "entry"
                and self.opt.chapter.strip()
                and not self.after_result
            ):
                return Action("fail", "列表页不显示章节，请返回 HDD 首页或清空章节设置")
            typed = any(clean(r.text).startswith(PREFIXES) for r in m.rows)
            if not typed and self.step != "list":
                return self._later("未能确认战斗委托类型")
            self.step = "list"
            return self._list(m)
        if self.step == "list":
            self.verified_y = None
            return self._later("等待委托列表稳定")
        if self.step == "category":
            if m.combat and self.category_tries < 3:
                self.category_tries += 1
                return click("重新进入战斗委托", m.combat.point, 1.25)
            return self._later("等待战斗委托列表")
        return self._home(m)

    def _home(self, m: Menu) -> Action:
        want = clean(self.opt.chapter)
        if (
            not m.street
            and not (m.chapter and m.combat)
            and not (self.opened and m.choices)
        ):
            return self._later("请停在 HDD 章节首页或战斗委托列表")
        if want and self.opened and m.choices:
            matched = [
                w for w in m.choices if clean(w.text) == want and w.score >= 0.78
            ]
            if len(matched) == 1:
                self.opened = False
                self.chapter_tried += 1
                return click("切换至 " + matched[0].text, matched[0].point, 0.9)
            if self.chapter_scrolls >= 7 or len(matched) > 1:
                return Action("fail", "章节列表内没有找到唯一匹配，请核对章节文字")
            self.chapter_scrolls += 1
            a, b = (150, 326) if self.chapter_scrolls <= 2 else (326, 150)
            return Action("drag", "翻动章节列表", (1664, a), (1664, b), wait=0.65)
        if want and (not m.chapter or clean(m.chapter.text) != want):
            if self.opened:
                return self._later("等待章节下拉列表")
            if not (m.chapter and m.combat):
                return self._later("未能识别 HDD 首页的当前章节")
            if self.chapter_tried >= 2:
                return Action("fail", "切换后章节仍不相符")
            self.opened = True
            return click("展开章节列表", m.chapter.point)
        if m.combat:
            self.current_chapter = clean(m.chapter.text) if m.chapter else ""
            self.step = "category"
            self.retries = 0
            return click("进入战斗委托", m.combat.point, 1.25)
        return self._later("未找到战斗委托入口")

    def _list(self, m: Menu) -> Action:
        for r in m.rows:
            if r.text not in self.seen:
                self.seen.append(r.text)
        if self.opt.automatic:
            self.inconclusive.update(r.text for r in m.rows if r.progress == "状态不明")
            if not self.chosen:
                possible = [
                    r
                    for r in m.rows
                    if eligible(r)
                    and clean(r.text) not in self.exclude
                    and clean(r.text) not in self.skipped
                ]
                if not possible:
                    return self._scroll(m)
                target = min(possible, key=lambda r: (r.progress != "明确未完成", r.y))
                self.chosen = target.text
            matches = locate(m.rows, self.chosen)
        else:
            matches = locate(m.rows, self.opt.mission)
        if len(matches) > 1:
            return Action("fail", "同名委托不唯一，请保留类型前缀")
        if not matches:
            self.verified_y = None
            if self.chosen:
                return self._later("点击后委托名称消失，停止翻页")
            return self._scroll(m)
        row = matches[0]
        if self.opt.automatic and not eligible(row):
            self.verified_y = None
            return self._later("未完成标记发生变化，停止出战并等待复核", 2)
        if self.chosen and clean(self.chosen) != clean(row.text):
            return Action("fail", "选中的完整标题变化，停止出战")
        self.chosen = row.text
        if not row.selected or sum(r.selected for r in m.rows) != 1:
            self.verified_y = None
            if self.clicks >= 3:
                rows = " / ".join(r.text for r in m.rows if r.selected) or "无"
                return Action(
                    "fail",
                    f"目标高亮未确认，未点下一步。目标 {row.text}，底色覆盖 {row.band}%，识别到的选中行 {rows}",
                )
            self.clicks += 1
            pos = (row.point, (1340, row.y), (1090, row.y))[self.clicks - 1]
            return click("选中 " + row.text, pos, 0.75)
        if self.verified_y is None or abs(row.y - self.verified_y) > 12:
            self.verified_y = row.y
            return Action("wait", "再次确认选中底色及名称", wait=0.32)
        self.step = "deploy"
        self.retries = 0
        return click("已复核 " + row.text + "，下一步", m.next_btn, 1.15)

    def _scroll(self, m: Menu) -> Action:
        sig = tuple(clean(w.text) for w in m.rows)
        self.same_page = self.same_page + 1 if sig == self.signature else 0
        self.signature = sig
        if self.rewind and (self.same_page >= 1 or self.scrolls >= 10):
            self.rewind = False
            self.same_page = 0
        if self.scrolls >= 32 or self.same_page >= 2:
            if self.opt.automatic:
                if self.scrolls >= 32:
                    return Action("fail", "本章翻页已达上限，未确认列表末尾")
                if self.opt.chapter.strip() or not self.opt.other_chapters:
                    return self._empty()
                if not m.back:
                    return Action(
                        "fail", "本页未找到可出战的候选，未识别到 HDD 返回键，停止切章"
                    )
                self.step = "back"
                self.retries = 0
                return click(
                    "当前列表没有更多候选，返回 HDD 查找其他章节", m.back, 1.15
                )
            return Action(
                "fail",
                "未找到 " + self.opt.mission + "，已读到 " + " / ".join(self.seen[-8:]),
            )
        self.scrolls += 1
        a, b = (285, 770) if self.rewind else (760, 326)
        return Action(
            "drag",
            "回到列表上方" if self.rewind else "查找下一页",
            (1292, a),
            (1292, b),
            wait=0.68,
        )

    def _empty(self):
        msg = f"未发现更多可确认的候选，本轮已结算 {len(self.exclude)} 项"
        if self.skipped:
            msg += f"，已跳过 {len(self.skipped)} 个异常委托，未达到连打上限"
        if self.inconclusive:
            msg += f"，跳过 {len(self.inconclusive)} 个状态不明的标题"
        return Action("fail" if self.skipped and not self.exclude else "done", msg)

    def _chapter_loop(self, m: Menu) -> Action:
        if self.step == "back":
            if not m.chapter or m.next_btn or m.chapter.score < 0.78:
                return self._later("等待出现 HDD 章节名")
            current = clean(m.chapter.text)
            if self.current_chapter and self.current_chapter != current:
                return Action("fail", "返回后章节与此前不符，停止自动切章")
            self.visited.add(current)
            if len(self.visited) >= 16:
                return Action("fail", "章节检查达到上限")
            self.step = "browse"
            self.opened = True
            self.chapter_sig = None
            self.duplicates = self.chapter_scrolls = self.retries = 0
            self.rewind = True
            return click("展开章节，查找尚未扫描的章节", m.chapter.point)
        if self.step == "browse":
            items = [
                w
                for w in m.choices
                if w.score >= 0.8
                and "章" in w.text
                and 1508 <= w.x <= 1828
                and 104 <= w.y <= 372
            ]
            if not items:
                return self._later("未识别到章节列表")
            sig = tuple(clean(w.text) for w in items)
            for item in items:
                target = clean(item.text)
                if target in self.visited or sig.count(target) != 1:
                    continue
                self.next_chapter = target
                self.step = "switch"
                self.opened = False
                self.retries = 0
                return click("检查 " + item.text, item.point, 1.0)
            self.duplicates = self.duplicates + 1 if self.chapter_sig == sig else 0
            self.chapter_sig = sig
            if self.duplicates >= 2:
                if not self.rewind:
                    return self._empty()
                self.duplicates = 0
                self.rewind = False
            if self.chapter_scrolls >= 16:
                return Action("fail", "章节滚动超出上限，未确认末页")
            self.chapter_scrolls += 1
            a, b = (153, 314) if self.rewind else (314, 153)
            return Action("drag", "查找更多章节", (1664, a), (1664, b), wait=0.72)
        if (
            not m.chapter
            or m.chapter.score < 0.78
            or clean(m.chapter.text) != self.next_chapter
        ):
            return self._later("等待章节切换，不点击未核实的入口")
        if not m.combat:
            if self.retries < 3:
                return self._later("检查战斗委托入口")
            self.step = "back"
            self.current_chapter = self.next_chapter
            return self._chapter_loop(m)
        self.current_chapter = self.next_chapter
        self.step = "category"
        self.rewind = True
        self.signature = self.verified_y = None
        self.scrolls = self.same_page = self.category_tries = self.retries = 0
        return click("进入 " + m.chapter.text + " 的战斗委托", m.combat.point, 1.25)
