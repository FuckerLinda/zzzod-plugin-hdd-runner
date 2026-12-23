"""使用一条龙的弹出设置页。扫描候选保存在当前实例、当前组的应用配置里。"""

from one_dragon_qt.widgets.app_setting.app_setting_flyout import AppSettingFlyout
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QGridLayout
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    EditableComboBox,
    LineEdit,
    PushButton,
    SpinBox,
    StrongBodyLabel,
)
from zzz_od.application.battle_assistant.auto_battle_config import (
    get_auto_battle_op_config_list,
)

from .const import APP_ID, APP_NAME
from .schema import MODES, Options, configured_mode


class RunnerFlyout(AppSettingFlyout):
    def _setup_ui(self, layout):
        self.loading = True
        layout.setSpacing(10)
        layout.addWidget(StrongBodyLabel(APP_NAME))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(9)
        self.mode = ComboBox()
        self.mode.addItems(list(MODES.values()))
        self.mission = EditableComboBox()
        self.mission.setPlaceholderText("填写委托全名，或选最近识别的标题")
        self.chapter = LineEdit()
        self.chapter.setPlaceholderText("留空沿用当前章，如需切换填第二章间章")
        self.choice = ComboBox()
        self.choice.addItems(["停止，留给我选", "自动选第一项", "自动选最后一项"])
        self.script = ComboBox()
        self.batch = SpinBox()
        self.batch.setRange(1, 10)
        self.batch.setSuffix(" 项")
        self.limit = SpinBox()
        self.limit.setRange(60, 1800)
        self.limit.setSingleStep(60)
        self.limit.setSuffix(" 秒")
        self.search_seconds = SpinBox()
        self.search_seconds.setRange(15, 120)
        self.search_seconds.setSingleStep(5)
        self.search_seconds.setSuffix(" 秒")
        self.search_seconds.setToolTip(
            "丢失路标时会沿路冲刺、换向探路或停镜寻敌，可能试用普攻、特殊技和终结技。每次搜索最多试用一次终结技。"
            "确认路标或敌人后提前结束，仍受单关时限约束。"
        )
        self.bypass_seconds = SpinBox()
        self.bypass_seconds.setRange(30, 120)
        self.bypass_seconds.setSingleStep(5)
        self.bypass_seconds.setSuffix(" 秒")
        self.bypass_seconds.setToolTip(
            "局部网格寻路、换侧和后续沿墙探路共用这段时间。"
            "找到通路后提前结束。整关仍受单关时限约束。"
        )
        for i, (label, widget) in enumerate(
            (
                ("运行方式", self.mode),
                ("委托名称", self.mission),
                ("章节", self.chapter),
                ("战斗配置", self.script),
                ("单关时限", self.limit),
                ("单次搜索", self.search_seconds),
                ("单次绕障", self.bypass_seconds),
                ("连打上限", self.batch),
                ("多项对话", self.choice),
            )
        ):
            widget.setFixedWidth(296)
            grid.addWidget(BodyLabel(label), i, 0)
            grid.addWidget(widget, i, 1)
        layout.addLayout(grid)
        self.switches = {}
        for key, desc in (
            ("other_chapters", "本章无候选时搜索其他章节"),
            ("dialogue", "自动推进副本对话"),
            ("show_map", "在游戏右上角显示实时通行图"),
            ("diagnostics", "本地诊断，保存原图、通行图和运行记录"),
        ):
            cb = CheckBox(desc)
            self.switches[key] = cb
            layout.addWidget(cb)
            cb.toggled.connect(lambda on, k=key: self.save(k, on))
        self.open_dir = PushButton("打开截图目录")
        self.open_dir.clicked.connect(self._open_dir)
        layout.addWidget(self.open_dir)
        self.note = CaptionLabel()
        self.note.setWordWrap(True)
        self.note.setFixedWidth(365)
        layout.addWidget(self.note)
        self.mode.currentIndexChanged.connect(self._mode)
        self.mission.textChanged.connect(lambda s: self.save("mission", s.strip()))
        self.chapter.textChanged.connect(lambda s: self.save("chapter", s.strip()))
        self.script.currentTextChanged.connect(lambda s: self.save("script", s))
        self.choice.currentIndexChanged.connect(self._on_choice)
        self.switches["dialogue"].toggled.connect(self._enable_choice)
        self.limit.valueChanged.connect(lambda v: self.save("limit", v))
        self.search_seconds.valueChanged.connect(
            lambda v: self.save("search_seconds", v)
        )
        self.bypass_seconds.valueChanged.connect(
            lambda v: self.save("bypass_seconds", v)
        )
        self.batch.valueChanged.connect(lambda v: self.save("batch", v))
        self.chapter.textChanged.connect(lambda _: self._chapter_enabled())

    def _open_dir(self):
        try:
            path = (
                self.ctx.get_plugin_data_dir(APP_ID)
                / f"account_{self.ctx.current_instance_idx:02d}"
            ).resolve()
            path.mkdir(parents=True, exist_ok=True)
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                self.note.setText(str(path))
        except OSError as e:
            self.note.setText(str(e))

    def _chapter_enabled(self):
        auto = self.mode.currentIndex() == list(MODES).index("auto")
        self.switches["other_chapters"].setEnabled(
            auto and not self.chapter.text().strip()
        )

    def init_config(self):
        self.loading = True
        self.cfg = self.ctx.run_context.get_config(
            app_id=APP_ID,
            instance_idx=self.ctx.current_instance_idx,
            group_id=self.group_id,
        )
        d = Options()
        mode = configured_mode(self.cfg)
        self.mode.setCurrentIndex(list(MODES).index(mode) if mode in MODES else -1)
        self.chapter.setText(self.cfg.get("chapter", ""))
        self.mission.clear()
        self.mission.addItems(self.cfg.get("recent_titles", []))
        self.mission.setText(self.cfg.get("mission", ""))
        self.script.clear()
        names = [v.value for v in get_auto_battle_op_config_list("auto_battle")]
        script = self.cfg.get("script", d.script)
        if script not in names:
            names.insert(0, script)
        self.script.addItems(names)
        self.script.setCurrentText(script)
        choice = self.cfg.get("choice", "pause")
        if choice in ("pause", "first", "last"):
            self.choice.setCurrentIndex(("pause", "first", "last").index(choice))
        self.limit.setValue(self.cfg.get("limit", d.limit))
        self.search_seconds.setValue(self.cfg.get("search_seconds", d.search_seconds))
        self.bypass_seconds.setValue(self.cfg.get("bypass_seconds", d.bypass_seconds))
        self.batch.setValue(self.cfg.get("batch", d.batch))
        for key, cb in self.switches.items():
            cb.setChecked(self.cfg.get(key, getattr(d, key)))
        self._mode(self.mode.currentIndex())
        self.loading = False

    def _on_choice(self, index):
        if index >= 0:
            self.save("choice", ("pause", "first", "last")[index])

    def _enable_choice(self, checked):
        self.choice.setEnabled(self.switches["dialogue"].isEnabled() and checked)

    def _mode(self, index):
        if index < 0:
            return
        code = list(MODES)[index]
        self.save("mode", code)
        self.chapter.setEnabled(code != "resume")
        self.batch.setEnabled(code == "auto")
        self._chapter_enabled()
        self.mission.setEnabled(code == "run")
        self._enable_choice(self.switches["dialogue"].isChecked())
        self.switches["diagnostics"].setEnabled(True)
        self.note.setText(
            {
                "auto": "从常用菜单返回街区并前往 HDD。按未完成提示或三个灰标选关，使用当前编队，可能误选。",
                "run": "自动前往 HDD，按完整名称选关。使用当前编队，已通关的委托也可出战。",
                "resume": "直接接管当前副本、挑战说明或胜利结算，不会核验委托名称。",
            }[code]
            + " 自动确认挑战说明并退出胜利结算。设置自动保存。"
        )

    def save(self, key, value):
        if not self.loading:
            self.cfg.update(key, value)
