"""OneDragon 的 ZApplication 入口，每轮读一帧并交给单一决策器。"""

from __future__ import annotations

import time
from dataclasses import replace

from one_dragon.base.operation.operation_node import operation_node
from one_dragon.utils.log_utils import log
from zzz_od.application.zzz_application import ZApplication

from . import const
from .controls import Controls
from .journal import Journal, save_still
from .plan import Plan
from .reader import Reader
from .screen_regions import GameView
from .schema import Frame, Menu, Options


class RunnerApp(ZApplication):
    def __init__(self, ctx, config, folder):
        # 不接管登录或启动游戏。必须已打开游戏，第一次读取画面之前校验窗口。
        super().__init__(
            ctx=ctx,
            app_id=const.APP_ID,
            op_name=const.APP_NAME,
            timeout_seconds=24600,
            need_check_game_win=False,
        )
        self.config = config
        self.folder = folder
        self.io = Controls(ctx)
        self.mapper = None
        self.ready = False
        self.plan = None
        self.journal = None
        self.last_note = ""
        self.last_sensor = -1.0
        self.last_rows = None
        self.resumed = False

    def handle_init(self):
        self._close_map()
        super().handle_init()
        self.ready = False
        self.plan = None
        self.journal = None
        self.last_note = ""
        self.last_sensor = -1.0
        self.last_rows = None
        self.resumed = False

    def _begin(self):
        self.opt = Options.from_config(self.config)
        self.reader = Reader(self.ctx, self.opt.choice)
        self.game_view = GameView()
        self.reader.draw_map = self.opt.diagnostics
        self.reader.stop_forward = self.io.stop_forward
        self.account_dir = self.folder / f"account_{self.ctx.current_instance_idx:02d}"
        from zzz_od.application.battle_assistant.auto_battle_config import (
            get_auto_battle_op_config_list,
        )

        name = self.opt.script.strip()
        if name not in {
            item.value for item in get_auto_battle_op_config_list("auto_battle")
        }:
            raise ValueError("未找到战斗配置 " + name)
        self.ctx.lost_void.init_lost_void_det_model()
        self.ctx.auto_battle_context.init_auto_op(op_name=name, sub_dir="auto_battle")
        self.ctx.auto_battle_context.init_battle_context()
        start = self.operation_usage_time
        self.plan = Plan(self.opt, start)
        if self.opt.diagnostics:
            log.info("[HDD] 本地诊断目录 %s", self.account_dir.resolve())
            self.journal = Journal(self.account_dir, self.opt, start)
        if self.opt.show_map:
            try:
                from .minimap import MapOverlay

                self.mapper = MapOverlay()
                self.reader.draw_map = True
            except Exception:
                log.warning("[HDD] 当前环境无法显示通行图，继续执行", exc_info=True)
        self.ready = True

    def _close_map(self):
        if getattr(self, "mapper", None) is not None:
            self.mapper.close()
            self.mapper = None

    def _show_map(self, reading, a, epoch):
        if getattr(self, "mapper", None) is None:
            return
        try:
            mission = self.plan.mission
            if (
                not isinstance(reading, Frame)
                or not reading.hud
                or not mission
                or self.plan.retreat
                or a.kind in ("done", "fail")
                or self.io.epoch != epoch
                or self.ctx.run_context.is_context_pause
            ):
                self.mapper.hide()
                return
            self.mapper.push(
                self.ctx.controller.game_win.win_rect,
                self.reader.local_map,
                reading,
                a,
                mission.nav,
            )
        except Exception:
            log.warning("[HDD] 通行图更新失败，关闭显示，继续执行", exc_info=True)
            self._close_map()
            self.reader.draw_map = self.opt.diagnostics

    @operation_node(
        name="HDD 委托",
        is_start_node=True,
        mute=True,
        screenshot_before_round=False,
        node_max_retry_times=0,
    )
    def run_frame(self):
        try:
            return self._run_frame()
        except Exception as e:
            self.io.release()
            log.error("HDD 委托停止", exc_info=True)
            return self.round_fail(f"{type(e).__name__} · {e}")

    def _run_frame(self):
        if not self.ctx.is_game_window_ready:
            self.io.release()
            return self.round_fail("请先打开游戏并登录")
        if self.ctx.controller.background_mode:
            self.io.release()
            return self.round_fail("本插件需要关闭后台模式，使用前台键鼠")
        if not self.io.ready():
            self.io.release()
            if not self.ready and self.operation_usage_time < 6:
                return self.round_wait("请切回游戏窗口", wait=0.25)
            return self.round_fail("游戏不在前台，已停止")
        if not self.ready:
            self._begin()
            return self.round_wait("初始化完成", wait=0.18)
        if self.resumed:
            self.reader.reset_tracking()
        epoch = self.io.epoch
        img = self.screenshot()
        img, stamp = self.game_view.read(
            self.ctx.controller, img, self.last_screenshot_time
        )
        sampled = time.monotonic()
        drive = self.io.travel()
        if img is None or img.shape[:2] != (1080, 1920):
            raise ValueError("需要一条龙的 1920×1080 标准截图，请检查画面比例")
        now = self.operation_usage_time
        retreat = self.plan.retreat
        if retreat is not None:
            stage = "field"
            # 退出时不再走战斗、对话或启动页面逻辑。OCR 耗时也计入时限。
            reading = (
                Frame(loading=True)
                if retreat.expired(now)
                else self.reader.recovery(img)
            )
        elif self.plan.mission is None:
            stage = "menu"
            sel = self.plan.selector
            reading = self.reader.menu(
                img, sel.step, sel.opened, check_world=self.plan.can_travel
            )
            if reading.rows:
                self._log_rows(reading)
        else:
            stage = "field"
            # 战斗时每张截图喂给自动战斗。低频运行额外的场景分类，避免拖慢出招。
            if self.io.running and now - self.last_sensor < 0.30:
                if self.ctx.run_context.is_context_pause or self.io.epoch != epoch:
                    self.io.release()
                    return self.round_wait("中止旧画面动作", wait=0.2)
                if self.io.running and self.io.ready():
                    self.ctx.auto_battle_context.check_battle_state(img, stamp)
                else:
                    self.io.release()
                return self.round_wait(wait=self._frame_interval())
            self.last_sensor = now
            reading = self.reader.field(
                img,
                stamp,
                fighting=self.io.running,
                entering=not self.plan.mission.seen,
                leaving=self.plan.mission.leaving,
                probe=self.plan.mission.nav.search.probe.phase,
                bypass=self.plan.mission.nav.wall is not None,
            )
            if reading.road is not None or self.plan.mission.nav.wall is not None:
                reading = replace(reading, drive=drive)
            if self.plan.mission.nav.search.probe.phase:
                reading = replace(reading, sampled=now)
        if self.ctx.run_context.is_context_pause or self.io.epoch != epoch:
            self.io.release()
            return self.round_wait("中止旧画面动作", wait=0.2)
        if stage == "field":
            now = self.operation_usage_time
        a = self.plan.tick(reading, now)
        if a.kind != "move" or (a.key != "w" and not a.continuous):
            self.io.stop_forward()
        if a.note != self.last_note and a.note != "停镜复核路标和敌人":
            if a.kind == "fight" and self.plan.mission:
                log.info(
                    "[HDD] %s，触发依据为%s", a.note, self.plan.mission.fight_reason
                )
            else:
                log.info("[HDD] %s", a.note)
            self.last_note = a.note
        if (a.kind == "stop" or stage == "menu") and self.plan.mission is not None:
            self.reader.reset_tracking()
        if self.journal:
            mission = self.plan.mission
            search = (
                mission.nav.status(now) if mission and not mission.fighting else None
            )
            snapshot = None
            if (
                stage == "field"
                and mission
                and reading.hud
                and not retreat
                and self.reader.local_map is not None
            ):
                try:
                    from .minimap import Snapshot

                    snapshot = Snapshot.make(
                        self.reader.local_map, reading, a, mission.nav
                    )
                except Exception:
                    log.debug("[HDD] 未生成通行图快照", exc_info=True)
            self.journal.add(
                stage,
                now,
                reading,
                a,
                img,
                self.resumed,
                search=search,
                snapshot=snapshot,
            )
        self.resumed = False
        if (
            retreat
            and self.plan.retreat is retreat
            and a.kind != "fail"
            and retreat.expired(self.operation_usage_time)
        ):
            a = retreat.timeout()
        self._show_map(reading, a, epoch)
        if a.kind == "fail":
            self.io.release()
            if self.journal:
                path = save_still(self.account_dir, "last_error.jpg", img)
                log.info("[HDD] 停止时的截图 %s", path.resolve())
            return self.round_fail(a.note)
        if a.kind == "done":
            self.io.release()
            return self.round_success(a.note)
        if a.kind == "transport":
            self._travel(epoch)
        else:
            self.io.apply(a, img, stamp, epoch, sampled)
        delay = self._frame_interval() if a.kind == "fight" else a.wait
        if self.plan.retreat:
            delay = min(
                delay, max(0.0, self.plan.retreat.deadline - self.operation_usage_time)
            )
        return self.round_wait(a.note, wait=delay)

    def _travel(self, epoch):
        # 与一条龙“真·拿命验收”使用同一个地图传送操作。仅在大世界连续识别后调用。
        from zzz_od.operation.transport import Transport

        if not self.io.ready() or self.io.running or self.io.epoch != epoch:
            raise RuntimeError("已中止前往 HDD")
        op = Transport(self.ctx, "录像店", "HDD", wait_at_last=False)
        op.timeout_seconds = 85
        result = op.execute()
        if not result.success:
            raise RuntimeError("录像店 HDD 传送失败 · " + str(result.status))

    def _log_rows(self, m: Menu):
        rows = tuple((w.text, w.selected, w.progress) for w in m.rows)
        if rows != self.last_rows:
            self.last_rows = rows
            titles = [r.text for r in m.rows if r.score >= 0.78]
            if titles and titles != self.config.get("recent_titles", []):
                self.config.update("recent_titles", titles)
            log.info(
                "[HDD] %s",
                " / ".join(
                    ("★" if r.selected else "") + r.text + f"（{r.progress}）"
                    for r in m.rows
                ),
            )

    def _frame_interval(self):
        return min(
            0.10, max(0.01, float(self.ctx.battle_assistant_config.screenshot_interval))
        )

    def handle_pause(self):
        self.io.release()
        if getattr(self, "mapper", None) is not None:
            self.mapper.hide()
        if self.plan:
            self.plan.paused()
            self.resumed = True
        super().handle_pause()

    def after_operation_done(self, result):
        try:
            self.io.release()
        finally:
            self._close_map()
            super().after_operation_done(result)

    def execute(self):
        try:
            return super().execute()
        finally:
            self.io.release()
            self._close_map()
