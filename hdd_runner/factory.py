"""按需加载业务逻辑，查看插件详情时不启动模型或游戏。"""

from one_dragon.base.operation.application.application_config import ApplicationConfig
from one_dragon.base.operation.application.application_factory import ApplicationFactory

from . import const


class RunnerFactory(ApplicationFactory):
    def __init__(self, ctx):
        super().__init__(const)
        self.ctx = ctx

    def create_config(self, instance_idx: int, group_id: str):
        return ApplicationConfig(const.APP_ID, instance_idx, group_id)

    def create_application(self, instance_idx: int, group_id: str):
        from .app import RunnerApp

        return RunnerApp(
            self.ctx, self.get_config(instance_idx, group_id), self.data_dir
        )
