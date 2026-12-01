"""任务包。

新增任务只需要两步：
  1. 在 tasks/ 下新建一个 .py，调用 register({...})
  2. 在这里 import 一下（import 的目的就是执行那行 register）
"""

from tasks.base import TASKS, get_task

import tasks.heat1d  # noqa: F401  导入即注册
import tasks.wave1d  # noqa: F401  导入即注册
import tasks.poisson1d
import tasks.heat1d_bare  # noqa: F401  导入即注册
import tasks.advection1d  # noqa: F401  导入即注册
import tasks.poisson2d  # noqa: F401  导入即注册
import tasks.burgers1d  # noqa: F401  导入即注册

__all__ = ["TASKS", "get_task"]
