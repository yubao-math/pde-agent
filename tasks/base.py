"""任务注册表。

每个任务是一个普通字典，最少包含这些字段：
    id            唯一标识
    title         中文名
    equation      方程
    params        参数
    domain        求解区域
    bc            边界条件
    ic            初值条件
    t_final       要求的输出时刻
    ns            用于收敛性分析的网格数列表（至少 3 个）
    target_order  理论收敛阶
    tol           最细网格上允许的最大绝对误差
    contract      必须实现的函数签名描述
    constraints   实现约束（写给模型看的）
    exact         f(x, t) -> 参考解
    mock_good     一份能通过的参考代码（mock 模式用）
    mock_bug      一份故意写错的代码（演示失败诊断用）
"""

TASKS = {}


def register(task):
    """把任务登记进来。同 id 会覆盖。"""
    if "id" not in task:
        raise ValueError("任务缺少 id 字段")
    TASKS[task["id"]] = task
    return task


def get_task(task_id):
    if task_id not in TASKS:
        raise KeyError("没有任务 %r，可选：%s" % (task_id, list(TASKS)))
    return TASKS[task_id]
