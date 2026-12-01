"""Agent 主循环。

整个项目其实就这一个循环：

    生成代码 → 沙箱执行 → 数学验证 → 诊断失败 → 带着反馈重试

没有框架，没有魔法，150 行以内。
面试时你能在白板上把它画出来。
"""

import config
from llm import call_llm, extract_code
from sandbox import cleanup, run_solution
from verifier import diagnose, verify


def build_task_text(task):
    """把任务字典拼成一段给模型看的说明。"""
    return (
        "任务：%s\n\n" % task["title"]
        + "方程：%s\n" % task["equation"]
        + "参数：%s\n" % task["params"]
        + "区域：%s\n" % task["domain"]
        + "边界条件：%s\n" % task["bc"]
        + "初值条件：%s\n" % task["ic"]
        + "目标：求 t = %s 时刻的解。\n\n" % task["t_final"]
        + "必须实现这个函数（签名不能改）：\n%s\n\n" % task["contract"]
        + "实现约束：\n%s\n" % task["constraints"]
    )


def build_messages(task, history):
    """第一条是任务说明；之后每一轮把「上次的代码 + 诊断」接上去。"""
    messages = [{"role": "user", "content": build_task_text(task)}]
    for item in history:
        messages.append(
            {"role": "assistant", "content": "```python\n" + item["code"] + "\n```"}
        )
        messages.append(
            {
                "role": "user",
                "content": "上一版代码运行失败，问题如下：\n"
                + item["feedback"]
                + "\n\n请修正后重新输出完整代码，只输出一个 python 代码块。",
            }
        )
    return messages


def _describe(result):
    """把验证结果压成一行中文。"""
    kind = result["kind"]
    if kind == "ok":
        return "通过"
    if kind == "timeout":
        return "超时"
    if kind == "runtime":
        return "运行报错"
    if kind == "shape":
        return "输出形状不对"
    if kind == "unstable":
        return "数值发散"
    if kind == "diverging":
        return "不收敛"
    if kind == "wrong_problem":
        return "解错了方程"
    if kind == "irregular":
        return "收敛不干净"
    if kind == "order":
        return "收敛阶不达标"
    if kind == "accuracy":
        return "精度不足"
    return kind


def solve_task(task, max_tries=None, verbose=True, bug_first=False):
    """跑一个任务。

    bug_first=True 时，mock 模式下的第一次会给一份故意写错的代码，
    用来演示"失败 → 诊断 → 重试"这条路径。
    """
    max_tries = max_tries or config.MAX_TRIES
    history = []
    attempts = []

    for attempt in range(1, max_tries + 1):
        if verbose:
            print("\n── 尝试 %d/%d ─────────────────────────────" % (attempt, max_tries))

        messages = build_messages(task, history)

        if config.MOCK:
            use_bug = bug_first and attempt == 1
            mock_code = task["mock_bug"] if use_bug else task["mock_good"]
        else:
            mock_code = ""

        reply = call_llm(messages, mock_code=mock_code)
        code = extract_code(reply)

        if verbose:
            print("   代码长度：%d 字符" % len(code))

        run = run_solution(code, task)
        result = verify(task, run)
        feedback = "" if result["passed"] else diagnose(task, run, result)

        attempts.append(
            {
                "attempt": attempt,
                "code": code,
                "kind": result["kind"],
                "passed": result["passed"],
                "order": result["order"],
                "r2": result["r2"],
                "errors": result["errors"],
                "feedback": feedback,
                "workdir": str(run["workdir"]),
            }
        )

        if verbose:
            print("   执行：%s" % ("超时" if run["timed_out"] else ("成功" if run["ok"] else "失败")))
            print("   验证：%s" % _describe(result))
            if result["errors"]:
                parts = ["N=%d: %.2e" % (n, e) for n, e in sorted(result["errors"].items())]
                print("   误差：%s" % "  ".join(parts))
            if result["kind"] == "order":
                print("   实测阶：%.2f（理论 %d）" % (result["order"], task["target_order"]))
            if result["kind"] == "irregular":
                print("   实测阶：%.2f　拟合优度 R²：%.5f" % (result["order"], result["r2"]))
            if feedback:
                print("   诊断：%s" % feedback)

        if result["passed"]:
            cleanup(run["workdir"])
            if verbose:
                print("\n══ 结果：通过 ══")
                print("   尝试次数：%d" % attempt)
                print("   收敛阶：%.2f（理论 %d）" % (result["order"], task["target_order"]))
                print("   最细网格误差：%.2e" % result.get("finest_error", float("nan")))
            return {
                "task": task["id"],
                "passed": True,
                "tries": attempt,
                "order": result["order"],
                "attempts": attempts,
            }

        history.append({"code": code, "feedback": feedback})

    if verbose:
        print("\n══ 结果：失败 ══")
        print("   已用满 %d 次尝试，最后一次的诊断：" % max_tries)
        print("   " + (history[-1]["feedback"] if history else "（无）"))

    return {
        "task": task["id"],
        "passed": False,
        "tries": max_tries,
        "order": attempts[-1]["order"] if attempts else float("nan"),
        "attempts": attempts,
    }
