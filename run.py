"""命令行入口。

用法：
    python run.py                    # 跑默认任务（heat1d）
    python run.py --task heat1d      # 指定任务
    python run.py --bug              # 演示：第一次故意给错代码，看它怎么诊断重试
    python run.py --list             # 列出所有任务
"""

import argparse
import json
import sys

# Windows 控制台默认是 GBK，中文容易乱码。这里统一成 UTF-8。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config
import tasks  # noqa: F401  导入即注册所有任务
from agent import solve_task
from tasks.base import TASKS, get_task


def main():
    parser = argparse.ArgumentParser(description="PDE 数值实验 Agent")
    parser.add_argument("--task", default="heat1d", help="任务 id")
    parser.add_argument("--tries", type=int, default=config.MAX_TRIES, help="最多尝试次数")
    parser.add_argument("--bug", action="store_true", help="第一次故意用错误代码，演示诊断重试")
    parser.add_argument("--list", action="store_true", help="列出所有任务")
    args = parser.parse_args()

    if args.list:
        print("可用任务：")
        for tid, task in TASKS.items():
            print("  %-10s %s（理论 %d 阶）" % (tid, task["title"], task["target_order"]))
        return 0

    if config.MOCK:
        print("模式：MOCK（没有检测到 LLM_API_KEY，用的是任务里预置的代码，不是模型写的）")
        print('      想调用真实模型：先执行 $env:LLM_API_KEY="sk-你的key" 再重跑')
    else:
        print("模式：LLM %s" % config.LLM_MODEL)

    task = get_task(args.task)
    result = solve_task(task, max_tries=args.tries, bug_first=args.bug)

    out_path = config.RUNS_DIR / "last_run.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n运行记录已写入：%s" % out_path)

    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
