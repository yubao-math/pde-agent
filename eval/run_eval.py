"""批量评测：把所有任务各跑 N 次，把指标写进 CSV。

用法：
    python eval/run_eval.py              # 每个任务跑 1 次
    python eval/run_eval.py --repeat 3   # 每个任务跑 3 次，取平均

为什么必须重复：
    模型有随机性（temperature > 0），同一个任务两次运行结果可能不同。
    只跑一次的 pass@1 是噪声，跑 3~5 次取平均才勉强能看。

输出：
    runs/eval.csv           每个任务一行（跨重复的统计）
    runs/eval_raw.csv       每次运行一行（原始记录，便于自己复核）
    runs/eval_summary.json  汇总指标

简历上要写的是：
    pass@1    第一次就通过的比率（跨任务、跨重复的平均）
    success   最终成功率（含重试）
    tries     平均尝试次数
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

# Windows 控制台默认是 GBK，中文容易乱码。这里统一成 UTF-8。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 让 eval/ 目录里也能 import 到项目根目录的模块
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import tasks  # noqa: F401,E402
from agent import solve_task  # noqa: E402
from tasks.base import TASKS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="批量评测")
    parser.add_argument("--repeat", type=int, default=1, help="每个任务重复几次（建议 3~5）")
    args = parser.parse_args()
    repeat = max(1, args.repeat)

    if config.MOCK:
        print("!!" * 30)
        print("!! 当前是 MOCK 模式：测的是任务里预置的代码，不是模型写的。")
        print("!! 这些数字不能当评测结果用。先设 $env:LLM_API_KEY 再重跑。")
        print("!!" * 30)
        print()

    print("模型：%s   每个任务重复 %d 次" % (config.LLM_MODEL, repeat))

    summary_rows = []
    raw_rows = []
    all_pass_at_1 = []
    all_success = []
    all_tries = []

    for tid, task in TASKS.items():
        per_run = []

        for r in range(1, repeat + 1):
            print("=" * 60)
            print("任务：%s（%s）  第 %d/%d 次" % (tid, task["title"], r, repeat))
            result = solve_task(task, verbose=True)
            per_run.append(result)

            first_ok = bool(result["attempts"]) and result["attempts"][0]["passed"]
            raw_rows.append(
                {
                    "task": tid,
                    "run": r,
                    "passed": int(result["passed"]),
                    "tries": result["tries"],
                    "pass_at_1": int(first_ok),
                    "order": "%.3f" % result["order"] if result["order"] == result["order"] else "",
                }
            )

        n = len(per_run)
        pass_at_1 = sum(1 for x in per_run if x["attempts"] and x["attempts"][0]["passed"]) / n
        success = sum(1 for x in per_run if x["passed"]) / n
        avg_tries = sum(x["tries"] for x in per_run) / n
        orders = [x["order"] for x in per_run if x["order"] == x["order"]]
        order_med = statistics.median(orders) if orders else float("nan")

        last_errors = per_run[-1]["attempts"][-1]["errors"] if per_run[-1]["attempts"] else {}
        finest = last_errors[max(last_errors)] if last_errors else float("nan")

        summary_rows.append(
            {
                "task": tid,
                "title": task["title"],
                "runs": n,
                "pass_at_1": "%.2f" % pass_at_1,
                "success": "%.2f" % success,
                "avg_tries": "%.2f" % avg_tries,
                "order": "%.3f" % order_med if order_med == order_med else "",
                "finest_error": "%.2e" % finest if finest == finest else "",
            }
        )

        all_pass_at_1.append(pass_at_1)
        all_success.append(success)
        all_tries.append(avg_tries)

    # ---- 写 CSV ----
    summary_path = config.RUNS_DIR / "eval.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "title", "runs", "pass_at_1", "success", "avg_tries", "order", "finest_error"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    raw_path = config.RUNS_DIR / "eval_raw.csv"
    with raw_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["task", "run", "passed", "tries", "pass_at_1", "order"]
        )
        writer.writeheader()
        writer.writerows(raw_rows)

    total = len(summary_rows)
    summary = {
        "mode": "mock" if config.MOCK else config.LLM_MODEL,
        "repeat": repeat,
        "tasks": total,
        "pass_at_1": round(sum(all_pass_at_1) / total, 4) if total else 0.0,
        "success": round(sum(all_success) / total, 4) if total else 0.0,
        "avg_tries": round(sum(all_tries) / total, 2) if total else 0.0,
    }
    json_path = config.RUNS_DIR / "eval_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("汇总（模型 %s，每任务 %d 次）：" % (config.LLM_MODEL, repeat))
    print("  任务数        %d" % summary["tasks"])
    print("  pass@1        %.1f%%" % (summary["pass_at_1"] * 100))
    print("  最终成功率    %.1f%%" % (summary["success"] * 100))
    print("  平均尝试次数  %.2f" % summary["avg_tries"])
    print("\n明细：%s" % summary_path)
    print("原始：%s" % raw_path)
    print("汇总：%s" % json_path)


if __name__ == "__main__":
    main()
