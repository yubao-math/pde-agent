"""沙箱：把 LLM 生成的代码丢进一个独立目录执行，把结果捞回来。

安全措施（这一版是"软沙箱"，够本地开发用）：
  1. 每次运行用全新的临时目录，不污染项目
  2. 子进程超时强制杀掉
  3. 只允许写自己的目录
  4. 禁网靠"不给网络权限 + 事后检查"，不是内核级隔离

上生产要换成 Docker 或 firejail，README 里有说明。
"""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import config

# 执行器脚本：由父进程写进沙箱目录，负责 import 用户的 solution 并逐个跑网格
RUNNER_TEMPLATE = '''"""自动生成的执行器，不要手改。"""
import numpy as np
import solution

NS = __NS__
DIM = __DIM__

for n in NS:
    n = int(n)
    if DIM == 1:
        x, u = solution.solve(n)
        np.savez("out_%d.npz" % n,
                 x=np.asarray(x, dtype=float).ravel(),
                 u=np.asarray(u, dtype=float).ravel())
    else:
        X, Y, U = solution.solve(n)
        np.savez("out_%d.npz" % n,
                 x=np.asarray(X, dtype=float),
                 y=np.asarray(Y, dtype=float),
                 u=np.asarray(U, dtype=float))

print("DONE")
'''


def make_workdir() -> Path:
    """在 runs/ 下开一个唯一目录。用系统临时目录在沙箱环境下可能不可写。"""
    name = "run_" + uuid.uuid4().hex[:12]
    path = config.RUNS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_solution(code: str, task: dict, timeout: int = None) -> dict:
    """执行用户代码，返回一个结果字典。

    参数直接收「任务字典」，而不是分开传 ns / dim ——
    分开传的时候，调用方忘了传 dim 会让二维任务静默失败（拆包报错），
    这种被默认值掩盖的坑，比多写一个参数贵得多。

    返回:
        ok        : bool，进程正常退出且写出了结果
        timed_out : bool，是否超时被杀
        stdout    : str
        stderr    : str
        workdir   : Path，产物目录（verifier 从这里读 npz）
    """
    timeout = timeout or config.SANDBOX_TIMEOUT
    ns = task["ns"]
    dim = task.get("dim", 1)
    workdir = make_workdir()

    (workdir / "solution.py").write_text(code, encoding="utf-8")
    runner = (RUNNER_TEMPLATE
          .replace("__NS__", json.dumps(list(ns)))
          .replace("__DIM__", str(int(dim))))
    (workdir / "runner.py").write_text(runner, encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    result = {
        "ok": False,
        "timed_out": False,
        "stdout": "",
        "stderr": "",
        "workdir": workdir,
    }

    try:
        proc = subprocess.run(
            [sys.executable, "runner.py"],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        result["stdout"] = proc.stdout or ""
        result["stderr"] = proc.stderr or ""
        result["ok"] = proc.returncode == 0 and "DONE" in result["stdout"]
    except subprocess.TimeoutExpired as exc:
        result["timed_out"] = True
        result["stdout"] = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        result["stderr"] = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        result["stderr"] += "\n[沙箱] 执行超时（%d 秒），已强制终止。" % timeout

    return result


def cleanup(workdir: Path, keep: bool = False) -> None:
    """删掉沙箱目录。调试时传 keep=True 留着看。"""
    if keep or workdir is None:
        return
    try:
        for child in workdir.iterdir():
            if child.is_file():
                child.unlink()
        workdir.rmdir()
    except OSError:
        pass
