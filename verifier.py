"""验证器：这个项目的灵魂。

它判断"代码跑出来的东西对不对"的方式，不是问 LLM，而是算数学：
  1. 网格加密，看误差是不是按理论阶下降
  2. 绝对误差是否足够小
  3. 解里有没有 NaN / Inf

这就是你和 90% 的 agent 项目的区别。
"""

import math

import numpy as np

# 实测阶和理论阶允许差多少。太严会误杀，太松会放水。
# 0.5 的依据：一阶格式实测约 1.0，二阶约 2.0，两者相距 1.0，0.5 正好是中点。
# 由于容差是"分类边界"而不是"精度指标"，再小就会误杀正确的二阶解。
ORDER_TOL = 0.5

# 拟合优度下限。光看阶数会放过"混合阶"格式（比如内部二阶、边界一阶，
# 实测阶 1.6，仍在 0.5 的容差内）。这类解的误差不再是一条干净的直线，
# 表现为 R² 明显偏低。实测：所有正确解 R² >= 0.999996。
R2_MIN = 0.999


def _load_arrays(workdir, n):
    path = workdir / ("out_%d.npz" % int(n))
    if not path.exists():
        raise FileNotFoundError("沙箱里没有生成 out_%d.npz" % int(n))
    data = np.load(path)
    return data["x"], data["u"]


def compute_errors(task, workdir):
    """对每个网格数 N，算最大绝对误差。支持一维和二维。"""
    dim = task.get("dim", 1)
    errors = {}

    for n in task["ns"]:
        data = np.load(workdir / ("out_%d.npz" % int(n)))
        u = np.asarray(data["u"], dtype=float)

        if dim == 1:
            x = np.asarray(data["x"], dtype=float).ravel()
            ref = np.asarray(task["exact"](x, task["t_final"]), dtype=float).ravel()
        else:
            X = np.asarray(data["x"], dtype=float)
            Y = np.asarray(data["y"], dtype=float)
            ref = np.asarray(task["exact"](X, Y, task["t_final"]), dtype=float)

        if u.shape != ref.shape:
            raise ValueError(
                "形状不一致：u 是 %s，参考解是 %s" % (u.shape, ref.shape)
            )

        errors[int(n)] = float(np.max(np.abs(u - ref)))

    return errors


def fit_stats(errors):
    """用最细的三个网格点拟合 log(err) ~ -p * log(N)。

    返回 (p, R²)：
        p    收敛阶
        R²   拟合优度，衡量误差是不是一条干净的幂律。
             = 1 完美；低于 R2_MIN 说明不同网格上的误差不在同一条直线上。
    """
    ns = sorted(errors)
    if len(ns) < 3:
        return float("nan"), float("nan")

    use = ns[-3:]
    xs = np.array([math.log(n) for n in use])
    ys = np.array([math.log(errors[n] + 1e-300) for n in use])

    slope, intercept = np.polyfit(xs, ys, 1)

    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    return -float(slope), r2


def verify(task, run):
    """返回一个字典，说明这次跑得怎么样。

    kind 取值：timeout / runtime / shape / unstable / order / accuracy / ok
    """
    tol = task.get("tol", 1e-3)
    out = {
        "passed": False,
        "kind": "",
        "order": float("nan"),
        "r2": float("nan"),
        "errors": {},
        "tol": tol,
        "message": "",
    }

    if run["timed_out"]:
        out["kind"] = "timeout"
        return out
    if not run["ok"]:
        out["kind"] = "runtime"
        return out

    try:
        errors = compute_errors(task, run["workdir"])
    except FileNotFoundError as exc:
        out["kind"] = "runtime"
        out["message"] = str(exc)
        return out
    except ValueError as exc:
        out["kind"] = "shape"
        out["message"] = str(exc)
        return out
    except Exception as exc:  # noqa: BLE001 - 任何异常都归类为运行失败
        out["kind"] = "runtime"
        out["message"] = repr(exc)
        return out

    out["errors"] = errors

    if not all(math.isfinite(v) for v in errors.values()):
        out["kind"] = "unstable"
        return out

    ns = sorted(errors)
    out["order"], out["r2"] = fit_stats(errors)
    finest = errors[ns[-1]]
    out["finest_error"] = finest

    order_ok = math.isfinite(out["order"]) and abs(out["order"] - task["target_order"]) <= ORDER_TOL
    r2_ok = math.isfinite(out["r2"]) and out["r2"] >= R2_MIN
    error_ok = finest <= tol

    if not order_ok:
        if out["order"] < -0.2:
            # 误差随网格加密显著变大：真的发散了
            out["kind"] = "diverging"
        elif abs(out["order"]) < 0.3:
            # 误差几乎不随加密下降，但也没爆炸：解的是另一个方程
            out["kind"] = "wrong_problem"
        else:
            # 在收敛，只是阶数不够
            out["kind"] = "order"
    elif not r2_ok:
        # 阶数看着对，但误差不落在同一条直线上：混合阶
        out["kind"] = "irregular"
    elif not error_ok:
        out["kind"] = "accuracy"
    else:
        out["kind"] = "ok"
        out["passed"] = True
    return out


def diagnose(task, run, result):
    """把失败翻译成一句"下一步该改什么"。

    这段文字会被原样发回给模型，所以写得越具体，它改对得越快。
    这是整个项目里最值得反复打磨的地方。
    """
    kind = result["kind"]

    if kind == "timeout":
        hint = task.get(
            "timeout_hint",
            "常见原因：时间步长取得太小导致循环次数爆炸，或者写了死循环。",
        )
        return "执行超时。%s" % hint

    if kind == "runtime":
        stderr = (run.get("stderr") or "").strip()
        last = stderr.splitlines()[-1] if stderr else "（没有错误输出）"
        if "SyntaxError" in stderr:
            return "代码有语法错误，请检查缩进、括号和冒号。错误信息：" + last
        if "NameError" in stderr:
            return "用了未定义的变量或函数。检查拼写，函数名必须是 solve。错误信息：" + last
        if "ModuleNotFoundError" in stderr or "ImportError" in stderr:
            return "import 了不允许的库。只能使用 numpy 和标准库。错误信息：" + last
        if "IndexError" in stderr:
            return "数组越界。检查 x[1:-1] 这类切片的长度是否匹配。错误信息：" + last
        if result.get("message"):
            return "结果读不出来：" + result["message"]
        return "运行时出错：" + last

    if kind == "shape":
        return (
            "solve 返回的 x 和 u 长度对不上。约定是 x = linspace(0, L, N+1)，"
            "u 必须和 x 一样长。" + result.get("message", "")
        )

    if kind == "unstable":
        hint = task.get("stability_hint", "请检查时间步长是否满足稳定条件。")
        return (
            "解里出现 NaN 或 Inf —— 显式差分格式发散了。"
            + hint
            + " 另外确认边界条件在每一步都被重新施加。"
        )

    if kind == "diverging":
        ns = sorted(result["errors"])
        hint = task.get("stability_hint", "")
        return (
            "误差随网格加密反而变大（N=%d 时 %.2e，N=%d 时 %.2e），这不是精度不够，是根本不收敛。"
            "最常见的原因是格式不稳定或边界条件在内点更新后被漏施加。%s"
            % (ns[0], result["errors"][ns[0]], ns[-1], result["errors"][ns[-1]], hint)
        )

    if kind == "wrong_problem":
        return (
            "误差几乎不随网格加密下降（实测阶 %.2f），但也没有爆炸。"
            "这说明你的格式是收敛的，只是收敛到了错误的答案——"
            "通常是把方程的系数、右端项、或者边界条件写错了，"
            "等于在解另一个问题。请逐项核对：方程里的常数是否与题目一致、"
            "右端项 f 是否完整、边界值是否等于题目要求的值。"
            % result["order"]
        )

    if kind == "irregular":
        return (
            "收敛阶看着没问题（%.2f），但误差随网格的变化不是一条干净的直线"
            "（拟合优度 R² = %.5f，低于 %.3f）。这说明离散格式里有阶数不一致的部分——"
            "最常见的是内部点用了二阶格式、而边界处只做了一阶处理。"
            "请检查两条边界上的离散是否也达到二阶。"
            % (result["order"], result["r2"], R2_MIN)
        )

    if kind == "order":
        hint = task.get(
            "order_hint",
            "请检查离散格式的精度：空间和时间的截断误差阶数是否都达到了要求。",
        )
        return (
            "实测收敛阶 %.2f，但理论应为 %d 阶。%s"
            % (result["order"], task["target_order"], hint)
        )

    if kind == "accuracy":
        return (
            "收敛阶是对的，但最细网格上的绝对误差 %s 超过阈值 %s。"
            "通常是因为边界条件没有在每个时间步重新施加。"
            % (("%.2e" % result.get("finest_error", float("nan"))), ("%.2e" % result["tol"]))
        )

    return "未知问题，请检查代码。"
