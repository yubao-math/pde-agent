"""任务 3：一维泊松方程（边值问题）。

和前面两个任务的本质区别：**没有时间推进**。
直接解一个线性方程组，所以收敛阶只由空间离散决定。

方程：-u_xx = pi^2 * sin(pi*x)
边界：u(0) = u(1) = 0
解析解：u(x) = sin(pi*x)

===== 你的作业 =====
下面 MOCK_GOOD 和 MOCK_BUG 里的 solve 还没写。
照提示补完，然后在 tasks/__init__.py 里加一行 import，再跑：

    python run.py --task poisson1d

验收标准：收敛阶 2.00，最细网格误差小于 1e-3，一次通过。
"""

import numpy as np

from tasks.base import register


def exact(x, t):
    """解析解。这个问题没有时间，t 参数只是为了和其他任务保持同一签名。"""
    return np.sin(np.pi * x)


# ---------------------------------------------------------------
# TODO 1：把 solve 补完
#
# 提示（照着做就行）：
#   1. dx = 1.0 / N，x = np.linspace(0, 1, N+1)
#   2. 内点 i = 1..N-1，方程是
#          -(u[i+1] - 2u[i] + u[i-1]) / dx**2 = f(x[i])
#      其中 f(x) = pi**2 * sin(pi*x)
#   3. 把内点写成矩阵形式 A * u_inner = b：
#          A = 三对角矩阵，主对角线 2/dx**2，上下对角线 -1/dx**2
#          b = f(x[1:-1])
#      组装可以用 np.diag：
#          A = np.diag(np.full(m, 2/dx**2)) + np.diag(np.full(m-1, -1/dx**2), 1) + np.diag(np.full(m-1, -1/dx**2), -1)
#      其中 m = N-1
#   4. u_inner = np.linalg.solve(A, b)
#   5. 拼回全长：u = np.zeros(N+1); u[1:-1] = u_inner
#   6. return x, u
# ---------------------------------------------------------------
MOCK_GOOD = '''
import numpy as np

def solve(N):                              # ①
    N = int(N)                             # ②
    dx = 1.0 / N                           # ③
    x = np.linspace(0.0, 1.0, N + 1)       # ④
    m = N - 1                              # ⑤

    main = np.full(m, 2.0 / dx**2)         # ⑥
    off  = np.full(m - 1, -1.0 / dx**2)    # ⑦
    A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)   # ⑧

    b = np.pi**2 * np.sin(np.pi * x[1:-1]) # ⑨

    u_inner = np.linalg.solve(A, b)        # ⑩

    u = np.zeros(N + 1)                    # ⑪
    u[1:-1] = u_inner                      # ⑫

    return x, u                            # ⑬
'''

# ---------------------------------------------------------------
# TODO 2：写一个"故意出错"的版本，用来演示 --bug
#
# 最简单的做法：复制上面的正确版本，把边界条件改错，
# 比如 u[0] 不设成 0，或者只用一阶差分。
# 只要它能让收敛阶掉下来、或者误差明显偏大就行。
# ---------------------------------------------------------------
MOCK_BUG = '''
import numpy as np

def solve(N):
    raise NotImplementedError("TODO: 请先写一个故意出错的版本")
'''

register(
    {
        "id": "poisson1d",
        "title": "一维泊松方程（边值问题）",
        "equation": "-u_xx = f(x)，其中 f(x) = pi^2 * sin(pi*x)",
        "params": "pi^2 ≈ 9.8696",
        "domain": "x in [0, 1]（边值问题，没有时间推进）",
        "bc": "u(0) = 0,  u(1) = 0（Dirichlet）",
        "ic": "无（这不是初值问题）",
        "t_final": 0.0,
        "ns": [20, 40, 80, 160],
        "target_order": 2,
        "tol": 1e-3,
        "stability_hint": (
            "这是边值问题，没有时间步长。出错时请检查三对角矩阵是否组装正确、"
            "边界点是否被排除在内点方程组之外。"
        ),
        "order_hint": (
            "这是椭圆型边值问题：二阶导数用中心差分离散，整体精度由空间步长决定。"
            "如果阶数只有一阶，检查是不是用了前向或后向差分，"
            "或者矩阵系数里的 dx^2 写成了 dx。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 空间网格数（正整数）\n"
            "    返回: (x, u)\n"
            "        x: 长度 N+1 的 numpy 数组，即 np.linspace(0, 1, N+1)\n"
            "        u: 长度 N+1 的 numpy 数组，是离散方程的解\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 空间区间 [0, 1]，均匀网格，共 N+1 个点\n"
            "- 用二阶中心差分离散二阶导数\n"
            "- 边界 u(0) = u(1) = 0 精确满足\n"
            "- 内点构成 (N-1) x (N-1) 的三对角线性方程组，用 np.linalg.solve 求解\n"
            "- 不要用迭代法，不要用 scipy\n"
            "- 返回 (x, u)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
