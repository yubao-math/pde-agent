"""任务：一维热方程（无提示版）。

和 heat1d 的方程、初值、精度要求**完全相同**，
区别只有一个：**不给任何实现提示**。

不给 dt 的公式，不说用什么差分格式，不说边界怎么处理。
模型必须自己判断该用什么格式、步长取多大才稳定。

这是用来检验"之前的 100% 是不是提示喂出来的"的对照实验。
"""

import numpy as np

from tasks.base import register

ALPHA = 0.1


def exact(x, t):
    return np.exp(-ALPHA * np.pi**2 * t) * np.sin(np.pi * x)


MOCK_GOOD = '''
import numpy as np

def solve(N):
    alpha = 0.1
    L = 1.0
    T = 1.0
    N = int(N)
    dx = L / N
    x = np.linspace(0.0, L, N + 1)
    dt = 0.4 * dx ** 2 / alpha
    nt = int(np.ceil(T / dt))
    dt = T / nt
    r = alpha * dt / dx ** 2

    u = np.sin(np.pi * x)
    for _ in range(nt):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u[0] = 0.0
        u[-1] = 0.0
    return x, u
'''

MOCK_BUG = MOCK_GOOD

register(
    {
        "id": "heat1d_bare",
        "title": "一维热方程（无提示版）",
        "equation": "u_t = alpha * u_xx",
        "params": "alpha = 0.1（常数）",
        "domain": "x in [0, 1],  t in [0, 1]",
        "bc": "u(0, t) = 0,  u(1, t) = 0（Dirichlet）",
        "ic": "u(x, 0) = sin(pi * x)",
        "t_final": 1.0,
        "ns": [20, 40, 80, 160],
        "target_order": 2,
        "tol": 1e-3,
        "stability_hint": "请自行判断所用格式的稳定性条件，并据此选择时间步长。",
        "order_hint": (
            "这是抛物型方程：空间二阶导数要用中心差分；"
            "时间步长要与 dx^2 同阶（显式格式），或者用二阶以上的隐式格式，"
            "否则时间离散的误差会把整体阶数拖到一阶。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 空间网格数（正整数）\n"
            "    返回: (x, u)\n"
            "        x: 长度 N+1 的 numpy 数组\n"
            "        u: 长度 N+1 的 numpy 数组，是 t = 1.0 时刻的解\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 空间区间 [0, 1]，均匀网格，共 N+1 个点\n"
            "- 时间推进到 T = 1.0\n"
            "- 必须达到二阶精度\n"
            "- 返回 (x, u)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
