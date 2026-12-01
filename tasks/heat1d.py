"""任务 1：一维热方程。

这是最简单的一个任务，用来把整条链路跑通。
解析解：u(x,t) = exp(-alpha * pi^2 * t) * sin(pi * x)
"""

import numpy as np

from tasks.base import register

ALPHA = 0.1


def exact(x, t):
    """解析解。verifier 用它当标准答案。"""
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

MOCK_BUG = '''
import numpy as np

def solve(N):
    alpha = 0.1
    L = 1.0
    T = 1.0
    N = int(N)
    dx = L / N
    x = np.linspace(0.0, L, N + 1)
    # 故意的错误：步长太大，显式格式不稳定
    dt = 2.0 * dx ** 2 / alpha
    nt = int(np.ceil(T / dt))
    r = alpha * dt / dx ** 2

    u = np.sin(np.pi * x)
    for _ in range(nt):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u[0] = 0.0
        u[-1] = 0.0
    return x, u
'''

register(
    {
        "id": "heat1d",
        "title": "一维热方程",
        "equation": "u_t = alpha * u_xx",
        "params": "alpha = 0.1（常数）",
        "domain": "x in [0, 1],  t in [0, 1]",
        "bc": "u(0, t) = 0,  u(1, t) = 0（Dirichlet）",
        "ic": "u(x, 0) = sin(pi * x)",
        "t_final": 1.0,
        "ns": [20, 40, 80, 160],
        "target_order": 2,
        "tol": 1e-3,
        "stability_hint": (
            "显式格式的稳定条件是 dt <= dx^2 / (2*alpha)，"
            "建议取 dt = 0.4 * dx**2 / alpha。"
        ),
        "order_hint": (
            "这是抛物型方程：空间二阶导数要用中心差分；"
            "时间步长必须与 dx^2 同阶，否则时间离散的一阶误差会把整体阶数拖到一阶。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 空间网格数（正整数）\n"
            "    返回: (x, u)\n"
            "        x: 长度 N+1 的 numpy 数组，即 np.linspace(0, 1, N+1)\n"
            "        u: 长度 N+1 的 numpy 数组，是 t = 1.0 时刻的解\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 空间区间 [0, 1]，均匀网格，共 N+1 个点\n"
            "- 时间步长取 dt = 0.4 * dx**2 / alpha，其中 dx = 1.0 / N\n"
            "- 时间推进到 T = 1.0，最后一步允许截断（用实际 nt 重新算 dt）\n"
            "- 空间二阶导数用中心差分 (u[i+1] - 2u[i] + u[i-1]) / dx**2\n"
            "- 边界条件在每个时间步都要重新施加\n"
            "- 返回 (x, u)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
