"""任务 2：一维波动方程。

和热方程的区别：时间上是二阶的，所以需要一个"上一步"的状态。
这也让它成为更好的测试题——模型很容易漏掉初速度的处理。

解析解：u(x, t) = cos(c * pi * t) * sin(pi * x)
"""

import numpy as np

from tasks.base import register

C = 1.0

# 注意：输出时刻不能选在解析解的极值点上，否则会发生超收敛，
# 测出来的阶数会比真实阶数高一阶（t=1.0 时 cos(pi*1)=-1 是极值）。
T_FINAL = 0.7


def exact(x, t):
    """解析解。u_t(x,0) = 0，所以是纯余弦驻波。"""
    return np.cos(C * np.pi * t) * np.sin(np.pi * x)


MOCK_GOOD = '''
import numpy as np

def solve(N):
    c = 1.0
    L = 1.0
    T = 0.7
    N = int(N)
    dx = L / N
    x = np.linspace(0.0, L, N + 1)
    dt = 0.4 * dx / c
    nt = int(np.ceil(T / dt))
    dt = T / nt
    r = (c * dt / dx) ** 2

    u0 = np.sin(np.pi * x)

    # 第 0 步
    u_prev = u0.copy()
    # 第 1 步：初速度为零，所以 u^1 = u^0 + 0.5 * r * 二阶差分(u^0)
    u = u0.copy()
    u[1:-1] = u0[1:-1] + 0.5 * r * (u0[2:] - 2.0 * u0[1:-1] + u0[:-2])
    u[0] = 0.0
    u[-1] = 0.0

    # 之后用 leapfrog 格式往前推
    for _ in range(1, nt):
        u_next = np.empty_like(u)
        u_next[1:-1] = 2.0 * u[1:-1] - u_prev[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u_prev, u = u, u_next

    return x, u
'''

MOCK_BUG = '''
import numpy as np

def solve(N):
    c = 1.0
    L = 1.0
    T = 0.7
    N = int(N)
    dx = L / N
    x = np.linspace(0.0, L, N + 1)
    # 故意的错误：CFL 数 c*dt/dx = 2 > 1，leapfrog 会指数发散
    dt = 2.0 * dx / c
    nt = int(np.ceil(T / dt))
    r = (c * dt / dx) ** 2

    u0 = np.sin(np.pi * x)
    u_prev = u0.copy()
    u = u0.copy()
    u[1:-1] = u0[1:-1] + 0.5 * r * (u0[2:] - 2.0 * u0[1:-1] + u0[:-2])
    u[0] = 0.0
    u[-1] = 0.0

    for _ in range(1, nt):
        u_next = np.empty_like(u)
        u_next[1:-1] = 2.0 * u[1:-1] - u_prev[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u_prev, u = u, u_next

    return x, u
'''

register(
    {
        "id": "wave1d",
        "title": "一维波动方程",
        "equation": "u_tt = c^2 * u_xx",
        "params": "c = 1.0（波速，常数）",
        "domain": "x in [0, 1],  t in [0, 1]",
        "bc": "u(0, t) = 0,  u(1, t) = 0（Dirichlet）",
        "ic": "u(x, 0) = sin(pi * x)，u_t(x, 0) = 0",
        "t_final": T_FINAL,
        "ns": [20, 40, 80, 160],
        "target_order": 2,
        "tol": 1e-3,
        "stability_hint": (
            "leapfrog 格式的 CFL 条件是 c*dt/dx <= 1，"
            "建议取 dt = 0.4 * dx / c。"
        ),
        "order_hint": (
            "这是双曲型方程：空间二阶导数用中心差分，时间也要二阶中心差分（leapfrog）。"
            "要注意第一步不能用 leapfrog，必须用初速度条件单独推出来；"
            "如果第一步退化成了一阶格式，整体阶数会被拖到一阶。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 空间网格数（正整数）\n"
            "    返回: (x, u)\n"
            "        x: 长度 N+1 的 numpy 数组，即 np.linspace(0, 1, N+1)\n"
            "        u: 长度 N+1 的 numpy 数组，是 t = 0.7 时刻的解\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 空间区间 [0, 1]，均匀网格，共 N+1 个点\n"
            "- 波速 c = 1.0\n"
            "- 时间步长取 dt = 0.4 * dx / c，其中 dx = 1.0 / N（满足 CFL 条件 c*dt/dx <= 1）\n"
            "- 时间推进到 T = 0.7，最后一步允许截断（用实际 nt 重新算 dt）\n"
            "- 空间二阶导数用中心差分\n"
            "- 时间二阶用中心差分（leapfrog），需要同时保存 u^n 和 u^(n-1) 两层\n"
            "- 第一步不能用 leapfrog，要用初速度条件推：u_t(x,0)=0 时，"
            "u^1 = u^0 + 0.5 * r * 二阶差分(u^0)，其中 r = (c*dt/dx)^2\n"
            "- 边界条件在每个时间步都要重新施加\n"
            "- 返回 (x, u)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
