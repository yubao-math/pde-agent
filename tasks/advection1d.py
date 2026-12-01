"""任务：一维线性对流方程（周期边界）。

方程比热方程还简单，但它是数值格式的经典陷阱：
  - 中心差分：对纯对流无条件不稳定（有限时间内表现为相位错误，阶数掉到 1）
  - 一阶迎风：稳定，但只有一阶精度，过不了
  - Lax-Wendroff：稳定且二阶，能过

所以想通过，模型必须同时解决稳定性和精度，不能用最顺手的那个。

注意：这个任务的网格是 **N 个点**（endpoint=False），因为首尾是同一个物理点。
周期边界靠 np.roll 实现，不能把两端都塞进数组。
"""

import numpy as np

from tasks.base import register

C = 1.0
T_FINAL = 0.3


def exact(x, t):
    """解析解：初始波形以速度 c 向右平移。"""
    return np.cos(2.0 * np.pi * (x - C * t))


MOCK_GOOD = '''
import numpy as np

def solve(N):
    c = 1.0
    T = 0.3
    N = int(N)
    dx = 1.0 / N
    x = np.linspace(0.0, 1.0, N, endpoint=False)
    dt = 0.4 * dx / c
    nt = int(np.ceil(T / dt))
    dt = T / nt
    nu = c * dt / dx

    u = np.cos(2.0 * np.pi * x)
    for _ in range(nt):
        up = np.roll(u, -1)
        um = np.roll(u, 1)
        u = u - 0.5 * nu * (up - um) + 0.5 * nu**2 * (up - 2.0 * u + um)
    return x, u
'''

MOCK_BUG = '''
import numpy as np

def solve(N):
    c = 1.0
    T = 0.3
    N = int(N)
    dx = 1.0 / N
    x = np.linspace(0.0, 1.0, N, endpoint=False)
    dt = 0.4 * dx / c
    nt = int(np.ceil(T / dt))
    dt = T / nt
    nu = c * dt / dx

    u = np.cos(2.0 * np.pi * x)
    # 故意的错误：一阶迎风，稳定但只有一阶精度
    for _ in range(nt):
        u = u - nu * (u - np.roll(u, 1))
    return x, u
'''

register(
    {
        "id": "advection1d",
        "title": "一维线性对流方程（周期边界）",
        "equation": "u_t + c * u_x = 0",
        "params": "c = 1.0（对流速度，常数）",
        "domain": "x in [0, 1] 周期，  t in [0, 0.3]",
        "bc": "周期边界：u(0, t) = u(1, t)",
        "ic": "u(x, 0) = cos(2*pi*x)",
        "t_final": T_FINAL,
        "ns": [20, 40, 80, 160],
        "target_order": 2,
        "tol": 1e-3,
        "stability_hint": (
            "对纯对流问题，中心差分是不稳定的，一阶迎风只有一阶精度。"
            "要同时满足稳定性和二阶精度，可以试 Lax-Wendroff、"
            "或 Lax-Friedrichs 再配合更高阶的修正。CFL 条件为 c*dt/dx <= 1。"
        ),
        "order_hint": (
            "这是对流方程，只有一阶空间导数，没有二阶导数。"
            "对流项必须用二阶且稳定的格式（例如 Lax-Wendroff）。"
            "一阶迎风虽然稳定，但精度只有一阶；中心差分空间上二阶，"
            "却会在解里引入非物理振荡。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 空间网格数（正整数）\n"
            "    返回: (x, u)\n"
            "        x: 长度 N 的 numpy 数组，即 np.linspace(0, 1, N, endpoint=False)\n"
            "        u: 长度 N 的 numpy 数组，是 t = 0.3 时刻的解\n"
            "    注意：周期边界，数组首尾不相邻的是同一个点，所以点数就是 N 而不是 N+1\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 空间区间 [0, 1]，周期边界，均匀网格 N 个点（不含重复端点）\n"
            "- 对流速度 c = 1.0\n"
            "- 时间推进到 T = 0.3\n"
            "- 必须达到二阶精度\n"
            "- 周期边界要正确实现（数组两端是相邻的物理点）\n"
            "- 返回 (x, u)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
