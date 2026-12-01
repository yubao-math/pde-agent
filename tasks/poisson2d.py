"""任务：二维泊松方程（边值问题）。

和 poisson1d 的区别不是"多了一维"这么简单：
内点数从 N-1 变成了 (N-1)^2（N=64 时约 4000 个），
构造稠密矩阵会爆内存或超时，必须用迭代法。

解析解故意选成 x 和 y 不对称的：
    u = sin(pi*x) * sin(2*pi*y)
这样如果模型把数组行列搞反了，验证器能抓到。

方程：-(u_xx + u_yy) = f,  f = 5*pi^2 * sin(pi*x) * sin(2*pi*y)
边界：u = 0
"""

import numpy as np

from tasks.base import register


def exact(X, Y, t):
    """解析解。注意签名是 (X, Y, t)，比一维任务多一个坐标。"""
    return np.sin(np.pi * X) * np.sin(2.0 * np.pi * Y)


MOCK_GOOD = '''
import numpy as np

def solve(N):
    N = int(N)
    dx = 1.0 / N
    g = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")

    f = 5.0 * np.pi**2 * np.sin(np.pi * X) * np.sin(2.0 * np.pi * Y)
    b = dx**2 * f

    U = np.zeros((N + 1, N + 1))
    for _ in range(500000):
        U_new = U.copy()
        U_new[1:-1, 1:-1] = 0.25 * (
            b[1:-1, 1:-1]
            + U[1:-1, 2:] + U[1:-1, :-2]
            + U[2:, 1:-1] + U[:-2, 1:-1]
        )
        diff = np.max(np.abs(U_new - U))
        U = U_new
        if diff < 1e-13:
            break

    return X, Y, U
'''

MOCK_BUG = '''
import numpy as np

def solve(N):
    N = int(N)
    dx = 1.0 / N
    g = np.linspace(0.0, 1.0, N + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")

    # 故意的错误：把 5*pi^2 写成了 pi^2，解的是另一个方程
    f = np.pi**2 * np.sin(np.pi * X) * np.sin(2.0 * np.pi * Y)
    b = dx**2 * f

    U = np.zeros((N + 1, N + 1))
    for _ in range(500000):
        U_new = U.copy()
        U_new[1:-1, 1:-1] = 0.25 * (
            b[1:-1, 1:-1]
            + U[1:-1, 2:] + U[1:-1, :-2]
            + U[2:, 1:-1] + U[:-2, 1:-1]
        )
        diff = np.max(np.abs(U_new - U))
        U = U_new
        if diff < 1e-13:
            break

    return X, Y, U
'''

register(
    {
        "id": "poisson2d",
        "title": "二维泊松方程（边值问题）",
        "dim": 2,
        "equation": "-(u_xx + u_yy) = f(x, y)，其中 f = 5*pi^2 * sin(pi*x) * sin(2*pi*y)",
        "params": "5*pi^2 ≈ 49.348",
        "domain": "x in [0, 1], y in [0, 1]（边值问题，没有时间推进）",
        "bc": "边界上 u = 0（四条边都是 Dirichlet）",
        "ic": "无（这不是初值问题）",
        "t_final": 0.0,
        "ns": [8, 16, 32, 64, 128],
        "target_order": 2,
        "tol": 5e-3,
        "timeout_hint": (
            "这是二维边值问题，没有时间推进，超时只可能是算法复杂度问题。"
            "N=128 时未知量约 16000 个，如果用稠密矩阵直接求解，"
            "时间和内存都是 O(n^3) 和 O(n^2)，跑不完。"
            "请改用迭代法（Jacobi、Gauss-Seidel、SOR 或共轭梯度），"
            "迭代次数大约 O(N^2) 量级，内存只要 O(n)。"
        ),
        "stability_hint": (
            "这是二维边值问题，没有时间步长。出错时先检查边界条件是否精确为 0、"
            "以及内点方程组的右端项是否乘了 dx^2。"
        ),
        "order_hint": (
            "这是二维椭圆型问题：x 和 y 两个方向都要用二阶中心差分。"
            "如果阶数只有一阶，检查是不是某个方向用了前向或后向差分，"
            "或者 dx^2 写成了 dx。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 每个方向的网格数（正整数）\n"
            "    返回: (X, Y, U)\n"
            "        X, Y: 形状 (N+1, N+1) 的数组，来自\n"
            "              g = np.linspace(0, 1, N+1); X, Y = np.meshgrid(g, g, indexing='ij')\n"
            "        U:    形状 (N+1, N+1) 的解数组，U[i,j] 对应 (x[i], y[j])\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 二维区域 [0,1] × [0,1]，每个方向 N+1 个点\n"
            "- 边界条件 u = 0 要精确满足（四周边界都要）\n"
            "- 必须达到二阶精度\n"
            "- 内点个数是 (N-1)^2，N=128 时约 16000 个\n"
            "- 只能使用 numpy 和标准库\n"
            "- 单次调用要在几秒内跑完，注意内存和计算量\n"
            "- 返回 (X, Y, U)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
