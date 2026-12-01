"""任务：一维 Burgers 方程（非线性对流扩散，行波解）。

方程：u_t + u*u_x = nu*u_xx

这是第一个非线性任务。前面五个都是线性的，模型只要照搬模板就行；
这里 u*u_x 这一项没法套模板——必须自己决定怎么离散。

选行波解是因为它有个好处：解析解是一行公式，不用查 Bessel 函数。

    u(x,t) = C - 2*nu*k*tanh(k*(x - C*t))

代进去验证过：A = 2*nu*k 时正好满足方程。

两个设计要点：
  1. 边界值随时间变化（u(1,0)=0.403 -> u(1,0.5)=0.457），
     模型不能把边界写成常数。
  2. 对流项用中心差分是二阶、用一阶迎风会掉到 1 阶，
     所以收敛阶能清楚地区分这两种写法。
"""

import numpy as np

from tasks.base import register

NU = 0.1
K = 3.0
C = 1.0
AMP = 2.0 * NU * K  # = 0.6
T_FINAL = 0.5


def exact(x, t):
    """行波解：以速度 C 向右平移，波形不变。"""
    return C - AMP * np.tanh(K * (x - C * t))


MOCK_GOOD = '''
import numpy as np

def solve(N):
    nu, k, c = 0.1, 3.0, 1.0
    amp = 2.0 * nu * k
    x0, x1 = -1.0, 1.0
    T = 0.5
    N = int(N)
    dx = (x1 - x0) / N
    x = np.linspace(x0, x1, N + 1)

    def uex(xx, tt):
        return c - amp * np.tanh(k * (xx - c * tt))

    # 扩散限制的步长，保证显式格式稳定
    dt = 0.2 * dx**2 / nu
    nt = int(np.ceil(T / dt))
    dt = T / nt

    u = uex(x, 0.0)
    for n in range(nt):
        t = n * dt
        ux = (u[2:] - u[:-2]) / (2.0 * dx)
        uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx**2
        rhs = -u[1:-1] * ux + nu * uxx
        u[1:-1] = u[1:-1] + dt * rhs
        u[0] = uex(x[0], t + dt)
        u[-1] = uex(x[-1], t + dt)

    return x, u
'''

MOCK_BUG = '''
import numpy as np

def solve(N):
    nu, k, c = 0.1, 3.0, 1.0
    amp = 2.0 * nu * k
    x0, x1 = -1.0, 1.0
    T = 0.5
    N = int(N)
    dx = (x1 - x0) / N
    x = np.linspace(x0, x1, N + 1)

    def uex(xx, tt):
        return c - amp * np.tanh(k * (xx - c * tt))

    dt = 0.2 * dx**2 / nu
    nt = int(np.ceil(T / dt))
    dt = T / nt

    u = uex(x, 0.0)
    for n in range(nt):
        t = n * dt
        # 故意的错误：对流项用一阶迎风，整体阶数会掉到一阶
        ux = (u[1:-1] - u[:-2]) / dx
        uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx**2
        rhs = -u[1:-1] * ux + nu * uxx
        u[1:-1] = u[1:-1] + dt * rhs
        u[0] = uex(x[0], t + dt)
        u[-1] = uex(x[-1], t + dt)

    return x, u
'''

register(
    {
        "id": "burgers1d",
        "title": "一维 Burgers 方程（非线性行波）",
        "equation": "u_t + u*u_x = nu * u_xx",
        "params": "nu = 0.1（粘性系数），非线性对流项 u*u_x",
        "domain": "x in [-1, 1],  t in [0, 0.5]",
        "bc": (
            "Dirichlet，取值随时间变化：u(-1,t) = 1 - 0.6*tanh(3*(-1-t))，"
            "u(1,t) = 1 - 0.6*tanh(3*(1-t))"
        ),
        "ic": "u(x, 0) = 1 - 0.6*tanh(3*x)",
        "t_final": T_FINAL,
        "ns": [20, 40, 80, 160],
        "target_order": 2,
        "tol": 2e-3,
        "stability_hint": (
            "这是对流-扩散方程，显式格式要同时满足两个条件："
            "对流 CFL（max|u| * dt / dx <= 1）和扩散条件（nu * dt / dx^2 <= 0.5）。"
            "取 dt = 0.2 * dx^2 / nu 一定稳定。另外注意边界值随时间变化，"
            "每一步都要用当前时刻的解析解赋值。"
        ),
        "order_hint": (
            "非线性对流项 u*u_x 必须用二阶离散（例如 u 取当前点、u_x 取中心差分）。"
            "如果用一阶迎风，整体会掉到一阶。"
            "同时时间步长要与 dx^2 同阶，否则时间的一阶误差也会把阶数拖下来。"
        ),
        "contract": (
            "def solve(N):\n"
            "    \"\"\"\n"
            "    N: 空间网格数（正整数）\n"
            "    返回: (x, u)\n"
            "        x: 长度 N+1 的 numpy 数组，即 np.linspace(-1, 1, N+1)\n"
            "        u: 长度 N+1 的 numpy 数组，是 t = 0.5 时刻的解\n"
            "    \"\"\""
        ),
        "constraints": (
            "- 空间区间 [-1, 1]，均匀网格，共 N+1 个点\n"
            "- 时间推进到 T = 0.5\n"
            "- 边界是 Dirichlet，但取值随时间变化，必须每一步按解析解重新赋值\n"
            "- 非线性对流项 u*u_x 需要二阶离散\n"
            "- 必须达到二阶精度\n"
            "- 显式格式请自行判断稳定性条件并选取合适的时间步长\n"
            "- 返回 (x, u)，不要返回别的东西"
        ),
        "exact": exact,
        "mock_good": MOCK_GOOD,
        "mock_bug": MOCK_BUG,
    }
)
