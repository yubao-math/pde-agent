"""全局配置。想改参数就改这个文件，别的文件不用动。"""

import os
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent

# 所有运行产物放这里（沙箱目录、日志、评测结果）
RUNS_DIR = ROOT / "runs"
RUNS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------
# LLM 配置
# ---------------------------------------------------------------
# 用 DeepSeek：去 platform.deepseek.com 申请 key，然后设置环境变量 LLM_API_KEY
# 也兼容任何 OpenAI 格式的接口（Qwen、Moonshot、本地 vLLM 都行）
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# 没配 key 时自动进入 mock 模式：
#   - 不调用 LLM
#   - 直接返回任务里预置的"参考答案"或"故意写错的答案"
# 这样第一天就能把整条链路跑通，不用等 key。
MOCK = os.getenv("MOCK", "0") == "1" or LLM_API_KEY == ""

# ---------------------------------------------------------------
# 运行配置
# ---------------------------------------------------------------
MAX_TRIES = 3          # 一个任务最多尝试几次（含第一次）
SANDBOX_TIMEOUT = 60   # 单次执行最长秒数，超时直接杀掉
