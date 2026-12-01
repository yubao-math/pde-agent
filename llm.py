"""LLM 调用封装。

只做一件小事：给一串消息，返回一段文本。
用标准库 urllib 实现，不需要 pip install requests。
"""

import json
import re
import urllib.request

import config

SYSTEM_PROMPT = """你是一位数值分析专家，负责把偏微分方程问题写成可以直接运行的 Python 代码。

严格遵守以下规则：
1. 只输出一个 python 代码块，代码块前后不要写任何解释。
2. 代码中不要画图、不要读写文件、不要联网、不要 print。
3. 只能使用 numpy 和 Python 标准库。
4. 必须严格实现题目要求的函数签名，函数名和参数不能改。
5. 代码要能在普通 CPU 上几秒内跑完。"""


def extract_code(text: str) -> str:
    """从模型回复里把代码块抠出来。模型有时会加解释，这里兜住。"""
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S)
    for block in blocks:
        if "def solve" in block:
            return block.strip()
    if blocks:
        return blocks[0].strip()
    return text.strip()


def _mock_reply(mock_code: str) -> str:
    return "```python\n" + mock_code.strip() + "\n```"


def _post_json(url: str, payload: dict, api_key: str, timeout: int = 120) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llm(messages: list, mock_code: str = "") -> str:
    """messages 是 [{'role': 'user'/'assistant', 'content': '...'}]。

    mock_code：mock 模式下要返回的代码。由调用方（agent）根据当前任务传进来。
    """
    if config.MOCK:
        return _mock_reply(mock_code)

    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": config.LLM_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "temperature": 0.2,
    }
    data = _post_json(url, payload, config.LLM_API_KEY)
    return data["choices"][0]["message"]["content"]
