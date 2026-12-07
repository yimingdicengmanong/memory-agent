"""多模型 LLM 客户端：OpenAI 兼容协议 + 故障降级。"""

import json
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


def _load_env():
    path = ".env"
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if not os.getenv(k):
            os.environ[k] = v


class LLM:
    def __init__(self):
        _load_env()
        self.models = []
        if os.getenv("DEEPSEEK_API_KEY"):
            self.models.append((
                "deepseek",
                ChatOpenAI(
                    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
                    api_key=os.getenv("DEEPSEEK_API_KEY"),
                    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                    temperature=0.3,
                ),
            ))
        if os.getenv("OPENAI_API_KEY"):
            self.models.append((
                "openai",
                ChatOpenAI(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                    api_key=os.getenv("OPENAI_API_KEY"),
                    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                    temperature=0.3,
                ),
            ))
        if not self.models:
            raise RuntimeError("未配置任何模型，请复制 .env.example 为 .env 并填入 API Key")

    def invoke(self, system: str, user: str) -> str:
        errors = []
        for name, model in self.models:
            try:
                resp = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                return str(resp.content)
            except Exception as e:
                errors.append(f"{name}: {e}")
        raise RuntimeError("所有模型调用失败 | " + " | ".join(errors))


def parse_json(text: str):
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)
