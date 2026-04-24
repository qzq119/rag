"""共享配置：所有 lesson 统一从这里获取 LLM 实例。"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 固定从本文件同目录加载 .env，避免「在别的目录下运行 python」时读不到、base_url 为空
load_dotenv(Path(__file__).resolve().parent / ".env")

def get_llm(**kwargs) -> ChatOpenAI:
    """返回连接到你本地 vLLM 的 ChatOpenAI 实例。
    
    LangChain 的 ChatOpenAI 兼容任何 OpenAI 接口（vLLM、Ollama 等），
    所以不需要专门的 "QwenChat" 类。
    """
    base = os.getenv("API_BASE", "").strip()
    if not base:
        raise ValueError(
            "未设置 API_BASE。请在本项目目录的 .env 中配置，例如: "
            "API_BASE=http://<vLLM 主机 IP>:<端口>/v1"
        )
    return ChatOpenAI(
        base_url=base,
        api_key=os.getenv("API_KEY", "not-needed"),
        model=os.getenv("MODEL_NAME", "qwen3-32b"),
        temperature=0.7,
        max_tokens=2048,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        **kwargs,
    )
