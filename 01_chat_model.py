"""
Lesson 01: ChatModel 基础调用 + PromptTemplate
================================================

核心概念：
  1. ChatModel —— LangChain 对 LLM 的统一抽象，不管底层是 OpenAI、Qwen、
     Ollama 还是 vLLM，接口一模一样。
  2. Message 类型 —— SystemMessage、HumanMessage、AIMessage，
     对应你之前手写 messages 列表里的 role: system/user/assistant。
  3. PromptTemplate —— 把"写 prompt"变成可复用的模板，支持变量注入。

对比你之前的写法：
  之前：手写 messages = [{"role": "system", ...}, {"role": "user", ...}]
  现在：用 ChatPromptTemplate，可复用、可组合、类型安全。

运行：python 01_chat_model.py
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from config import get_llm


def demo_basic_call():
    """最基础的调用：直接传 Message 对象。"""
    print("=" * 60)
    print("Demo 1: 直接传 Message 列表")
    print("=" * 60)

    llm = get_llm()

    # 这等价于你之前的：
    # client.chat.completions.create(messages=[
    #     {"role": "system", "content": "你是一个Python专家"},
    #     {"role": "user", "content": "什么是列表推导式？"}
    # ])
    messages = [
        SystemMessage(content="你是一个 Python 专家，回答简洁。"),
        HumanMessage(content="什么是列表推导式？用一句话解释。"),
    ]
    response = llm.invoke(messages)

    # response 是一个 AIMessage 对象，不是原始字符串
    print(f"返回类型: {type(response).__name__}")
    print(f"内容: {response.content}")
    print(f"token 用量: {response.usage_metadata}")
    print()


def demo_prompt_template():
    """PromptTemplate：把 prompt 变成可复用的模板。"""
    print("=" * 60)
    print("Demo 2: ChatPromptTemplate 模板化")
    print("=" * 60)

    llm = get_llm()

    # 定义一个模板，{topic} 和 {language} 是变量
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个{language}编程专家，回答简洁，不超过3句话。"),
        ("human", "请解释什么是{topic}？"),
    ])

    # 用不同参数复用同一个模板
    for topic, lang in [("装饰器", "Python"), ("泛型", "Java"), ("闭包", "JavaScript")]:
        # prompt.invoke() 把模板渲染成具体的 messages
        rendered = prompt.invoke({"topic": topic, "language": lang})
        print(f"\n--- {lang} / {topic} ---")
        print(f"渲染后的 prompt: {rendered.messages[0].content[:50]}...")

        response = llm.invoke(rendered)
        print(f"回答: {response.content}")

    print()


def demo_streaming():
    """流式输出：逐 token 返回。"""
    print("=" * 60)
    print("Demo 3: 流式输出 (streaming)")
    print("=" * 60)

    llm = get_llm()

    print("回答: ", end="", flush=True)
    for chunk in llm.stream("用三句话介绍 LangChain 是什么"):
        print(chunk.content, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    demo_basic_call()
    demo_prompt_template()
    demo_streaming()
