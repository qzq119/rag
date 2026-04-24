"""
Lesson 03: LCEL —— LangChain Expression Language（链式组合）
============================================================

核心概念：
  LCEL 是 LangChain 的"胶水语法"，用管道符 | 把多个组件串起来：

    chain = prompt | llm | output_parser

  这行代码等价于：
    1. 用 prompt 渲染出 messages
    2. 把 messages 传给 llm 得到 AIMessage
    3. 把 AIMessage 传给 output_parser 解析成结构化数据

  每个 | 就是一个 .invoke() 调用，前一个的输出是后一个的输入。

对比你之前的写法：
  之前：rendered = prompt.format(...) → response = llm.chat(rendered) → parsed = json.loads(response)
  现在：chain = prompt | llm | parser → result = chain.invoke({...})  # 一行搞定

为什么这么设计：
  - 可复用：chain 是一个对象，可以传来传去
  - 自动支持 streaming / batch / async
  - 可以嵌套组合：一个 chain 可以是另一个 chain 的一部分

运行：python 03_chain.py
"""
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import get_llm


def demo_simple_chain():
    """最简单的 chain：prompt | llm | 字符串解析。"""
    print("=" * 60)
    print("Demo 1: 最简单的 chain（prompt | llm | StrOutputParser）")
    print("=" * 60)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个翻译专家。"),
        ("human", "把以下内容翻译成{target_lang}：\n{text}"),
    ])

    # StrOutputParser 把 AIMessage 变成纯字符串
    chain = prompt | llm | StrOutputParser()

    # 调用时只需传变量，chain 自动走完 prompt→llm→parse 三步
    result = chain.invoke({
        "target_lang": "英文",
        "text": "LangChain 的链式表达式让代码更简洁",
    })

    print(f"翻译结果: {result}")
    print()


def demo_structured_chain():
    """结构化输出的 chain：prompt | structured_llm。"""
    print("=" * 60)
    print("Demo 2: 结构化 chain（自动解析成 Pydantic 对象）")
    print("=" * 60)

    class Sentiment(BaseModel):
        label: str = Field(description="情感: positive / negative / neutral")
        confidence: float = Field(description="置信度 0.0-1.0")
        keywords: list[str] = Field(description="关键情感词")

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "分析以下文本的情感。"),
        ("human", "{text}"),
    ])

    # with_structured_output 返回的也是一个 Runnable，可以直接 | 组合
    chain = prompt | llm.with_structured_output(Sentiment)

    texts = [
        "这个产品太棒了，完全超出预期！",
        "等了两周才发货，客服态度也很差。",
        "还行吧，没什么特别的感觉。",
    ]

    for text in texts:
        result: Sentiment = chain.invoke({"text": text})
        print(f"文本: {text}")
        print(f"  → {result.label} (置信度: {result.confidence}) 关键词: {result.keywords}")

    print()


def demo_chain_composition():
    """Chain 的组合：一个 chain 的输出喂给另一个 chain。"""
    print("=" * 60)
    print("Demo 3: Chain 组合（多步处理管道）")
    print("=" * 60)

    llm = get_llm()

    # 第一步：生成代码
    code_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个 Python 专家。只输出代码，不要解释。"),
        ("human", "写一个函数：{task}"),
    ])
    code_chain = code_prompt | llm | StrOutputParser()

    # 第二步：解释代码
    explain_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个编程教师。用中文简洁解释代码，不超过3句话。"),
        ("human", "请解释这段代码：\n{code}"),
    ])
    explain_chain = explain_prompt | llm | StrOutputParser()

    # 组合：先生成代码，再解释
    # RunnableLambda 可以做中间转换，但这里用简单方式演示
    code = code_chain.invoke({"task": "计算斐波那契数列第 n 项"})
    explanation = explain_chain.invoke({"code": code})

    print(f"生成的代码:\n{code}")
    print(f"\n解释:\n{explanation}")
    print()


def demo_batch_and_stream():
    """Chain 自动支持 batch 和 stream。"""
    print("=" * 60)
    print("Demo 4: batch 和 stream")
    print("=" * 60)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("human", "用一句话解释什么是{concept}"),
    ])
    chain = prompt | llm | StrOutputParser()

    # batch：批量调用（会自动并发）
    results = chain.batch([
        {"concept": "递归"},
        {"concept": "闭包"},
        {"concept": "多态"},
    ])

    print("Batch 结果:")
    for concept, result in zip(["递归", "闭包", "多态"], results):
        print(f"  {concept}: {result}")

    # stream：流式输出
    print("\nStream 输出:")
    print("  ", end="")
    for chunk in chain.stream({"concept": "协程"}):
        print(chunk, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    demo_simple_chain()
    demo_structured_chain()
    demo_chain_composition()
    demo_batch_and_stream()
