"""
Lesson 06: Memory —— 对话记忆与多轮对话
========================================

核心概念：
  没有 Memory 的 LLM 每次调用都是"失忆"的。你之前的 agent_loop.py 通过手动维护
  messages 列表来保持上下文，这其实就是最基础的 memory。

  LangGraph 提供了更强大的 Memory 机制：
  1. 短期记忆（thread-level）—— 同一次对话内的上下文，用 checkpointer 实现
  2. 长期记忆（cross-thread）—— 跨对话的持久化记忆（需要额外存储）

  这节课聚焦"短期记忆"：让 agent 能记住同一次对话中的上下文。

对比你之前的写法：
  之前：手动维护 messages = []，每轮 append
  现在：配置 checkpointer，LangGraph 自动管理消息历史，还支持暂停/恢复

运行：python 06_memory.py
"""
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import InMemorySaver
from config import get_llm


@tool
def calculate(expression: str) -> str:
    """计算数学表达式。

    Args:
        expression: 数学表达式字符串，如 "2+3"、"10/3"
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {"abs": abs, "round": round})
        return str(result)
    except Exception as e:
        return f"错误: {e}"


def demo_no_memory():
    """没有 memory：agent 不记得之前说了什么。"""
    print("=" * 60)
    print("Demo 1: 没有 Memory（每轮都是全新对话）")
    print("=" * 60)

    llm = get_llm()
    agent = create_react_agent(llm, [calculate])

    r1 = agent.invoke({"messages": [HumanMessage(content="我叫小明，请记住我的名字")]})
    print(f"第1轮回答: {r1['messages'][-1].content}")

    r2 = agent.invoke({"messages": [HumanMessage(content="我叫什么名字？")]})
    print(f"第2轮回答: {r2['messages'][-1].content}")
    print("→ agent 不记得你的名字，因为两次调用之间没有共享上下文\n")


def demo_with_memory():
    """有 memory：同一个 thread 内 agent 记得所有历史。"""
    print("=" * 60)
    print("Demo 2: 使用 InMemorySaver（对话内记忆）")
    print("=" * 60)

    llm = get_llm()

    # InMemorySaver: 在内存中保存对话状态（生产环境用 SqliteSaver 等持久化方案）
    memory = InMemorySaver()

    agent = create_react_agent(llm, [calculate], checkpointer=memory)

    # thread_id 标识一个对话会话，同一个 thread_id 共享记忆
    config = {"configurable": {"thread_id": "demo-conversation-1"}}

    conversations = [
        "我叫小明，我今年25岁",
        "我的名字和年龄分别是什么？",
        "帮我算一下我5年后多大",
        "那10年后呢？",
    ]

    for user_msg in conversations:
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_msg)]},
            config=config,
        )
        print(f"用户: {user_msg}")
        print(f"Agent: {result['messages'][-1].content}\n")


def demo_multiple_threads():
    """不同 thread_id = 不同的对话，互不影响。"""
    print("=" * 60)
    print("Demo 3: 多个独立对话（不同 thread_id）")
    print("=" * 60)

    llm = get_llm()
    memory = InMemorySaver()
    agent = create_react_agent(llm, [calculate], checkpointer=memory)

    # 对话 A
    config_a = {"configurable": {"thread_id": "user-alice"}}
    r = agent.invoke(
        {"messages": [HumanMessage(content="我是 Alice，我喜欢 Python")]},
        config=config_a,
    )
    print(f"[Alice 对话] Agent: {r['messages'][-1].content}")

    # 对话 B
    config_b = {"configurable": {"thread_id": "user-bob"}}
    r = agent.invoke(
        {"messages": [HumanMessage(content="我是 Bob，我喜欢 Rust")]},
        config=config_b,
    )
    print(f"[Bob 对话] Agent: {r['messages'][-1].content}")

    # 回到对话 A —— 还记得 Alice 的信息
    r = agent.invoke(
        {"messages": [HumanMessage(content="我叫什么？我喜欢什么语言？")]},
        config=config_a,
    )
    print(f"[Alice 对话] Agent: {r['messages'][-1].content}")

    # 在对话 B 里问 —— 只记得 Bob 的
    r = agent.invoke(
        {"messages": [HumanMessage(content="我叫什么？我喜欢什么语言？")]},
        config=config_b,
    )
    print(f"[Bob 对话] Agent: {r['messages'][-1].content}")

    print()


def demo_inspect_history():
    """查看 memory 中保存的完整对话历史。"""
    print("=" * 60)
    print("Demo 4: 查看 checkpointer 中的对话历史")
    print("=" * 60)

    llm = get_llm()
    memory = InMemorySaver()
    agent = create_react_agent(llm, [calculate], checkpointer=memory)
    config = {"configurable": {"thread_id": "inspect-demo"}}

    agent.invoke({"messages": [HumanMessage(content="3乘以7等于多少")]}, config=config)
    agent.invoke({"messages": [HumanMessage(content="再加上10呢")]}, config=config)

    # 获取当前状态快照
    state = agent.get_state(config)
    print("保存的消息数:", len(state.values["messages"]))
    print("\n完整对话历史:")
    for msg in state.values["messages"]:
        role = type(msg).__name__
        if msg.content:
            content = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
            print(f"  [{role}] {content}")

    print()


if __name__ == "__main__":
    demo_no_memory()
    demo_with_memory()
    demo_multiple_threads()
    demo_inspect_history()
