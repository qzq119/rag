"""
Lesson 05: ReAct Agent —— 用 LangGraph 构建标准 Agent
======================================================

核心概念：
  这里我们用 LangChain 的 create_agent 来构建一个标准 ReAct agent。
  它做的事情和你 agent_loop.py 里的循环一模一样，但封装得更好。

  ReAct 循环：
    User Question → LLM 思考 → 调用工具 → 拿到结果 → LLM 再思考 → ... → 最终回答

  create_agent 内部就是一个 LangGraph 图：
    ┌─────────┐     tool_calls     ┌───────┐
    │  Agent  │ ──────────────────→│ Tools │
    │  (LLM)  │ ←──────────────────│       │
    └─────────┘    tool_results    └───────┘
         │
         │ no tool_calls（最终回答）
         ↓
       END

对比你之前的写法：
  之前（agent_loop.py）：手写 while 循环 + messages 管理 + tool 分发
  现在：create_agent(llm, tools) 一行搞定，自带循环、消息管理、错误处理

运行：python 05_react_agent.py
"""
import math
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from config import get_llm


@tool
def calculate(expression: str) -> str:
    """计算数学表达式，支持 +、-、*、/、math.sqrt 等。

    Args:
        expression: 数学表达式字符串
    """
    allowed = {"math": math, "abs": abs, "round": round}
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"计算出错: {e}"


@tool
def get_city_info(city: str) -> str:
    """查询城市基本信息（人口、面积、特点）。

    Args:
        city: 城市名称
    """
    data = {
        "北京": "人口2189万，面积16410km²，首都，历史文化名城",
        "上海": "人口2487万，面积6340km²，经济中心，国际大都市",
        "深圳": "人口1768万，面积1997km²，科技创新中心，经济特区",
        "杭州": "人口1237万，面积16853km²，电商之都，西湖所在地",
    }
    return data.get(city, f"暂无 {city} 的信息")


@tool
def compare_numbers(a: float, b: float) -> str:
    """比较两个数字的大小。

    Args:
        a: 第一个数字
        b: 第二个数字
    """
    if a > b:
        return f"{a} 大于 {b}，差值为 {a - b}"
    elif a < b:
        return f"{a} 小于 {b}，差值为 {b - a}"
    else:
        return f"{a} 等于 {b}"


def demo_react_agent():
    """create_agent：一行代码创建完整 agent。"""
    print("=" * 60)
    print("Demo 1: 基础 ReAct Agent")
    print("=" * 60)

    llm = get_llm()
    tools = [calculate, get_city_info, compare_numbers]

    # 这一行等价于你 agent_loop.py 的全部逻辑
    agent = create_agent(llm, tools)

    result = agent.invoke({
        "messages": [HumanMessage(content="北京和上海哪个人口更多？多多少？")]
    })

    # 打印完整的消息流，观察 agent 的思考过程
    print("\n完整消息流:")
    for msg in result["messages"]:
        role = type(msg).__name__
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"  [{role}] 调用工具: {[tc['name'] for tc in msg.tool_calls]}")
        elif hasattr(msg, 'content') and msg.content:
            content_preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            print(f"  [{role}] {content_preview}")

    print(f"\n最终回答: {result['messages'][-1].content}")
    print()


def demo_agent_with_system_prompt():
    """给 agent 加 system prompt：定义角色和行为规范。"""
    print("=" * 60)
    print("Demo 2: 带 system prompt 的 Agent")
    print("=" * 60)

    llm = get_llm()
    tools = [calculate, get_city_info]

    system_prompt = (
        "你是一个数据分析助手。请遵循以下规则：\n"
        "1. 回答要有数据支撑，尽量使用工具获取准确信息\n"
        "2. 如果无法获取数据，明确说明而不是编造\n"
        "3. 回答使用中文，格式清晰"
    )

    agent = create_agent(llm, tools, system_prompt=system_prompt)

    result = agent.invoke({
        "messages": [HumanMessage(content="杭州的面积是多少平方公里？换算成平方米是多少？")]
    })

    print(f"回答: {result['messages'][-1].content}")
    print()


def demo_streaming_agent():
    """流式输出：看 agent 的实时思考过程。"""
    print("=" * 60)
    print("Demo 3: Agent 流式输出（观察实时思考过程）")
    print("=" * 60)

    llm = get_llm()
    tools = [calculate, get_city_info, compare_numbers]
    agent = create_agent(llm, tools)

    print("问题: 深圳面积的平方根是多少？\n")

    # stream 返回每个节点执行后的状态更新
    for event in agent.stream(
        {"messages": [HumanMessage(content="深圳面积的平方根是多少？")]},
        stream_mode="updates",
    ):
        for node_name, node_output in event.items():
            print(f"[节点: {node_name}]")
            if "messages" in node_output:
                for msg in node_output["messages"]:
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tc in msg.tool_calls:
                            print(f"  → 调用 {tc['name']}({tc['args']})")
                    elif msg.content:
                        content = msg.content[:120] + "..." if len(msg.content) > 120 else msg.content
                        print(f"  → {content}")
            print()

    print()


if __name__ == "__main__":
    demo_react_agent()
    demo_agent_with_system_prompt()
    demo_streaming_agent()
