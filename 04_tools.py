"""
Lesson 04: Tool 定义与调用
===========================

核心概念：
  1. @tool 装饰器 —— 把普通 Python 函数变成 LLM 可调用的工具
  2. bind_tools() —— 把工具列表绑定到 LLM，让 LLM 知道有哪些工具可用
  3. tool_calls —— LLM 返回的不是文本，而是"我要调用哪个工具、传什么参数"
  4. ToolMessage —— 把工具执行结果反馈给 LLM

对比你之前的写法：
  之前（tool_definitions.py）：手写 OpenAI 格式的 JSON schema
    AGENT_TOOLS = [{"type": "function", "function": {"name": "...", "parameters": {...}}}]
  现在：写一个带 docstring 的 Python 函数 + @tool 装饰器，LangChain 自动生成 schema

  之前（tool_executor.py）：手写 if/elif 分发
    if tool_name == "profile_sheet": ...
    elif tool_name == "validate_values": ...
  现在：LangChain 自动根据 tool_call 找到对应函数并执行

运行：
  python 04_tools.py
  需 LLM 服务端支持 OpenAI 式 tool_choice（如已开启 auto tool choice 的 vLLM 等）。

  部分 Qwen Thinking + vLLM 会把工具调用写在正文里的 <tool_call>...</tool_call>，
  而 message.tool_calls 仍为空。本脚本会从 content 解析出等价列表，供 Demo 2/3 使用。
"""
import json
import math
import re

from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from config import get_llm

# Qwen 系在正文里输出的工具块（与 OpenAI 原生 tool_calls 二选一或并存）
_TOOL_CALL_XML = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def tool_calls_from_message_content(content: str) -> list[dict]:
    """当 API 未填充 tool_calls 时，从 assistant 正文中解析 JSON 工具调用。"""
    if not content or not isinstance(content, str):
        return []
    out: list[dict] = []
    for i, m in enumerate(_TOOL_CALL_XML.finditer(content)):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        if not name:
            continue
        args = obj.get("arguments")
        if args is None:
            args = obj.get("args")
        if not isinstance(args, dict):
            args = {}
        out.append(
            {
                "name": name,
                "args": args,
                "id": obj.get("id") or f"content_tool_{i}",
                "type": "tool_call",
            }
        )
    return out


def effective_tool_calls(response: AIMessage) -> list[dict]:
    """优先使用 API 的 tool_calls；为空则尝试从 content 解析。"""
    if response.tool_calls:
        return list(response.tool_calls)
    return tool_calls_from_message_content(response.content or "")


def append_assistant_for_history(messages: list, response: AIMessage, tool_calls: list[dict]) -> None:
    """写入历史：若仅有正文里的工具块，补成带 tool_calls 的 AIMessage，便于后续 ToolMessage。"""
    if response.tool_calls:
        messages.append(response)
    elif tool_calls:
        messages.append(
            AIMessage(
                content=response.content or "",
                tool_calls=tool_calls,
            )
        )
    else:
        messages.append(response)


# ── 定义工具：就是普通函数 + @tool 装饰器 ───────────────────

@tool
def calculate(expression: str) -> str:
    """计算数学表达式。支持加减乘除和常用数学函数。

    Args:
        expression: 数学表达式，例如 "2 + 3 * 4" 或 "math.sqrt(144)"
    """
    allowed = {"math": math, "abs": abs, "round": round, "min": min, "max": max}
    try:
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"计算结果: {expression} = {result}"
    except Exception as e:
        return f"计算出错: {e}"


@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。

    Args:
        city: 城市名称，如 "北京"、"上海"
    """
    fake_weather = {
        "北京": "晴天，25°C，微风",
        "上海": "多云，22°C，东南风3级",
        "深圳": "小雨，28°C，湿度85%",
    }
    return fake_weather.get(city, f"{city}：暂无天气数据")


@tool
def search_knowledge(query: str) -> str:
    """搜索知识库获取相关信息。

    Args:
        query: 搜索关键词
    """
    return f"搜索结果：关于'{query}'的知识库中有3条相关记录（模拟数据）。"


def demo_tool_schema():
    """看看 @tool 自动生成的 schema —— 和你手写的一样。"""
    print("=" * 60)
    print("Demo 1: @tool 自动生成的 schema")
    print("=" * 60)

    for t in [calculate, get_weather, search_knowledge]:
        print(f"\n工具名: {t.name}")
        print(f"描述: {t.description}")
        print(f"参数 schema: {t.args_schema.model_json_schema()}")

    print()


def demo_bind_tools():
    """bind_tools：让 LLM 知道有哪些工具可以调用。"""
    print("=" * 60)
    print("Demo 2: bind_tools + 手动执行 tool_call")
    print("=" * 60)

    llm = get_llm()
    tools = [calculate, get_weather, search_knowledge]

    # bind_tools 返回一个新的 llm，它知道这些工具的存在
    llm_with_tools = llm.bind_tools(tools)

    # 当 LLM 判断需要使用工具时，它不会直接回答，而是返回 tool_calls
    response = llm_with_tools.invoke("北京今天天气怎么样？")
    tcs = effective_tool_calls(response)

    print(f"LLM 返回的内容: '{response.content}'")
    print(f"LLM 返回的 tool_calls（API 原生）: {response.tool_calls}")
    if tcs and not response.tool_calls:
        print(f"从正文 <tool_call> 解析到的 tool_calls（回退）: {tcs}")

    # tool_calls 是一个列表，每个元素有 name、args、id
    if tcs:
        tc = tcs[0]
        print(f"\n要调用的工具: {tc['name']}")
        print(f"参数: {tc['args']}")
        print(f"调用 ID: {tc['id']}")

    print()


def demo_full_tool_loop():
    """完整的工具调用循环：LLM → tool_call → 执行 → 反馈 → LLM 总结。

    这就是你 agent_loop.py 里做的事情，但用 LangChain 的抽象更干净。
    """
    print("=" * 60)
    print("Demo 3: 完整的 tool 调用循环")
    print("=" * 60)

    llm = get_llm()
    tools = [calculate, get_weather]
    tool_map = {t.name: t for t in tools}

    llm_with_tools = llm.bind_tools(tools)

    messages = [HumanMessage(content="帮我算一下 (15 * 7 + 23) / 2 等于多少，顺便查一下上海天气")]

    print(f"用户: {messages[0].content}\n")

    # 循环：LLM 可能需要多次工具调用
    for round_num in range(5):
        response = llm_with_tools.invoke(messages)
        tcs = effective_tool_calls(response)
        append_assistant_for_history(messages, response, tcs)

        if not tcs:
            print(f"LLM 最终回答: {response.content}")
            break

        print(f"第 {round_num + 1} 轮 - LLM 请求调用 {len(tcs)} 个工具:")
        for tc in tcs:
            print(f"  调用: {tc['name']}({tc['args']})")

            # 执行工具
            result = tool_map[tc["name"]].invoke(tc["args"])
            print(f"  结果: {result}")

            # 把结果作为 ToolMessage 反馈给 LLM
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        print()

    print()


if __name__ == "__main__":
    demo_tool_schema()
    demo_bind_tools()
    demo_full_tool_loop()
