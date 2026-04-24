"""
Lesson 02: OutputParser —— 让 LLM 返回结构化数据
=================================================

核心概念：
  1. OutputParser —— 把 LLM 的自由文本输出解析成 Python 对象（dict、Pydantic 模型等）。
  2. with_structured_output() —— LangChain 的"杀手级"功能，让 LLM 直接返回你定义的
     数据结构，底层用的是 OpenAI 的 function calling / tool calling 机制。

对比你之前的写法：
  之前：LLM 返回 JSON 字符串 → 正则提取 → json.loads → 出错就 fallback
  现在：定义 Pydantic 模型 → with_structured_output(Model) → 直接拿到对象

这是 LangChain 最实用的功能之一，你的 Planner 里那段 JSON 解析 + fallback 逻辑
可以直接被替换。

运行：python 02_output_parser.py
"""
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from config import get_llm


# ── 方式 1：with_structured_output + Pydantic 模型 ──────────

class CodeReview(BaseModel):
    """代码审查结果（Pydantic 模型自动变成 LLM 的输出 schema）。"""
    has_bug: bool = Field(description="代码是否有 bug")
    severity: str = Field(description="严重程度: low / medium / high")
    explanation: str = Field(description="问题说明")
    suggestion: str = Field(description="修改建议")


def demo_structured_output():
    """with_structured_output：最推荐的方式。"""
    print("=" * 60)
    print("Demo 1: with_structured_output（Pydantic 模型）")
    print("=" * 60)

    llm = get_llm()

    # 关键：.with_structured_output(CodeReview) 让 LLM 直接返回 CodeReview 对象
    structured_llm = llm.with_structured_output(CodeReview)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个代码审查专家。分析用户给出的代码片段。"),
        ("human", "请审查这段代码：\n```python\n{code}\n```"),
    ])

    code_snippet = """
def divide(a, b):
    return a / b

result = divide(10, 0)
print(result)
"""

    messages = prompt.invoke({"code": code_snippet})
    result: CodeReview = structured_llm.invoke(messages)

    # result 已经是 CodeReview 对象，不需要 json.loads！
    print(f"返回类型: {type(result).__name__}")
    print(f"有 bug: {result.has_bug}")
    print(f"严重程度: {result.severity}")
    print(f"问题说明: {result.explanation}")
    print(f"修改建议: {result.suggestion}")
    print()


# ── 方式 2：用 dict schema（不想定义 Pydantic 类时） ─────────

def demo_structured_dict():
    """用 JSON schema dict 定义结构，适合简单场景。"""
    print("=" * 60)
    print("Demo 2: with_structured_output（JSON Schema dict）")
    print("=" * 60)

    llm = get_llm()

    schema = {
        "title": "movie_recommendation",
        "description": "电影推荐",
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "电影名称"},
            "year": {"type": "integer", "description": "上映年份"},
            "reason": {"type": "string", "description": "推荐理由（一句话）"},
        },
        "required": ["name", "year", "reason"],
    }

    structured_llm = llm.with_structured_output(schema)
    result = structured_llm.invoke("推荐一部经典科幻电影")

    # 这次返回的是普通 dict
    print(f"返回类型: {type(result).__name__}")
    print(f"电影: {result['name']} ({result['year']})")
    print(f"理由: {result['reason']}")
    print()


# ── 方式 3：复杂嵌套结构 ────────────────────────────────────

class PlanStep(BaseModel):
    """你的 Planner 里的 PlanStep 用 LangChain 可以这样写。"""
    step_id: int = Field(description="步骤编号")
    action: str = Field(description="要执行的动作")
    description: str = Field(description="步骤说明")
    depends_on: list[int] = Field(default_factory=list, description="依赖的步骤编号")


class ExecutionPlan(BaseModel):
    """对比你之前的 Plan dataclass，这里多了自动校验和 schema 生成。"""
    goal: str = Field(description="任务目标")
    steps: list[PlanStep] = Field(description="执行步骤列表")
    estimated_minutes: int = Field(description="预估耗时（分钟）")


def demo_nested_structure():
    """嵌套结构：LLM 直接输出带层级的对象。"""
    print("=" * 60)
    print("Demo 3: 嵌套结构化输出（模拟 Planner）")
    print("=" * 60)

    llm = get_llm()
    structured_llm = llm.with_structured_output(ExecutionPlan)

    result: ExecutionPlan = structured_llm.invoke(
        "制定一个计划：检查一个 Excel 文件中是否有重复数据和空值"
    )

    print(f"目标: {result.goal}")
    print(f"预估耗时: {result.estimated_minutes} 分钟")
    print(f"步骤数: {len(result.steps)}")
    for step in result.steps:
        deps = f" (依赖: {step.depends_on})" if step.depends_on else ""
        print(f"  {step.step_id}. [{step.action}] {step.description}{deps}")
    print()


if __name__ == "__main__":
    demo_structured_output()
    demo_structured_dict()
    demo_nested_structure()
