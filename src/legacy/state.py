# 从 `typing` 标准库中导入几种“类型提示工具”。
# 这些工具不会直接改变运行逻辑，但能让代码更清楚，也方便编辑器和框架理解数据结构。
from typing import Annotated, List, TypedDict, Literal

# 从 `pydantic` 导入 `BaseModel` 和 `Field`。
# `BaseModel` 用来定义“带校验能力的数据模型”，`Field` 用来给字段补充说明等元数据。
from pydantic import BaseModel, Field

# 导入 Python 内置的 `operator` 模块。
# 这里后面会用到 `operator.add`，表示某些状态字段在合并时采用“相加/拼接”的方式。
import operator


# 定义一个“报告章节”的数据模型。
# 继承 `BaseModel` 后，这个类中的字段会自动具备类型校验和结构化能力。
class Section(BaseModel):
    # `name` 表示章节名称，类型是字符串。
    # `Field(...)` 里的 `description` 主要给 LLM、文档系统或 schema 使用，帮助解释字段含义。
    name: str = Field(
        description="Name for this section of the report.",
    )

    # `description` 表示这个章节要覆盖哪些主题和概念，类型也是字符串。
    description: str = Field(
        description="Brief overview of the main topics and concepts to be covered in this section.",
    )

    # `research` 是布尔值，表示这个章节是否需要先做联网/外部资料研究。
    research: bool = Field(
        description="Whether to perform web research for this section of the report."
    )

    # `content` 用来存放章节最终写出的正文内容。
    content: str = Field(
        description="The content of the section."
    )


# 定义一个“章节列表”的模型。
# 这样做的好处是：当系统要求一次输出多个章节时，可以有一个明确的整体结构。
class Sections(BaseModel):
    # `sections` 是一个列表，列表中的每一项都必须是 `Section` 对象。
    sections: List[Section] = Field(
        description="Sections of the report.",
    )


# 定义单个搜索查询的数据模型。
# 这个类通常用于表示“要拿去搜索引擎查询的一句话”。
class SearchQuery(BaseModel):
    # `search_query` 是具体搜索词，类型是字符串。
    # 这里传入 `None` 作为默认值，表示这个字段在某些情况下可以暂时为空。
    search_query: str = Field(None, description="Query for web search.")


# 定义“多个搜索查询”的整体结构。
# 当模型一次生成多条搜索语句时，就会用到这个包装类。
class Queries(BaseModel):
    # `queries` 是一个列表，里面每个元素都是 `SearchQuery`。
    queries: List[SearchQuery] = Field(
        description="List of search queries.",
    )


# 定义“反馈结果”的数据模型。
# 这个模型通常用于评审某一步结果是否合格，以及如果不合格下一步该搜什么。
class Feedback(BaseModel):
    # `grade` 只能是 `"pass"` 或 `"fail"`。
    # `Literal[...]` 的作用是把可选值限制死，避免出现其他随意字符串。
    grade: Literal["pass", "fail"] = Field(
        description="Evaluation result indicating whether the response meets requirements ('pass') or needs revision ('fail')."
    )

    # `follow_up_queries` 表示如果结果不够好，接下来建议补充搜索的查询列表。
    follow_up_queries: List[SearchQuery] = Field(
        description="List of follow-up search queries.",
    )


# 定义整个报告流程“输入状态”的结构。
# `TypedDict` 表示这是一个“字典形状约束”，不是普通类实例。
class ReportStateInput(TypedDict):
    # `topic` 是用户想研究/生成报告的主题。
    topic: str  # Report topic


# 定义整个报告流程“输出状态”的结构。
class ReportStateOutput(TypedDict):
    # `final_report` 保存最终生成好的完整报告文本。
    final_report: str  # Final report

    # 下面两行注释说明：`source_str` 只是为了评估或调试，不一定总会包含。
    # 它只有在配置项 `configurable.include_source_str` 为 `True` 时才会出现。
    # for evaluation purposes only
    # this is included only if configurable.include_source_str is True

    # `source_str` 是格式化后的资料来源文本，方便回溯模型参考了什么内容。
    source_str: str  # String of formatted source content from web search


# 定义整个“报告主流程”在运行中的完整状态。
# 这个状态会在图工作流的多个节点之间不断传递和更新。
class ReportState(TypedDict):
    # `topic` 是报告主题，会贯穿整个流程。
    topic: str  # Report topic

    # `feedback_on_report_plan` 存储对“报告大纲/计划”的反馈列表。
    # `Annotated[..., operator.add]` 常用于 LangGraph 这类框架，表示多个分支合并状态时用“列表相加”。
    feedback_on_report_plan: Annotated[list[str], operator.add]  # List of feedback on the report plan

    # `sections` 存储报告的所有章节定义。
    sections: list[Section]  # List of report sections

    # `completed_sections` 存储已经完成写作的章节。
    # 同样使用 `operator.add`，表示来自多个并行任务的完成章节可以合并到一起。
    completed_sections: Annotated[list, operator.add]  # Send() API key

    # `report_sections_from_research` 保存“基于研究已经完成的章节内容拼接结果”。
    # 这些内容后面可能被用来辅助生成最后的整篇报告。
    report_sections_from_research: str  # String of any completed sections from research to write final sections

    # `final_report` 保存最终完整报告。
    final_report: str  # Final report

    # 下面两行注释继续说明：`source_str` 主要用于评估，不是所有运行都需要。
    # for evaluation purposes only
    # this is included only if configurable.include_source_str is True

    # `source_str` 保存从网页检索来的来源文本。
    # 这里也使用 `operator.add`，表示不同步骤收集到的来源字符串可以累加拼接。
    source_str: Annotated[str, operator.add]  # String of formatted source content from web search


# 定义“单个章节在处理过程中的状态”。
# 当系统把大报告拆成多个章节分别研究和生成时，每个章节任务会用这个结构。
class SectionState(TypedDict):
    # `topic` 是整个报告的主题，章节处理时仍然需要知道总主题背景。
    topic: str  # Report topic

    # `section` 是当前正在处理的章节对象。
    section: Section  # Report section

    # `search_iterations` 记录这个章节已经进行过多少轮搜索。
    # 它通常用于限制循环次数，避免无限搜索。
    search_iterations: int  # Number of search iterations done

    # `search_queries` 保存这个章节已经生成或使用过的搜索查询。
    search_queries: list[SearchQuery]  # List of search queries

    # `source_str` 保存当前章节从网页搜索中整理出的来源文本。
    source_str: str  # String of formatted source content from web search

    # `report_sections_from_research` 保存其他已完成研究章节的内容字符串。
    # 当前章节在写作时可能会参考这些内容，以保持整篇报告一致。
    report_sections_from_research: str  # String of any completed sections from research to write final sections

    # `completed_sections` 保存最终完成的章节列表。
    # 注释里说“duplicate in outer state”，意思是这个键也会同步到外层总状态里，方便 `Send()` API 使用。
    completed_sections: list[Section]  # Final key we duplicate in outer state for Send() API


# 定义“单个章节任务输出”的状态结构。
# 这是章节处理结束后，返回给外层流程的精简结果。
class SectionOutputState(TypedDict):
    # `completed_sections` 把已经完成的章节返回给外层状态。
    completed_sections: list[Section]  # Final key we duplicate in outer state for Send() API

    # 下面两行注释说明：`source_str` 依旧只是评估时可选使用。
    # for evaluation purposes only
    # this is included only if configurable.include_source_str is True

    # `source_str` 返回该章节对应的来源文本，供评估或调试使用。
    source_str: str  # String of formatted source content from web search
