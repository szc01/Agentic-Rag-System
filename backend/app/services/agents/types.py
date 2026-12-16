"""Agent 间共享的类型定义"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from typing_extensions import TypedDict


@dataclass
class SubQuery:
    """Planner 分解出的子查询"""
    query: str
    rationale: str = ""


@dataclass
class CriticVerdict:
    """Critic Agent 的判断结果"""
    sufficient: bool = False
    confidence: float = 0.0
    missing_aspects: list[str] = field(default_factory=list)
    suggested_queries: list[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class Citation:
    """引用来源

    F20：``page_num`` / ``chunk_index`` / ``document_id`` 是可定位到原文的坐标，
    ``chunk_content`` 是被引片段原文（上限 ``CITATION_CHUNK_CONTENT_LIMIT``），
    供人工核对；四者都带兼容默认值，旧构造方式不受影响。
    """
    chunk_id: int
    document_title: str
    section: str = ""
    content_snippet: str = ""
    page_num: Optional[int] = None
    chunk_index: Optional[int] = None
    document_id: Optional[int] = None
    chunk_content: str = ""


# ── LangGraph State 定义 ────────────────────────

class GraphState(TypedDict):
    """
    多步检索 Agentic 图的全局状态。
    
    每个 Node 读取/写入 State 的不同字段，
    通过条件边控制流转方向。
    """
    # === 输入 ===
    question: str                          # 用户原始问题
    history: Optional[list[dict]]          # 多轮对话历史 [{"role", "content"}]，用于指代消解
    # F12：每个**子查询**的检索条数（1-20，缺省 5）。由编排边界（graph）统一归一化，
    # RetrievalAgent 只读取并按 [1, 20] 再钳制一次；多子查询合并后的总量仍受
    # agentic_max_chunks / agentic_max_context_chars 预算约束。
    top_k: int

    # === Planner 输出 ===
    plan: list[SubQuery]                  # 子查询列表

    # === 执行状态 ===
    current_query_index: int               # 当前执行到第几个子查询（从 0 开始）
    retrieved_chunks: list[dict]           # 已检索到的所有片段 [{chunk_id, content, ...}]

    # === Critic 输出 ===
    critic_verdict: Optional[CriticVerdict]

    # === Synthesizer 输出 ===
    answer: str                           # 最终答案
    citations: list[Citation]             # 引用来源列表
    confidence_score: float               # 答案置信度 (0-1)
    citation_valid: bool                  # 引用是否通过程序化强校验

    # === 控制字段 ===
    iterations: int                       # 迭代计数（防死循环，上限 3-5）
    max_iterations: int                   # 迭代上限（报告 depth 控制，问答默认 3）
    report_mode: bool                     # True 时 Synthesizer 走报告模式
    access_scope: Optional[dict]           # 本次请求的租户/所有者边界
    # F29：规范化后的检索过滤条件（RetrievalFilters.to_state()）；None = 无额外约束。
    # 每轮 retrieval（含 Critic 追加的子查询）都从 state 读取同一份条件。
    filters: Optional[dict]
