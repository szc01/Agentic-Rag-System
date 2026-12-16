"""搜索/问答相关 Pydantic 模型"""
from pydantic import BaseModel, Field
from typing import Optional

from app.thread_ids import THREAD_ID_PATTERN
from app.retrieval_filters import RetrievalFilters


class CitationItem(BaseModel):
    """引用来源

    F20：除卡片摘要（content_snippet，前 100 字）外，再给可定位到原文的坐标
    （页码 / 片段序号 / 文档 id）与被引原文（chunk_content，上限 2000 字，
    用于人工核对）。全部带默认值，旧历史数据（localStorage）缺字段也能渲染。
    """
    chunk_id: int
    document_title: str
    section: str = ""
    content_snippet: str  # 引用的原文片段（前100字）
    page_num: Optional[int] = None  # PDF 页码（无分页文档为 None）
    chunk_index: Optional[int] = None  # 片段在文档内的序号（从 0 起）
    document_id: Optional[int] = None
    chunk_content: str = ""  # 被引片段原文（≤ 2000 字）


class ChatMessage(BaseModel):
    """对话消息（SSE 流式 & 多轮历史用）"""
    role: str  # user / assistant / system
    # 与 history_max_chars_per_message 对齐：前端超长答案需先裁剪再发送
    content: str = Field(..., max_length=2000)
    citations: list[CitationItem] = []
    confidence_score: float = 0.0


class SearchRequest(BaseModel):
    """搜索请求"""
    question: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    top_k: int = Field(default=5, ge=1, le=20, description="返回结果数量")
    use_agentic: bool = Field(default=True, description="是否使用多步 Agentic 检索")
    stream: bool = Field(default=False, description="是否 SSE 流式返回")
    history: list[ChatMessage] | None = Field(
        default=None,
        max_length=50,
        description="多轮对话历史（最近的 user/assistant 消息，用于指代消解）",
    )
    thread_id: Optional[str] = Field(
        default=None,
        pattern=THREAD_ID_PATTERN,
        description=(
            "会话 ID（非空时启用 checkpointer 跨请求恢复历史）。"
            "只允许字母、数字、点、下划线、连字符，长度 1-128；"
            "服务端会拼上租户+用户命名空间后再作为 checkpointer key。"
        ),
    )
    # F29：检索元数据过滤；None/空对象 = 不额外约束。非法输入由 Pydantic 返回 422。
    filters: Optional[RetrievalFilters] = Field(
        default=None,
        description="文档/文件类型/分片元数据过滤条件（与租户边界 AND）",
    )


class SearchResponse(BaseModel):
    """搜索/问答响应"""
    answer: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    citations: list[CitationItem] = []
    citation_valid: bool = False
    usage: dict = {}
    retrieval_details: dict = {}  # 检索过程详情（用于调试）
    latency_ms: int = 0
    query_log_id: Optional[int] = None  # 本次查询日志 ID（用于提交用户反馈）


class QueryFeedbackRequest(BaseModel):
    """用户反馈请求"""
    query_log_id: int
    feedback: str = Field(..., pattern="^(helpful|not_helpful)$")
