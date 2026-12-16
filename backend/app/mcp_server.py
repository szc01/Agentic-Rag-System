"""MCP Server：把 Agentic RAG 核心能力以标准 MCP 工具暴露给外部 Agent / 客户端。

设计动机（对应面试口径「MCP 端点把系统工具以标准 JSON-RPC 2.0 形式暴露」）：
  - 外部 Agent（Claude Desktop / IDE / 其他 LLM 应用）无需了解内部实现，
    通过 tools/list 发现能力、tools/call 调用工具即可接入本系统。
  - 工具描述即「模型要读的文本」，此处全部写成简洁、无歧义、无副作用说明的
    安全描述，避免工具投毒类注入。

两种传输方式（与 MCP 协议一致）：
  - Streamable HTTP：由 FastAPI 挂载在 /mcp（远程客户端直连，主流方式）
  - stdio：python -m app.mcp_server（本地客户端 / 调试）

暴露的工具：
  - hybrid_search          单轮混合检索（BM25 + 向量 + RRF + Reranker），返回原始证据片段
  - agentic_search         Agentic 多步检索问答（Planner→Retrieval→Critic→Synthesizer）
  - generate_report        Agentic 调研报告（Markdown 全文）
  - knowledge_base_stats   知识库统计（文档数 / 分片数）
"""
from __future__ import annotations

import asyncio
import logging
import sys

from fastapi import HTTPException
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import settings
from app.database import AsyncSessionLocal
from app.security import user_from_token
from app.access import AccessScope
from app.rate_limit import (
    RateLimitExceeded,
    enforce_llm_quota,
    enforce_rate_limit,
    mcp_rate_limit_key,
    mcp_tool_limiters,
)
from app.retrieval_filters import RetrievalFilters, coerce_filters
from app.services.llm import LLMCostLimitError
from app.thread_ids import MAX_THREAD_ID_CHARS, validate_thread_id
from app.usage import track_usage
from app.utils.citation import as_optional_int, citation_page_num

logger = logging.getLogger(__name__)

# 工具入参长度上限（与 REST 层对齐，防止单次调用注入超长文本拖垮 LLM / 检索）
_MAX_QUERY_CHARS = 2000
_MAX_TOPIC_CHARS = 500

# 为什么入参校验抛 ToolError 而不是 ValueError（实测结论，别改回去）：
#   mcp SDK 把工具异常分成两类——
#     · ToolError（以及 ResourceError）：**预期内的失败**，消息原样进
#       CallToolResult.content，客户端模型能读到，可以据此自我修正后重试；
#     · 其它任何异常（含 ValueError）：一律视为 crash，SDK 包装成
#       UnexpectedToolError("Error executing tool <name>")，**原始消息只留在服务端日志**。
#   2026-09-22 走真实 stdio 链路实测：`hybrid_search(query=<3000 字>)` 客户端收到的
#   content 只有 "Error executing tool hybrid_search" —— 写好的「query 过长（>2000
#   字符），请精简后重试」完全没传出去，模型拿到的是死胡同错误，无法自愈。
#   依据：mcp/server/mcpserver/tools/base.py 的 except 分支（ToolError 保消息、
#   except Exception 丢消息），以及 exceptions.py 中 ToolError 的 docstring。

# 单例：FastAPI 挂载（streamable_http_app）与 stdio 入口共用同一实例
mcp = MCPServer(
    name=settings.mcp_name,
    version=settings.mcp_version,
    title="Agentic RAG 企业智能搜索",
    description="企业知识库检索：混合检索 + 多智能体编排 + 引用溯源",
    instructions=(
        "通过本服务可以检索企业知识库并生成带引用的回答或调研报告。"
        "处理自然语言问题时优先使用 agentic_search；"
        "需要原始检索片段、调试检索质量时用 hybrid_search；"
        "需要完整调研长文时用 generate_report。"
    ),
)


# 会话命名空间（租户 + 用户 + 原始 thread_id）统一在 app/thread_ids.py 与 graph 层，
# 本模块只负责：校验入参格式 → 解析 access_scope → 透传原始 thread_id。


async def _caller_user(ctx: "Context | None", db):
    """解析出**经过校验**的调用方用户名，用于给会话命名空间加归属前缀。

    为什么敢用请求头做身份：SDK 在 `Context.headers` 的 docstring 里明确警告
    「Headers are client-supplied input - never treat one as an identity
    assertion」。这里之所以成立，是因为取的是本系统自己签发的 JWT，并且走
    `user_from_token` —— 会验签名、验过期、查库确认用户存在且启用、比对令牌
    版本。任何一步不过（或压根没有 HTTP 头），一律退回匿名，绝不因此放行到
    别人的会话里。

    stdio 传输没有 HTTP 请求，`ctx.headers` 会抛 ValueError（SDK 语义：
    「Context is not available outside of a request」），同样退回匿名。
    """
    if ctx is None:
        return None
    try:
        headers = ctx.headers
    except ValueError:
        return None
    if not headers:
        return None

    auth = headers.get("authorization") or headers.get("Authorization") or ""
    if not auth.lower().startswith("bearer "):
        return None
    try:
        user = await user_from_token(auth[7:].strip(), db)
    except HTTPException:
        return None
    return user


async def _caller_scope(ctx: "Context | None", db) -> AccessScope:
    if not settings.auth_enabled:
        return AccessScope()
    user = await _caller_user(ctx, db)
    if user is None:
        raise ToolError("无法确认调用方身份，拒绝访问知识库")
    return AccessScope(
        tenant_id=user.tenant_id or "default",
        owner_id=user.id,
        # 平台超管与租户管理员都读本租户全量数据；超管身份不在这里绕过租户隔离
        is_admin=user.role in ("admin", "superadmin"),
        demo_mode=False,
    )


def _enforce_mcp_limits(
    tool_name: str,
    ctx: "Context | None",
    scope: AccessScope,
    *,
    consume_llm_quota: bool = False,
    operation: str = "",
) -> None:
    """MCP 工具入口限流/配额检查；超限必须抛 ToolError 让客户端读到等待提示。"""
    identity = mcp_rate_limit_key(ctx, scope)
    try:
        enforce_rate_limit(
            mcp_tool_limiters[tool_name],
            identity,
            f"MCP 工具 {tool_name} 调用过于频繁",
        )
        if consume_llm_quota:
            enforce_llm_quota(identity, operation or f"MCP {tool_name}")
    except RateLimitExceeded as exc:
        raise ToolError(str(exc)) from exc


def _parse_tool_filters(filters: dict | None) -> RetrievalFilters | None:
    """F29：MCP 工具 filters 入参走与 REST 同一套校验。

    非法输入必须抛 ``ToolError``（SDK 只把 ToolError 的消息原样传给客户端；
    ValueError 会被当成 crash，模型只看到 "Error executing tool ..."）。
    """
    try:
        return coerce_filters(filters)
    except ValueError as exc:
        raise ToolError(f"filters 非法: {exc}") from exc


# ── 工具 1：单轮混合检索 ──────────────────────────────────

@mcp.tool(
    name="hybrid_search",
    title="混合检索",
    description=(
        "单轮混合检索：对知识库执行 BM25 稀疏 + 向量稠密 + RRF 融合 + Reranker 精排，"
        "返回 Top-K 相关分片及其来源文档。适合获取原始检索证据、调试检索质量。"
    ),
)
async def hybrid_search(
    query: str,
    top_k: int = 5,
    filters: dict | None = None,
    ctx: Context | None = None,
) -> str:
    """混合检索工具：query 为检索语句，top_k 为返回条数（1-20），
    filters 为可选元数据过滤（document_ids / file_types / metadata）。
    """
    from app.services.embedding import embedding_service
    from app.services.retriever import enhancement_uses_llm, retriever

    if len(query) > _MAX_QUERY_CHARS:
        raise ToolError(f"query 过长（>{_MAX_QUERY_CHARS} 字符），请精简后重试")
    top_k = max(1, min(int(top_k), 20))
    parsed_filters = _parse_tool_filters(filters)

    async with AsyncSessionLocal() as db:
        scope = await _caller_scope(ctx, db)
        # R10-1：hybrid_search 默认 enhance="auto"，查询改写/HyDE 任一启用时会调用 LLM，
        # 必须同步消费配额；检索调用必须包在 track_usage() 内，否则成本预算永远累计为 0。
        _enforce_mcp_limits(
            "hybrid_search",
            ctx,
            scope,
            consume_llm_quota=enhancement_uses_llm(retriever),
            operation="MCP hybrid_search",
        )
        try:
            query_embedding = await asyncio.to_thread(embedding_service.embed_query, query)
            with track_usage():
                results = await retriever.hybrid_search(
                    query,
                    query_embedding,
                    db,
                    top_k=top_k,
                    access_scope=scope,
                    filters=parsed_filters,
                )
        except LLMCostLimitError as exc:
            raise ToolError(str(exc)) from exc

    if not results:
        return "（未检索到相关内容）"

    lines = []
    for i, r in enumerate(results, 1):
        section = r.metadata.get("section", "") if r.metadata else ""
        title_part = f"《{r.document_title}》" + (f" - {section}" if section else "")
        # F20：有页码时补“第 N 页”，无页码保持原格式
        page = citation_page_num(r.metadata)
        if page is not None:
            title_part += f" · 第{page}页"
        lines.append(f"[{i}] {title_part}  (score={r.final_score:.4f})\n{(r.content or '')[:300]}")
    return "\n\n".join(lines)


# ── 工具 2：Agentic 多步检索问答 ──────────────────────────

@mcp.tool(
    name="agentic_search",
    title="Agentic 多步检索问答",
    description=(
        "用 Planner→Retrieval→Critic→Synthesizer 四智能体编排回答自然语言问题："
        "自动拆解子查询、信息不足时 Critic 自动补查、最终生成带 [n] 引用的答案与置信度。"
        "top_k 控制每个子查询的检索条数（1-20，缺省 5）。"
        "适合复杂、需要多角度信息的问题。"
    ),
)
async def agentic_search(
    question: str,
    thread_id: str | None = None,
    top_k: int = 5,
    filters: dict | None = None,
    ctx: Context | None = None,
) -> str:
    """Agentic 问答工具：question 为自然语言问题，thread_id 可选（传入可跨轮恢复会话），
    top_k 为每个子查询的检索条数（1-20，缺省 5），
    filters 为可选元数据过滤（document_ids / file_types / metadata）。

    thread_id 只做格式校验后**原样**传给 graph；「租户 + 用户」命名空间由
    app/thread_ids.py 在 checkpointer 写入处统一拼接（REST 走的是同一套规则）。
    ctx 由 MCP SDK 自动注入，**不会**出现在工具的输入参数表里（客户端看不到它）。
    """
    from app.graph import run_agentic_query

    if len(question) > _MAX_QUERY_CHARS:
        raise ToolError(f"question 过长（>{_MAX_QUERY_CHARS} 字符），请精简后重试")
    if thread_id is not None and len(thread_id) > MAX_THREAD_ID_CHARS:
        raise ToolError(f"thread_id 过长（>{MAX_THREAD_ID_CHARS} 字符）")
    if thread_id is not None:
        try:
            validate_thread_id(thread_id)
        except ValueError as exc:
            # 必须是 ToolError：ValueError 会被 SDK 当成 crash，提示传不到模型手里
            raise ToolError(str(exc)) from exc
    # F12：与 hybrid_search 同一套钳制口径（1-20）
    top_k = max(1, min(int(top_k), 20))
    parsed_filters = _parse_tool_filters(filters)

    async with AsyncSessionLocal() as db:
        scope = await _caller_scope(ctx, db)
        _enforce_mcp_limits(
            "agentic_search",
            ctx,
            scope,
            consume_llm_quota=True,
            operation="MCP agentic_search",
        )
        try:
            with track_usage():
                result = await run_agentic_query(
                    question,
                    db,
                    thread_id=thread_id,
                    access_scope=scope,
                    top_k=top_k,
                    filters=parsed_filters,
                )
        except LLMCostLimitError as exc:
            raise ToolError(str(exc)) from exc

    answer = result.get("answer", "")
    citations = result.get("citations", [])
    trace = result.get("trace", {})

    lines = [answer]
    lines.append(
        f"（置信度 {result.get('confidence_score', 0.0):.2f}，"
        f"迭代 {trace.get('iterations', 0)} 轮，检索 {trace.get('chunks_retrieved', 0)} 个分片）"
    )
    if citations:
        lines.append("引用来源：")
        for i, c in enumerate(citations, 1):
            section = c.get("section", "")
            title_part = f"《{c['document_title']}》" + (f" - {section}" if section else "")
            # F20：引用来源带页码；没有页码时输出与旧版一致
            page = as_optional_int(c.get("page_num"))
            if page is not None:
                title_part += f" · 第{page}页"
            lines.append(f"[{i}] {title_part}")
    return "\n".join(lines)


# ── 工具 3：Agentic 调研报告 ──────────────────────────────

@mcp.tool(
    name="generate_report",
    title="生成调研报告",
    description=(
        "对指定主题执行 Agentic 调研，输出完整 Markdown 调研报告"
        "（含摘要、多角度分析、带引用的结论）。depth 控制检索深度（1-5）。"
    ),
)
async def generate_report(
    topic: str,
    depth: int = 3,
    filters: dict | None = None,
    ctx: Context | None = None,
) -> str:
    """调研报告工具：topic 为主题，depth 为检索深度（1-5），filters 为可选元数据过滤。"""
    from app.graph import run_agentic_report

    if len(topic) > _MAX_TOPIC_CHARS:
        raise ToolError(f"topic 过长（>{_MAX_TOPIC_CHARS} 字符），请精简后重试")
    depth = max(1, min(int(depth), 5))
    parsed_filters = _parse_tool_filters(filters)

    async with AsyncSessionLocal() as db:
        scope = await _caller_scope(ctx, db)
        _enforce_mcp_limits(
            "generate_report",
            ctx,
            scope,
            consume_llm_quota=True,
            operation="MCP generate_report",
        )
        try:
            with track_usage():
                result = await run_agentic_report(
                    topic, depth, db, access_scope=scope, filters=parsed_filters
                )
        except LLMCostLimitError as exc:
            raise ToolError(str(exc)) from exc
    return result.get("answer", "")


# ── 工具 4：知识库统计 ────────────────────────────────────

@mcp.tool(
    name="knowledge_base_stats",
    title="知识库统计",
    description="返回知识库概览：文档数、分片数。用于了解当前可检索的数据范围。",
)
async def knowledge_base_stats(ctx: Context | None = None) -> str:
    """知识库统计工具：无需参数。"""
    from sqlalchemy import func, select

    from app.models.chunk import Chunk
    from app.models.document import Document

    async with AsyncSessionLocal() as db:
        scope = await _caller_scope(ctx, db)
        _enforce_mcp_limits("knowledge_base_stats", ctx, scope)
        doc_count = (
            await db.execute(
                select(func.count(Document.id)).where(*scope.conditions(Document))
            )
        ).scalar_one()
        chunk_count = (
            await db.execute(
                select(func.count(Chunk.id)).where(*scope.conditions(Chunk))
            )
        ).scalar_one()
    return f"文档数: {doc_count}\n分片数: {chunk_count}"


# ── 挂载入口 ──────────────────────────────────────────────

class MCPAuthMiddleware:
    """MCP 端点 Bearer 鉴权（纯 ASGI 中间件）。

    背景：streamable_http_app 的 DNS rebinding 防护只校验 Host 头，而 Host 由客户端
    自由指定，任意能连通端口的客户端伪造 `Host: localhost` 即可匿名调用全部工具
    （含会真实消耗 LLM 额度的 agentic_search / generate_report）。因此在其外层
    再加一道 Bearer Token 校验。

    这里复用业务侧同一个 `user_from_token`：签名/过期 + 用户存在 + 启用中 +
    令牌版本（改密后失效）全部校验。代价是每次 MCP 请求多一次 SELECT——用一次
    轻量查询换「用户被停用/删除后旧令牌仍可调用工具」的口子，值得。

    auth_enabled=False（本地演示）时直接放行，行为不变；DB 不可用时校验抛异常
    => 请求失败（fail-closed），不会退化成匿名放行。
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not settings.auth_enabled:
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        auth = headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            await self._reject(scope, receive, send)
            return
        try:
            async with AsyncSessionLocal() as db:
                await user_from_token(auth[7:].strip(), db)
        except HTTPException:
            await self._reject(scope, receive, send)
            return
        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": "MCP 端点需要有效的 Bearer Token，请先 POST /api/auth/login 获取"},
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)


def _csv(value: str) -> list[str]:
    """逗号分隔配置 → 去空白/空项的列表。"""
    return [item.strip() for item in value.split(",") if item.strip()]


def get_transport_security():
    """从配置构造 DNS rebinding 防护白名单。

    为什么必须显式传：`streamable_http_app` 只在 `transport_security is None` 且
    host 为本机时自动开启防护，其内置白名单写死为
    `["127.0.0.1:*", "localhost:*", "[::1]:*"]`。两个后果：
      1. 模式带 `:*`，所以 `Host: 127.0.0.1`（无端口）会被 421 —— 本地用
         TestClient 或 curl 不带端口时就会踩到；
      2. 部署到真实域名后，Host 既不是 127.0.0.1 也不是 localhost，**每个请求**
         都会被 421 Misdirected Request 拒掉，且这发生在我们的鉴权中间件之内、
         路由之前，现象是「/mcp 完全不可用」而非「鉴权失败」。
    显式接管后，默认仍是"仅本机"，部署时通过 MCP_ALLOWED_HOSTS 加域名即可。
    """
    from mcp.server.transport_security import TransportSecuritySettings

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_csv(settings.mcp_allowed_hosts),
        allowed_origins=_csv(settings.mcp_allowed_origins),
    )


def get_mcp_app():
    """返回 MCP Streamable HTTP 的 Starlette 应用（不含鉴权，鉴权在挂载处包一层）。

    注意：返回内层 Starlette 应用而非中间件包装对象——它是 mount 子应用，框架不会
    自动执行其 lifespan，主应用 lifespan 需要拿到它的 `.router.lifespan_context`
    来初始化内部 session manager 的 task group（否则请求报 "Task group is not
    initialized"）。鉴权包装放在 app/__init__.py 的 mount 处。

    streamable_http_path 传 '/' —— mcp 2.x 的 streamable_http_app 内部路由默认就是
    '/mcp'，若再挂载到 '/mcp' 会叠成 '/mcp/mcp'；改为 '/' 后外部端点即 /mcp/
    （POST /mcp 由框架 307 重定向到 /mcp/，主流 MCP 客户端都会跟随）。
    """
    return mcp.streamable_http_app(
        streamable_http_path="/",
        transport_security=get_transport_security(),
    )


if __name__ == "__main__":
    # stdio 模式：本地 MCP 客户端（Claude Desktop 等）直接执行本模块即可接入
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logger.info("MCP Server（stdio 模式）启动: %s v%s", settings.mcp_name, settings.mcp_version)
    asyncio.run(mcp.run_stdio_async())
