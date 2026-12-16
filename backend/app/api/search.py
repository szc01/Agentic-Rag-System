"""搜索/问答 API：普通搜索 + Agentic 多步检索 + SSE 流式"""
import asyncio
import json
import logging
import time

from fastapi import APIRouter, Query, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.database import get_db
from app.models.query_log import QueryLog
from app.schemas.query import SearchRequest, SearchResponse, QueryFeedbackRequest
from app.retrieval_filters import RetrievalFilters, parse_filters_param
from app.graph import run_agentic_query, run_agentic_query_stream
from app.access import AccessScope, coerce_scope, get_access_scope
from app.rate_limit import (
    RateLimitExceeded,
    enforce_llm_quota,
    enforce_rate_limit,
    rest_rate_limit_key,
    search_chat_limiter,
    search_get_limiter,
    search_stream_limiter,
)
from app.services.llm import LLMCostLimitError
from app.services.retriever import enhancement_uses_llm, retriever
from app.services.embedding import embedding_service
from app.security_guard import guard_user_input, redact_pii
from app.usage import track_usage
from app.utils.history import normalize_history
from app.utils.citation import (
    CITATION_CHUNK_CONTENT_LIMIT,
    INSUFFICIENT_EVIDENCE_ANSWER,
    citation_page_num,
)
from app.services.evidence import has_sufficient_evidence

logger = logging.getLogger(__name__)

router = APIRouter()


def _search_may_call_llm(use_agentic: bool) -> bool:
    """该搜索入口是否可能调用 LLM：agentic 必调；单轮仅在查询增强启用时调。"""
    return bool(use_agentic or enhancement_uses_llm(retriever))


def _enforce_search_limits(
    http_request: Request,
    access_scope: AccessScope,
    limiter,
    reason: str,
    *,
    consume_llm_quota: bool,
    operation: str,
) -> None:
    """在进入检索/嵌入/LLM 前完成短窗口限流与（可选）LLM 配额检查。"""
    identity = rest_rate_limit_key(http_request, access_scope)
    try:
        enforce_rate_limit(limiter, identity, reason)
        if consume_llm_quota:
            enforce_llm_quota(identity, operation)
    except RateLimitExceeded as exc:
        raise exc.to_http_exception() from exc


def _cost_limit_http_exception(exc: LLMCostLimitError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=str(exc),
        headers={"Retry-After": "1"},
    )


async def _single_round_search(
    q: str,
    top_k: int,
    db: AsyncSession,
    access_scope: AccessScope | None = None,
    filters: RetrievalFilters | None = None,
) -> dict:
    """单轮混合检索（不走 Agent 编排），结果转成与 agentic 一致的字典结构。"""
    query_embedding = await asyncio.to_thread(embedding_service.embed_query, q)
    results = await retriever.hybrid_search(
        q,
        query_embedding,
        db,
        top_k=top_k,
        access_scope=access_scope,
        filters=filters,
    )

    # F21：同一套证据门限（rerank 优先、无 rerank 用 vector）。
    # 单轮本来就不调 LLM，但低相关度片段拼出来的「答案」同样会误导用户。
    if not has_sufficient_evidence(results):
        return {
            "answer": INSUFFICIENT_EVIDENCE_ANSWER,
            "citations": [],
            "confidence_score": 0.0,
            "citation_valid": False,
            "trace": {
                "iterations": 0,
                "sub_queries": [q],
                "chunks_retrieved": len(results),
                "critic_verdict": None,
            },
        }

    citations = [
        {
            "chunk_id": r.chunk_id,
            "document_title": r.document_title,
            "section": r.metadata.get("section", ""),
            "content_snippet": (r.content or "")[:100],
            # F20：单轮路径同样给定位信息与被引原文，字段口径与 agentic 一致
            "page_num": citation_page_num(r.metadata),
            "chunk_index": r.chunk_index,
            "document_id": r.document_id or None,
            "chunk_content": (r.content or "")[:CITATION_CHUNK_CONTENT_LIMIT],
        }
        for r in results
    ]
    # 简版答案：直接拼接 top 片段，标注来源（非 LLM 生成）
    answer_parts = []
    for index, r in enumerate(results[:3], 1):
        answer_parts.append(
            f"《{r.document_title}》[{index}]: {redact_pii(r.content[:300]).text}"
        )
    answer = "\n\n".join(answer_parts) if answer_parts else "（未检索到相关内容）"

    confidence = max((r.final_score for r in results), default=0.0)

    return {
        "answer": answer,
        "citations": citations,
        "confidence_score": confidence,
        "citation_valid": bool(citations),
        "trace": {
            "iterations": 0,
            "sub_queries": [q],
            "chunks_retrieved": len(results),
            "critic_verdict": None,
        },
    }


async def _do_search(
    q: str,
    top_k: int,
    use_agentic: bool,
    db: AsyncSession,
    history: list[dict] | None = None,
    thread_id: str | None = None,
    access_scope: AccessScope | None = None,
    filters: RetrievalFilters | None = None,
) -> dict:
    """执行检索（agentic 或单轮），返回统一结构字典。"""
    if use_agentic:
        # F12：top_k 不只服务单轮检索，Agentic 路径也一路传到每轮 retrieval state
        return await run_agentic_query(
            q,
            db,
            history=history,
            thread_id=thread_id,
            access_scope=access_scope,
            top_k=top_k,
            filters=filters,
        )
    return await _single_round_search(
        q, top_k, db, access_scope=access_scope, filters=filters
    )


async def _write_query_log(
    db: AsyncSession,
    *,
    question: str,
    answer: str,
    citations: list,
    confidence_score: float,
    retrieval_details: dict,
    latency_ms: int,
    use_agentic: bool,
    status: str = "success",
    error: str | None = None,
    access_scope: AccessScope | None = None,
    usage: dict | None = None,
) -> int | None:
    """写一条 QueryLog（失败只记日志、不抛，避免影响主流程）。

    Returns:
        query_log_id（写库失败返回 None）
    """
    from app.models.query_log import QueryLog
    try:
        log = QueryLog(
            tenant_id=(access_scope or AccessScope()).tenant_id,
            owner_id=(access_scope or AccessScope()).owner_id,
            question=redact_pii(question).text,
            answer=redact_pii((answer or "")[:500]).text,
            citations=citations or [],
            confidence_score=confidence_score,
            retrieval_details=retrieval_details or {},
            latency_ms=latency_ms,
            use_agentic=use_agentic,
            status=status,
            error=error,
            llm_tokens_used=int((usage or {}).get("total_tokens", 0)),
            prompt_tokens=int((usage or {}).get("prompt_tokens", 0)),
            completion_tokens=int((usage or {}).get("completion_tokens", 0)),
            estimated_cost_cny=float((usage or {}).get("estimated_cost_cny", 0.0)),
        )
        db.add(log)
        await db.commit()
        try:
            from app.metrics import LLM_COST_CNY, LLM_TOKENS

            usage = usage or {}
            LLM_TOKENS.labels("prompt", "query").inc(int(usage.get("prompt_tokens", 0)))
            LLM_TOKENS.labels("completion", "query").inc(
                int(usage.get("completion_tokens", 0))
            )
            LLM_COST_CNY.labels("query").inc(float(usage.get("estimated_cost_cny", 0.0)))
        except Exception:
            pass
        return log.id
    except Exception:
        logger.exception("写入 query_log 失败")
        try:
            await db.rollback()
        except Exception:
            pass
        return None


async def _search_and_log(
    q: str,
    top_k: int,
    use_agentic: bool,
    db: AsyncSession,
    history: list[dict] | None = None,
    thread_id: str | None = None,
    access_scope: AccessScope | None = None,
    filters: RetrievalFilters | None = None,
) -> dict:
    """执行检索 + 落库 QueryLog，返回统一结构字典（含 query_log_id）。

    失败时也会记一条 status=error 的日志，再向上抛出原始异常。
    """
    start = time.time()
    try:
        prepared = guard_user_input(q)
        q = prepared.text
        with track_usage() as usage_totals:
            result = await _do_search(
                q,
                top_k,
                use_agentic,
                db,
                history=history,
                thread_id=thread_id,
                access_scope=access_scope,
                filters=filters,
            )
        usage = usage_totals.to_dict()
    except Exception as e:
        elapsed = int((time.time() - start) * 1000)
        await _write_query_log(
            db,
            question=q,
            answer="",
            citations=[],
            confidence_score=0.0,
            retrieval_details={},
            latency_ms=elapsed,
            use_agentic=use_agentic,
            status="error",
            error=f"{type(e).__name__}: {e}",
            access_scope=access_scope,
        )
        raise

    elapsed = int((time.time() - start) * 1000)
    result["latency_ms"] = result.get("latency_ms") or elapsed

    trace = result.get("trace") or {}
    result["query_log_id"] = await _write_query_log(
        db,
        question=q,
        answer=result.get("answer", ""),
        citations=result.get("citations", []),
        confidence_score=result.get("confidence_score", 0.0),
        retrieval_details={
            "sub_queries": trace.get("sub_queries", []),
            "iterations": trace.get("iterations", 0),
            "chunks_retrieved": trace.get("chunks_retrieved", 0),
        },
        latency_ms=result["latency_ms"],
        use_agentic=use_agentic,
        access_scope=access_scope,
        usage=usage,
    )
    result["usage"] = usage
    return result


@router.get("", response_model=SearchResponse)
async def search(
    q: str = Query(..., min_length=1, max_length=2000, description="搜索关键词"),
    top_k: int = Query(default=5, ge=1, le=20),
    use_agentic: bool = Query(default=True),
    filters: str | None = Query(
        default=None,
        description=(
            "F29 检索过滤条件（JSON 字符串，需 URL 编码）。示例："
            '{"document_ids":[1,2],"file_types":["pdf"],"metadata":{"is_table":true}}'
        ),
    ),
    http_request: Request = None,
    db: AsyncSession = Depends(get_db),
    access_scope: AccessScope = Depends(get_access_scope),
):
    """同步搜索接口：默认走 Agentic 多步检索，use_agentic=False 走单轮混合检索"""
    try:
        parsed_filters = parse_filters_param(filters)
    except ValueError as exc:
        # 解析/校验失败必须是 422，不能让 JSON 错误冒成 500
        raise HTTPException(status_code=422, detail=f"filters 非法: {exc}") from exc
    _enforce_search_limits(
        http_request,
        access_scope,
        search_get_limiter,
        "搜索请求过于频繁",
        consume_llm_quota=_search_may_call_llm(use_agentic),
        operation="搜索问答",
    )
    try:
        result = await _search_and_log(
            q,
            top_k,
            use_agentic,
            db,
            access_scope=access_scope,
            filters=parsed_filters,
        )
    except LLMCostLimitError as exc:
        raise _cost_limit_http_exception(exc) from exc
    return SearchResponse(
        answer=result["answer"],
        confidence_score=result["confidence_score"],
        citations=result["citations"],
        retrieval_details=result["trace"],
        latency_ms=result.get("latency_ms", 0),
        query_log_id=result.get("query_log_id"),
        citation_valid=result.get("citation_valid", False),
        usage=result.get("usage", {}),
    )


@router.post("/chat", response_model=SearchResponse)
async def chat(
    request: SearchRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    access_scope: AccessScope = Depends(get_access_scope),
):
    """POST 方式的问答接口"""
    _enforce_search_limits(
        http_request,
        access_scope,
        search_chat_limiter,
        "对话请求过于频繁",
        consume_llm_quota=_search_may_call_llm(request.use_agentic),
        operation="搜索问答",
    )
    try:
        result = await _search_and_log(
            request.question,
            request.top_k,
            request.use_agentic,
            db,
            history=normalize_history(request.history),
            thread_id=request.thread_id,
            access_scope=access_scope,
            filters=request.filters,
        )
    except LLMCostLimitError as exc:
        raise _cost_limit_http_exception(exc) from exc
    return SearchResponse(
        answer=result["answer"],
        confidence_score=result["confidence_score"],
        citations=result["citations"],
        retrieval_details=result["trace"],
        latency_ms=result.get("latency_ms", 0),
        query_log_id=result.get("query_log_id"),
        citation_valid=result.get("citation_valid", False),
        usage=result.get("usage", {}),
    )


@router.post("/feedback")
async def submit_feedback(
    request: QueryFeedbackRequest,
    db: AsyncSession = Depends(get_db),
    access_scope: AccessScope = Depends(get_access_scope),
):
    """用户反馈：更新 QueryLog.user_feedback 字段。"""
    access_scope = coerce_scope(access_scope)
    log = (
        await db.execute(
            select(QueryLog).where(
                QueryLog.id == request.query_log_id,
                *access_scope.conditions(QueryLog),
            )
        )
    ).scalar_one_or_none()
    if log is None:
        raise HTTPException(status_code=404, detail=f"查询日志 {request.query_log_id} 不存在")

    log.user_feedback = request.feedback
    await db.commit()
    return {"query_log_id": request.query_log_id, "feedback": request.feedback}


async def _stream_search(
    question: str,
    top_k: int,
    use_agentic: bool,
    db: AsyncSession,
    history: list[dict] | None = None,
    thread_id: str | None = None,
    access_scope: AccessScope | None = None,
    filters: RetrievalFilters | None = None,
):
    """流式检索：yield (event, data_json) 元组，供 SSE 端点与测试复用。

    事件序列：
        retrieval   —— 编排进度（子查询/迭代）
        token       —— 逐 token 文本
        citations   —— 引用列表
        done        —— 含 confidence / query_log_id / latency / trace
        error       —— 异常时的错误信息（其后仍会跟 done）
    """
    start = time.time()

    try:
        question = guard_user_input(question).text
        result = None
        answer_parts: list[str] = []
        with track_usage() as usage_totals:
            if use_agentic:
                async for evt in run_agentic_query_stream(
                    question,
                    db,
                    history=history,
                    thread_id=thread_id,
                    access_scope=access_scope,
                    top_k=top_k,
                    filters=filters,
                ):
                    if evt["type"] == "status":
                        yield ("retrieval", json.dumps(evt, ensure_ascii=False))
                    elif evt["type"] == "token":
                        answer_parts.append(evt["content"])
                        yield ("token", json.dumps(evt["content"], ensure_ascii=False))
                    elif evt["type"] == "result":
                        result = evt
            else:
                yield ("retrieval", json.dumps(
                    {"stage": "retrieval", "mode": "single_round"}, ensure_ascii=False
                ))
                result = await _single_round_search(
                    question, top_k, db, access_scope=access_scope, filters=filters
                )
                answer_parts.append(result["answer"])
                yield ("token", json.dumps(result["answer"], ensure_ascii=False))

        usage = usage_totals.to_dict()

        latency_ms = result.get("latency_ms") or int((time.time() - start) * 1000)
        answer = result.get("answer") or "".join(answer_parts)
        trace = result.get("trace") or {}

        # 流式结束后统一落库
        query_log_id = await _write_query_log(
            db,
            question=question,
            answer=answer,
            citations=result.get("citations", []),
            confidence_score=result.get("confidence_score", 0.0),
            retrieval_details={
                "sub_queries": trace.get("sub_queries", []),
                "iterations": trace.get("iterations", 0),
                "chunks_retrieved": trace.get("chunks_retrieved", 0),
            },
            latency_ms=latency_ms,
            use_agentic=use_agentic,
            access_scope=access_scope,
            usage=usage,
        )

        yield ("citations", json.dumps(result.get("citations", []), ensure_ascii=False))
        yield ("done", json.dumps({
            "confidence_score": result.get("confidence_score", 0.0),
            "citation_valid": result.get("citation_valid", False),
            "answer": answer,
            "usage": usage,
            "query_log_id": query_log_id,
            "latency_ms": latency_ms,
            "trace": trace,
        }, ensure_ascii=False))
    except Exception as e:
        logger.exception("流式检索失败")
        latency_ms = int((time.time() - start) * 1000)
        await _write_query_log(
            db,
            question=question,
            answer="",
            citations=[],
            confidence_score=0.0,
            retrieval_details={},
            latency_ms=latency_ms,
            use_agentic=use_agentic,
            status="error",
            error=f"{type(e).__name__}: {e}",
            access_scope=access_scope,
        )
        yield ("error", json.dumps({"message": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
        yield ("done", json.dumps({
            "confidence_score": 0.0,
            "query_log_id": None,
            "latency_ms": latency_ms,
            "trace": {},
        }, ensure_ascii=False))


@router.post("/chat/stream")
async def chat_stream(
    request: SearchRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    access_scope: AccessScope = Depends(get_access_scope),
):
    """SSE 流式问答：先推 retrieval 进度 → 逐 token → 最后 citations / done"""
    # SSE 限流/配额必须在创建 EventSourceResponse 之前判定，超限直接 HTTP 429，
    # 不能先建立 200 流再在流内发 error 事件。
    _enforce_search_limits(
        http_request,
        access_scope,
        search_stream_limiter,
        "流式对话请求过于频繁",
        consume_llm_quota=_search_may_call_llm(request.use_agentic),
        operation="流式问答",
    )
    history = normalize_history(request.history)

    async def event_generator():
        async for event, data in _stream_search(
            request.question, request.top_k, request.use_agentic, db,
            history=history, thread_id=request.thread_id,
            access_scope=access_scope,
            filters=request.filters,
        ):
            yield {"event": event, "data": data}

    return EventSourceResponse(event_generator())
