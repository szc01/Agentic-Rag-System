"""运营看板 API：统计数据 / 热点问题 / 低置信队列 / 检索指标"""
from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.database import get_db
from app.access import AccessScope, get_access_scope
from app.models.document import Document
from app.models.chunk import Chunk
from app.models.query_log import QueryLog
from app.utils.time import utc_now_naive

router = APIRouter()

# 查询参数上下界：避免 limit=0 静默返回空、limit=10**9 把库拖死。
# 用 Annotated 形式，默认值仍是普通 int，直接调用函数也不受影响。
HotQueryLimit = Annotated[int, Query(ge=1, le=100)]
HotQueryDays = Annotated[int, Query(ge=1, le=365)]
LowConfidenceLimit = Annotated[int, Query(ge=1, le=200)]
MetricsDays = Annotated[int, Query(ge=1, le=365)]


@router.get("/stats")
async def dashboard_stats(
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """知识库总览统计"""
    doc_filter = scope.conditions(Document)
    chunk_filter = scope.conditions(Chunk)
    query_filter = scope.conditions(QueryLog)
    doc_count = (
        await db.execute(select(func.count(Document.id)).where(*doc_filter))
    ).scalar() or 0
    chunk_count = (
        await db.execute(select(func.count(Chunk.id)).where(*chunk_filter))
    ).scalar() or 0
    query_total = (
        await db.execute(select(func.count(QueryLog.id)).where(*query_filter))
    ).scalar() or 0

    # 近 7 天查询量
    seven_days_ago = utc_now_naive() - timedelta(days=7)
    recent_queries = (
        await db.execute(
            select(func.count(QueryLog.id)).where(QueryLog.created_at >= seven_days_ago)
            .where(*query_filter)
        )
    ).scalar() or 0

    # 平均置信度
    avg_confidence = (
        await db.execute(
            select(func.avg(QueryLog.confidence_score))
            .where(QueryLog.confidence_score > 0)
            .where(*query_filter)
        )
    ).scalar() or 0

    return {
        "document_count": doc_count,
        "chunk_count": chunk_count,
        "total_queries": query_total,
        "recent_7d_queries": recent_queries,
        "avg_confidence": round(float(avg_confidence), 3),
    }


@router.get("/hot-queries")
async def hot_queries(
    limit: HotQueryLimit = 20,
    days: HotQueryDays = 7,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """Top N 热点问题（按查询频次排序）"""
    since = utc_now_naive() - timedelta(days=days)
    result = await db.execute(
        select(
            QueryLog.question,
            func.count(QueryLog.id).label("count"),
            func.avg(QueryLog.confidence_score).label("avg_conf"),
        )
        .where(QueryLog.created_at >= since)
        .where(*scope.conditions(QueryLog))
        .group_by(QueryLog.question)
        .order_by(func.count(QueryLog.id).desc())
        .limit(limit)
    )
    rows = result.all()
    return [
        {"question": r[0], "query_count": r[1], "avg_confidence": round(float(r[2] or 0), 3)}
        for r in rows
    ]


@router.get("/low-confidence")
async def low_confidence_queue(
    limit: LowConfidenceLimit = 50,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """低置信度回答列表（人工审核队列）"""
    result = await db.execute(
        select(QueryLog)
        .where(QueryLog.confidence_score < 0.6)
        .where(*scope.conditions(QueryLog))
        .order_by(QueryLog.created_at.desc())
        .limit(limit)
    )
    logs = result.scalars().all()
    return [
        {
            "id": log.id,
            "question": log.question,
            "answer": log.answer[:200] + "..." if len(log.answer) > 200 else log.answer,
            "confidence_score": log.confidence_score,
            "created_at": log.created_at.isoformat(),
        }
        for log in logs
    ]


@router.get("/metrics")
async def retrieval_metrics(
    days: MetricsDays = 7,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """检索性能指标（延迟分布、成本）"""
    since = utc_now_naive() - timedelta(days=days)

    # 延迟一次性聚合：计数 / 平均 / P95 共用同一条 SQL，
    # 不再把窗口内全部 latency_ms 拉进 Python 排序（省掉整表传输与 O(n) 内存）。
    # percentile_cont 是 PostgreSQL 有序集聚合（PG 9.4+）。
    latency_agg = (
        await db.execute(
            select(
                func.count(QueryLog.id),
                func.avg(QueryLog.latency_ms),
                func.percentile_cont(0.95).within_group(QueryLog.latency_ms),
            )
            .where(QueryLog.created_at >= since)
            .where(QueryLog.latency_ms > 0)
            .where(*scope.conditions(QueryLog))
        )
    ).one()
    latency_count, avg_latency, p95_latency = latency_agg

    token_total, cost_total, cost_avg = (
        await db.execute(
            select(
                func.coalesce(func.sum(QueryLog.llm_tokens_used), 0),
                func.coalesce(func.sum(QueryLog.estimated_cost_cny), 0.0),
                func.coalesce(func.avg(QueryLog.estimated_cost_cny), 0.0),
            )
            .where(QueryLog.created_at >= since)
            .where(*scope.conditions(QueryLog))
        )
    ).one()

    # 空窗口时 count=0、avg/p95 为 None → 三个值统一归 0。
    # P95 取整策略固定：先 round 四舍五入再 int（不用 Python 的截断）。
    return {
        "period_days": days,
        "avg_latency_ms": round(float(avg_latency or 0.0), 1),
        "p95_latency_ms": int(round(float(p95_latency or 0.0))),
        "total_queries_in_period": int(latency_count or 0),
        "total_llm_tokens": int(token_total or 0),
        "total_estimated_cost_cny": round(float(cost_total or 0.0), 6),
        "avg_estimated_cost_cny": round(float(cost_avg or 0.0), 8),
    }
