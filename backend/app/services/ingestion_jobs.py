"""Database-backed ingestion jobs with bounded retry."""
from __future__ import annotations

import asyncio
import logging
import random

from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.services.ingestion import ingestion_service
from app.services.parser import DocumentParseError

logger = logging.getLogger(__name__)


def _record_job_metric(outcome: str) -> None:
    try:
        from app.metrics import INGESTION_JOBS
        INGESTION_JOBS.labels(outcome).inc()
    except Exception:
        pass


_PENDING_STATUSES = ("queued", "running")


def _adjust_pending(status: str | None, delta: int) -> None:
    """调整 queued/running 积压 gauge；终态或未知状态不处理。"""
    if status not in _PENDING_STATUSES or not delta:
        return
    try:
        from app.metrics import INGESTION_JOBS_PENDING

        INGESTION_JOBS_PENDING.labels(status=status).inc(delta)
    except Exception:
        logger.debug("ingestion pending metric update failed", exc_info=True)


def _transition_job(job, new_status: str) -> None:
    """更新任务状态并同步积压 gauge（旧状态 -1、新状态 +1）。"""
    old_status = getattr(job, "status", None)
    if old_status == new_status:
        return
    _adjust_pending(old_status, -1)
    _adjust_pending(new_status, 1)
    job.status = new_status


async def _refresh_pending_counts(db) -> None:
    from sqlalchemy import func, select

    result = await db.execute(
        select(IngestionJob.status, func.count(IngestionJob.id)).group_by(
            IngestionJob.status
        )
    )
    rows = result.all()
    counts: dict[str, int] = {}
    for status, count in rows:
        if status in _PENDING_STATUSES:
            counts[str(status)] = int(count)
    from app.metrics import INGESTION_JOBS_PENDING

    for status in _PENDING_STATUSES:
        INGESTION_JOBS_PENDING.labels(status=status).set(counts.get(status, 0))


async def refresh_ingestion_job_metrics(db=None) -> None:
    """按数据库实际状态校准 queued/running gauge；失败只记 debug，不阻塞业务。"""
    try:
        if db is None:
            async with AsyncSessionLocal() as session:
                await _refresh_pending_counts(session)
        else:
            await _refresh_pending_counts(db)
    except Exception:
        logger.debug("刷新入库积压指标失败（忽略）", exc_info=True)


async def enqueue_ingestion_job(
    db,
    document_id: int,
    *,
    max_attempts: int | None = None,
) -> IngestionJob:
    job = IngestionJob(
        document_id=document_id,
        status="queued",
        max_attempts=max_attempts or settings.max_ingestion_attempts,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    _adjust_pending("queued", 1)
    return job


async def run_ingestion_job(job_id: int) -> None:
    """Run one durable job in its own session.

    The document is only marked ready after new chunks are committed.  A retry
    removes/replaces the previous version, so it is safe after a partial failure.
    """
    async with AsyncSessionLocal() as db:
        job = await db.get(IngestionJob, job_id)
        if job is None:
            logger.warning("ingestion job %s not found", job_id)
            return

        while job.attempts < job.max_attempts:
            job.attempts += 1
            _transition_job(job, "running")
            job.error = None
            await db.commit()

            try:
                doc = await db.get(Document, job.document_id)
                if doc is None:
                    raise RuntimeError("文档已删除")
                await ingestion_service.ingest_document(db, doc.id)
                _transition_job(job, "succeeded")
                job.error = None
                await db.commit()
                _record_job_metric("succeeded")
                logger.info("ingestion job %s succeeded on attempt %s", job.id, job.attempts)
                return
            except DocumentParseError as exc:
                # F23：解析类错误是确定性的（空内容 / 超页数 / 解压超限 / 编码失败），
                # 重试只会空转：首次就置 failed，并保留原因。
                await db.rollback()
                job = await db.get(IngestionJob, job_id)
                if job is None:
                    return
                job.error = f"{type(exc).__name__}: {exc}"
                _transition_job(job, "failed")
                doc = await db.get(Document, job.document_id)
                if doc is not None:
                    doc.status = "error"
                await db.commit()
                _record_job_metric("failed")
                logger.warning(
                    "ingestion job %s failed permanently (non-retryable): %s",
                    job.id,
                    exc,
                )
                return
            except Exception as exc:
                await db.rollback()
                job = await db.get(IngestionJob, job_id)
                if job is None:
                    return
                job.error = f"{type(exc).__name__}: {exc}"
                logger.exception(
                    "ingestion job %s attempt %s/%s failed",
                    job.id,
                    job.attempts,
                    job.max_attempts,
                )
                if job.attempts >= job.max_attempts:
                    _transition_job(job, "failed")
                    doc = await db.get(Document, job.document_id)
                    if doc is not None:
                        doc.status = "error"
                    await db.commit()
                    _record_job_metric("failed")
                    return

                _transition_job(job, "queued")
                await db.commit()
                # F32：指数退避 + 可配置抖动（r 钳制到 [0,1]），避免多任务同时重试撞车
                base = max(0.0, float(settings.ingestion_retry_base_seconds))
                exponential = base * (2 ** (job.attempts - 1))
                ratio = max(
                    0.0,
                    min(1.0, float(settings.ingestion_retry_jitter_ratio)),
                )
                if ratio > 0:
                    delay = max(0.0, exponential * random.uniform(1 - ratio, 1 + ratio))
                else:
                    delay = exponential
                await asyncio.sleep(delay)


async def latest_job_for_document(db, document_id: int) -> IngestionJob | None:
    result = await db.execute(
        select(IngestionJob)
        .where(IngestionJob.document_id == document_id)
        .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()
