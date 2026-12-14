"""Database-backed ingestion jobs with bounded retry."""
from __future__ import annotations

import asyncio
import logging

from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.services.ingestion import ingestion_service

logger = logging.getLogger(__name__)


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
            job.status = "running"
            job.error = None
            await db.commit()

            try:
                doc = await db.get(Document, job.document_id)
                if doc is None:
                    raise RuntimeError("文档已删除")
                await ingestion_service.ingest_document(db, doc.id)
                job.status = "succeeded"
                job.error = None
                await db.commit()
                try:
                    from app.metrics import INGESTION_JOBS
                    INGESTION_JOBS.labels("succeeded").inc()
                except Exception:
                    pass
                logger.info("ingestion job %s succeeded on attempt %s", job.id, job.attempts)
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
                    job.status = "failed"
                    doc = await db.get(Document, job.document_id)
                    if doc is not None:
                        doc.status = "error"
                    await db.commit()
                    try:
                        from app.metrics import INGESTION_JOBS
                        INGESTION_JOBS.labels("failed").inc()
                    except Exception:
                        pass
                    return

                job.status = "queued"
                await db.commit()
                delay = settings.ingestion_retry_base_seconds * (2 ** (job.attempts - 1))
                await asyncio.sleep(delay)


async def latest_job_for_document(db, document_id: int) -> IngestionJob | None:
    result = await db.execute(
        select(IngestionJob)
        .where(IngestionJob.document_id == document_id)
        .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()
