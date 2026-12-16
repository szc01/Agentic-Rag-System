"""Document upload, idempotency, replacement and access-scoped management."""
from __future__ import annotations

import hashlib
import os

import aiofiles
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.access import AccessScope, get_access_scope
from app.config import settings
from app.database import get_db
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.schemas.document import DocumentDetail, DocumentListResponse, DocumentUploadResponse
from app.services.ingestion_jobs import (
    enqueue_ingestion_job,
    latest_job_for_document,
    run_ingestion_job,
)
from app.services.retriever import retriever
from app.security_guard import redact_pii

router = APIRouter()

os.makedirs(settings.upload_dir, exist_ok=True)


_LEGACY_DOC_ERROR = "不支持旧版 .doc，请另存为 .docx 后上传"

# 扩展名 → (magic bytes, 错误信息)。只校验二进制格式；纯文本类不做文件头校验。
_MAGIC_HEADERS: dict[str, tuple[bytes, str]] = {
    ".pdf": (b"%PDF-", "PDF 文件头校验失败：不是有效的 PDF（应以 %PDF- 开头）"),
    ".docx": (b"PK\x03\x04", "DOCX 文件头校验失败：不是有效的 .docx（ZIP 容器）"),
}


def _validate_upload(filename: str, content: bytes) -> tuple[str, bool]:
    ext = os.path.splitext(filename)[1].lower()
    # .doc 在任何白名单配置下都拒绝：python-docx 只认 .docx，.doc 按字节读必是乱码。
    if ext == ".doc":
        return _LEGACY_DOC_ERROR, False
    allowed = {item.strip() for item in settings.allowed_extensions.split(",") if item.strip()}
    if ext not in allowed:
        return (
            f"不支持的文件类型: {ext or 'unknown'}，允许的类型: {sorted(allowed)}",
            False,
        )
    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        return f"文件超过 {settings.max_upload_size_mb}MB 限制", False
    magic = _MAGIC_HEADERS.get(ext)
    if magic and not content.startswith(magic[0]):
        return magic[1], False
    return "", True


async def _save_upload(filename: str, content: bytes) -> tuple[str, str]:
    content_hash = hashlib.sha256(content).hexdigest()
    safe_filename = f"{os.urandom(8).hex()}_{filename}"
    file_path = os.path.join(settings.upload_dir, safe_filename)
    async with aiofiles.open(file_path, "wb") as handle:
        await handle.write(content)
    return file_path, content_hash


def _schedule_job(background_tasks: BackgroundTasks | None, job_id: int) -> None:
    if background_tasks is None:
        return
    background_tasks.add_task(run_ingestion_job, job_id)


async def _ingest_single(
    file: UploadFile,
    db: AsyncSession,
    background_tasks: BackgroundTasks | None = None,
    scope: AccessScope | None = None,
) -> dict:
    """Persist a document and enqueue a retryable ingestion job.

    The function name is kept for backwards-compatible callers/tests, but it no
    longer blocks on model inference.  ``status=queued`` is the success state.
    """
    scope = scope or AccessScope()
    filename = redact_pii(file.filename or "unknown").text
    content = await file.read()
    error, valid = _validate_upload(filename, content)
    if not valid:
        return {
            "filename": filename,
            "status": "failed",
            "http_status": 400,
            "error": error,
        }

    content_hash = hashlib.sha256(content).hexdigest()
    duplicate_stmt = select(Document).where(
        *scope.conditions(Document),
        Document.content_hash == content_hash,
        Document.status.in_(("uploaded", "parsing", "embedding", "ready")),
    ).limit(1)
    duplicate = (await db.execute(duplicate_stmt)).scalar_one_or_none()
    if duplicate is not None:
        job = await latest_job_for_document(db, duplicate.id)
        return {
            "id": duplicate.id,
            "filename": duplicate.filename,
            "file_type": duplicate.file_type,
            "status": duplicate.status,
            "total_chunks": duplicate.total_chunks,
            "version": duplicate.version,
            "job_id": job.id if job else None,
            "deduplicated": True,
        }

    file_path, content_hash = await _save_upload(filename, content)
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    doc = Document(
        filename=filename,
        file_path=file_path,
        file_type=ext,
        file_size=len(content),
        status="uploaded",
        content_hash=content_hash,
        tenant_id=scope.tenant_id,
        owner_id=scope.owner_id,
        version=1,
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    job = await enqueue_ingestion_job(db, doc.id)
    _schedule_job(background_tasks, job.id)
    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "status": "queued",
        "total_chunks": 0,
        "version": doc.version,
        "job_id": job.id,
        "deduplicated": False,
    }


async def _replace_single(
    doc: Document,
    file: UploadFile,
    db: AsyncSession,
    background_tasks: BackgroundTasks,
) -> dict:
    filename = redact_pii(file.filename or doc.filename).text
    content = await file.read()
    error, valid = _validate_upload(filename, content)
    if not valid:
        raise HTTPException(status_code=400, detail=error)

    old_path = doc.file_path
    file_path, content_hash = await _save_upload(filename, content)
    doc.filename = filename
    doc.file_path = file_path
    doc.file_type = os.path.splitext(filename)[1].lower().lstrip(".")
    doc.file_size = len(content)
    doc.content_hash = content_hash
    doc.version = int(doc.version or 1) + 1
    doc.status = "uploaded"
    doc.total_chunks = 0
    await db.commit()

    job = await enqueue_ingestion_job(db, doc.id)
    _schedule_job(background_tasks, job.id)
    if old_path and old_path != file_path and os.path.exists(old_path):
        try:
            os.remove(old_path)
        except OSError:
            pass
    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "status": "queued",
        "total_chunks": 0,
        "version": doc.version,
        "job_id": job.id,
        "deduplicated": False,
    }


@router.post("/upload", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    result = await _ingest_single(file, db, background_tasks, scope)
    if result["status"] == "failed":
        raise HTTPException(
            status_code=result.get("http_status", 500),
            detail=result.get("error", "入库失败"),
        )
    return DocumentUploadResponse(
        **result,
        message=(
            f"文档 '{result['filename']}' 已进入入库队列"
            + ("（内容重复，已复用）" if result["deduplicated"] else "")
        ),
    )


@router.post("/upload-batch", status_code=202)
async def upload_batch(
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    background_tasks: BackgroundTasks = None,
    scope: AccessScope = Depends(get_access_scope),
):
    """Batch upload: each file gets its own durable job and failure boundary."""
    results = []
    for file in files:
        try:
            if background_tasks is None:
                results.append(await _ingest_single(file, db))
            else:
                results.append(
                    await _ingest_single(file, db, background_tasks, scope)
                )
        except Exception as exc:
            await db.rollback()
            results.append({
                "filename": file.filename or "unknown",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })

    succeeded = sum(1 for item in results if item["status"] in ("queued", "ready"))
    return {
        "total": len(files),
        "succeeded": succeeded,
        "failed": len(files) - succeeded,
        "results": results,
    }


@router.post("/{doc_id}/replace", status_code=202)
async def replace_document(
    doc_id: int,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    doc = (
        await db.execute(select(Document).where(Document.id == doc_id, *scope.conditions(Document)))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id} 不存在或无权访问")
    return await _replace_single(doc, file, db, background_tasks)


@router.get("/jobs/{job_id}")
async def get_ingestion_job(
    job_id: int,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    row = (
        await db.execute(
            select(IngestionJob, Document)
            .join(Document, IngestionJob.document_id == Document.id)
            .where(IngestionJob.id == job_id, *scope.conditions(Document))
        )
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"入库任务 {job_id} 不存在或无权访问")
    job, doc = row
    return {
        "job_id": job.id,
        "document_id": doc.id,
        "status": job.status,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "error": job.error,
        "document_status": doc.status,
        "total_chunks": doc.total_chunks,
        "version": doc.version,
    }


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: str | None = Query(default=None, description="按状态筛选"),
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    query = select(Document).where(*scope.conditions(Document))
    if status:
        query = query.where(Document.status == status)
    count_query = select(func.count()).select_from(query.subquery())
    total = (await db.execute(count_query)).scalar() or 0
    query = query.order_by(Document.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    docs = (await db.execute(query)).scalars().all()
    return DocumentListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[DocumentDetail.model_validate(item) for item in docs],
    )


@router.get("/{doc_id}", response_model=DocumentDetail)
async def get_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    doc = (
        await db.execute(select(Document).where(Document.id == doc_id, *scope.conditions(Document)))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id} 不存在或无权访问")
    return DocumentDetail.model_validate(doc)


@router.delete("/{doc_id}")
async def delete_document(
    doc_id: int,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    doc = (
        await db.execute(select(Document).where(Document.id == doc_id, *scope.conditions(Document)))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"文档 {doc_id} 不存在或无权访问")

    chunk_ids = [
        row[0]
        for row in (
            await db.execute(select(Chunk.id).where(Chunk.document_id == doc_id))
        ).all()
    ]
    file_path = doc.file_path
    await db.execute(delete(Chunk).where(Chunk.document_id == doc_id))
    await db.execute(delete(IngestionJob).where(IngestionJob.document_id == doc_id))
    await db.execute(delete(Document).where(Document.id == doc_id))
    await db.commit()
    await retriever.remove_chunks(chunk_ids, db)
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass
    return {"message": f"文档 '{doc.filename}' 已删除"}
