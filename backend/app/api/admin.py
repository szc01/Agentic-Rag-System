"""运维 / 调试 API：BM25 索引状态查询与重建、入库任务恢复。

设计动机：
  答辩演示 / 答辩老师提问「重启后 BM25 是怎么处理的」时，直接展示这个接口的返回。
  字段：当前 chunks 数、词汇表大小、内存 footprint、快照版本与落盘时间。

租户边界（F02）：
  `bm25_*` 操作的是**进程内全局索引 + 全库快照**，任何租户管理员调用都会换掉
  其他租户的索引视图，因此只对平台超管（superadmin）开放；
  `ingestion_jobs/recover` 是租户内运维，租户管理员可用，但 SQL 必须 join
  documents 后按本租户过滤——IngestionJob 自己没有 tenant 列，漏掉这一步
  就等于让 A 租户重启恢复时把 B 租户的任务一起重跑。
"""
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.access import DEFAULT_TENANT_ID
from app.database import get_db
from app.models.document import Document
from app.models.user import User
from app.security import get_current_user, require_superadmin, SUPERADMIN_ROLE
from app.services.retriever import retriever
from app.services.bm25_persistence import load_snapshot, save_snapshot, SCHEMA_VERSION
from app.models.ingestion_job import IngestionJob
from app.services.ingestion_jobs import run_ingestion_job

router = APIRouter()


@router.post("/ingestion_jobs/recover")
async def recover_ingestion_jobs(
    background_tasks: BackgroundTasks,
    tenant_id: str | None = Query(
        default=None,
        max_length=64,
        description="仅平台超管可用：把恢复范围限定到指定租户（缺省=其可管理范围）",
    ),
    db: AsyncSession = Depends(get_db),
    user: User | None = Depends(get_current_user),
):
    """Re-enqueue queued/running jobs after a process restart.

    角色边界：
      · auth 关闭（user=None）：全量恢复，保持本地演示行为；
      · superadmin：可全量，也可用 tenant_id 收窄到某个租户；
      · 租户管理员（admin）：强制限制在 `user.tenant_id`，指定其他租户直接 403。
    路由级已挂 require_admin，analyst 到不了这里。
    """
    stmt = (
        select(IngestionJob)
        .join(Document, Document.id == IngestionJob.document_id)
        .where(
            IngestionJob.status.in_(("queued", "running")),
            IngestionJob.attempts < IngestionJob.max_attempts,
        )
    )

    if user is not None:
        if user.role == SUPERADMIN_ROLE:
            if tenant_id:
                stmt = stmt.where(Document.tenant_id == tenant_id)
        else:
            own_tenant = user.tenant_id or DEFAULT_TENANT_ID
            if tenant_id and tenant_id != own_tenant:
                raise HTTPException(
                    status_code=403, detail="无权恢复其他租户的入库任务"
                )
            stmt = stmt.where(Document.tenant_id == own_tenant)

    rows = (await db.execute(stmt)).scalars().all()
    for job in rows:
        job.status = "queued"
        background_tasks.add_task(run_ingestion_job, job.id)
    await db.commit()
    return {"recovered": len(rows), "job_ids": [job.id for job in rows]}


@router.get("/bm25_status", dependencies=[Depends(require_superadmin)])
async def bm25_status(db: AsyncSession = Depends(get_db)):
    """当前 BM25 倒排索引在内存 / PG 快照中的状态摘要。

    Returns:
        200 OK + JSON：{
          in_memory: {
            built: bool,
            chunk_count: int,
            vocab_size: int,
            total_tokens: int,
            memory_estimate_kb: float,
            index_built: bool,
          },
          pg_snapshot: {
            exists: bool,
            chunk_count: int,
            schema_version: int,
            saved_at: ISO-8601 str | None,
          },
          consistency: {
            in_memory_chunks == pg_snapshot_chunks: bool,
            chunks_table_count: int (从 SELECT count(*) Chunk 查的实时值)
          }
        }
    """
    # 1. 内存状态
    in_mem_built = getattr(retriever, "_index_built", False)
    in_mem = {
        "built": in_mem_built,
        "chunk_count": len(getattr(retriever, "_chunk_ids", set())),
        "vocab_size": len(getattr(retriever, "_postings", {})),
        "total_tokens": getattr(retriever, "_total_tokens", 0),
        # 粗略内存估算（每条 posting 算 60 字节：term 平均 12B + dict overhead）
        "memory_estimate_kb": round(
            sum(
                len(tdict) * 60 for tdict in getattr(retriever, "_postings", {}).values()
            ) / 1024,
            1,
        ),
    }

    # 2. PG 快照状态
    snap = await load_snapshot(db)
    pg_snapshot = {
        "exists": snap is not None,
        "chunk_count": (len(snap.chunk_ids) if snap else 0),
        "schema_version": SCHEMA_VERSION,
        "saved_at": None,  # 下方从 BM25IndexState 行读真实 saved_at
    }
    # 真正从 BM25IndexState 里读 saved_at（更准）
    from sqlalchemy import select
    from app.models.bm25_index_state import BM25IndexState

    row = (await db.execute(
        select(BM25IndexState).where(BM25IndexState.singleton_id == "singleton")
    )).scalar_one_or_none()
    if row is not None:
        pg_snapshot["saved_at"] = row.saved_at.isoformat() if row.saved_at else None
        pg_snapshot["chunk_count"] = row.chunk_count

    # 3. chunks 表实时值
    from sqlalchemy import func
    from app.models.chunk import Chunk

    actual_chunks = (await db.execute(
        select(func.count(Chunk.id))
    )).scalar_one()

    consistency = {
        "in_memory_matches_pg_snapshot": (
            in_mem["chunk_count"] == pg_snapshot["chunk_count"]
            if pg_snapshot["exists"] else None
        ),
        "pg_snapshot_matches_chunks_table": (
            pg_snapshot["chunk_count"] == actual_chunks
            if pg_snapshot["exists"] else None
        ),
        "chunks_table_count": actual_chunks,
    }

    return {
        "in_memory": in_mem,
        "pg_snapshot": pg_snapshot,
        "consistency": consistency,
    }


@router.post("/bm25_rebuild", dependencies=[Depends(require_superadmin)])
async def bm25_rebuild(db: AsyncSession = Depends(get_db)):
    """强制丢弃 PG 快照，从 chunks 表全量重建 BM25 索引并立刻落盘。

    用途：
      - 排查索引异常时一键重建
      - 上传文档后想立刻校验索引完整性
    """
    # 1. 强制重置内存索引
    retriever._reset_index()
    # 2. 全量重建
    from sqlalchemy import select
    from app.models.chunk import Chunk

    result = await db.execute(
        select(Chunk.id, Chunk.content, Chunk.tenant_id, Chunk.owner_id)
    )
    rows = result.all()
    chunks = [
        {
            "chunk_id": r.id,
            "content": r.content,
            "tenant_id": r.tenant_id,
            "owner_id": r.owner_id,
        }
        for r in rows
    ]
    retriever.build_bm25_index(chunks)
    # 3. 落盘
    ok = await save_snapshot(retriever, db)
    if not ok:
        raise HTTPException(
            status_code=500,
            detail="BM25 重建后落盘失败（详细见服务端日志）",
        )
    return {
        "status": "rebuilt",
        "chunk_count": len(chunks),
        "vocab_size": len(retriever._postings),
    }
