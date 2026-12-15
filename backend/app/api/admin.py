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
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.access import DEFAULT_TENANT_ID
from app.database import get_db
from app.models.user import User
from app.schemas.user_management import (
    ResetPasswordRequest,
    TENANT_PATTERN,
    USERNAME_PATTERN,
    Role,
    TenantSummary,
    UserAdminOut,
    UserCreateRequest,
    UserListResponse,
    UserUpdateRequest,
)
from app.security import (
    get_current_user,
    require_authenticated_admin,
    require_superadmin,
    SUPERADMIN_ROLE,
)
from app.services import user_management
from app.services.retriever import retriever
from app.services.bm25_persistence import load_snapshot, SCHEMA_VERSION
from app.services import job_recovery
from app.services.ingestion_jobs import run_ingestion_job

logger = logging.getLogger(__name__)

router = APIRouter()


# ── 用户 / 租户管理（F28）──────────────────────────────────
# 注意：这些接口不能沿用 require_admin 的“auth 关闭即放行”语义，
# 每个入口都用 require_authenticated_admin 显式拒绝匿名管理。

@router.get("/users", response_model=UserListResponse, summary="列出用户")
async def list_users(
    tenant_id: str | None = Query(default=None, pattern=TENANT_PATTERN),
    role: Role | None = Query(default=None),
    is_active: bool | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=100_000),
    actor: User = Depends(require_authenticated_admin),
    db: AsyncSession = Depends(get_db),
):
    total, items = await user_management.list_users(
        db,
        actor,
        tenant_id=tenant_id,
        role=role,
        is_active=is_active,
        limit=limit,
        offset=offset,
    )
    return UserListResponse(
        total=total,
        items=[UserAdminOut.model_validate(item) for item in items],
    )


@router.post(
    "/users",
    response_model=UserAdminOut,
    status_code=201,
    summary="创建用户",
)
async def create_user(
    payload: UserCreateRequest,
    actor: User = Depends(require_authenticated_admin),
    db: AsyncSession = Depends(get_db),
):
    user = await user_management.create_user(db, actor, payload)
    return UserAdminOut.model_validate(user)


@router.patch(
    "/users/{username}",
    response_model=UserAdminOut,
    summary="修改用户租户/角色/启用状态",
)
async def update_user(
    payload: UserUpdateRequest,
    username: str = Path(..., pattern=USERNAME_PATTERN),
    actor: User = Depends(require_authenticated_admin),
    db: AsyncSession = Depends(get_db),
):
    user = await user_management.update_user(db, actor, username, payload)
    return UserAdminOut.model_validate(user)


@router.post(
    "/users/{username}/reset-password",
    summary="管理员重置用户密码",
)
async def reset_user_password(
    payload: ResetPasswordRequest,
    username: str = Path(..., pattern=USERNAME_PATTERN),
    actor: User = Depends(require_authenticated_admin),
    db: AsyncSession = Depends(get_db),
):
    await user_management.reset_password(db, actor, username, payload)
    return {"status": "ok", "message": "密码已重置，旧令牌已全部失效"}


@router.get(
    "/tenants",
    response_model=list[TenantSummary],
    summary="按用户表聚合的租户摘要",
)
async def list_tenants(
    actor: User = Depends(require_authenticated_admin),
    db: AsyncSession = Depends(get_db),
):
    return await user_management.list_tenants(db, actor)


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

    F15：恢复逻辑下沉到 `app.services.job_recovery`（与启动恢复共用一套）。
    除了原先「attempts < max_attempts 的重新排队」，现在还负责把
    「尝试次数已耗尽但仍卡在 queued/running」的僵尸任务收敛为 failed——
    响应结构保持不变（僵尸任务不出现在 job_ids 里，符合「没有被重新调度」的语义）。
    """
    # 先做角色/租户判定（其他租户直接 403，且不能先发一次全库查询）
    tenant_filter: str | None = None
    if user is not None:
        if user.role == SUPERADMIN_ROLE:
            tenant_filter = tenant_id or None
        else:
            own_tenant = user.tenant_id or DEFAULT_TENANT_ID
            if tenant_id and tenant_id != own_tenant:
                raise HTTPException(
                    status_code=403, detail="无权恢复其他租户的入库任务"
                )
            tenant_filter = own_tenant

    def _schedule(job_id: int) -> None:
        # 延迟取模块属性：测试 patch 的是 admin_mod.run_ingestion_job
        background_tasks.add_task(run_ingestion_job, job_id)

    summary = await job_recovery.recover_ingestion_jobs(
        db, tenant_id=tenant_filter, schedule=_schedule
    )

    if summary["failed"]:
        logger.warning(
            "恢复入库任务时收敛僵尸任务 %s 条：%s",
            len(summary["failed"]), summary["failed"],
        )

    return {"recovered": len(summary["recovered"]), "job_ids": summary["recovered"]}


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
    """强制丢弃内存索引，从 chunks 表全量重建 BM25 并立刻落盘。

    用途：
      - 排查索引异常时一键重建
      - 上传文档后想立刻校验索引完整性

    重建逻辑收敛到 ``retriever.rebuild_from_db``：读库、重建、落盘都在索引写锁内，
    管理端重建与文档增量写入不会互相插队；这里不再自己 ``_reset_index()`` + 拼 SQL
    （锁外清空会短暂暴露空索引，且与 retriever 内部实现重复、容易漂移）。
    """
    chunk_count, vocab_size, saved_ok = await retriever.rebuild_from_db(db)
    if not saved_ok:
        raise HTTPException(
            status_code=500,
            detail="BM25 重建后落盘失败（详细见服务端日志）",
        )
    return {
        "status": "rebuilt",
        "chunk_count": chunk_count,
        "vocab_size": vocab_size,
    }
