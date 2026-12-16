"""F15：后台任务恢复（进程重启后收敛卡死状态）。

## 为什么需要单独一层

入库任务与报告的「后台」完全是内存语义（FastAPI ``BackgroundTasks`` /
``asyncio`` 任务），进程一被 kill：

  · ``IngestionJob`` 永远停在 ``queued`` / ``running``，前端轮询永远看不到终态；
  · ``Report`` 永远停在 ``generating``，用户永远等不到 ``ready`` 或 ``failed``。

手动接口 ``POST /api/admin/ingestion_jobs/recover`` 只覆盖「有人正好在旁边点一下」，
而且它原先只挑 ``attempts < max_attempts`` 的行——**尝试次数已经耗尽的僵尸任务
被静默跳过**，继续卡在 ``running``，文档也一直停在 ``parsing``。

本模块把恢复逻辑服务化，手动接口与 lifespan 启动恢复共用同一份实现：

  1. ``recover_ingestion_jobs``：``queued``/``running`` 里
     - ``attempts >= max_attempts`` → 僵尸：``failed`` + 明确 error，**不调度**，
       对应文档不是 ``ready`` 时置 ``error``（绝不把已 ready 的文档覆盖成 error）；
     - 其余 → 重新 ``queued`` + ``schedule(job_id)``；
     - 全程只提交一次事务（既有测试断言 ``db.commits == 1``）。
  2. ``fail_stale_generating_reports``：``generating`` 报告 → ``failed`` +
     「服务重启」文案 + ``completed_at``；``ready``/``failed`` 一律不动。
  3. ``run_startup_recovery``：lifespan 调用的入口，独立会话，失败只记日志。

## 单进程语义（重要限制）

没有分布式锁，也没有任务租约：多 worker 部署时**每个进程启动都会各自执行一次
恢复**，同一个 job 可能被重复 ``create_task``。``run_ingestion_job`` 自身对
``attempts`` 有上限、且失败会回滚重试，因此重复调度不会造成无限重跑，但会浪费
一次尝试额度。需要严格单次语义时应只让一个进程执行恢复（例如单独跑迁移/恢复
Job），或引入基于数据库锁的 leader 选举——两者都不在本轮范围内，README 已标注。
"""
from __future__ import annotations

import asyncio
import logging

from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.models.report import Report
from app.services.ingestion_jobs import (
    _transition_job,
    refresh_ingestion_job_metrics,
    run_ingestion_job,
)
from app.utils.time import utc_now_naive

logger = logging.getLogger(__name__)

# 进程重启后仍处于 active 状态的入库任务
ACTIVE_JOB_STATUSES = ("queued", "running")

ZOMBIE_JOB_ERROR = "任务中断且已达最大重试次数"
REPORT_INTERRUPTED_ERROR = "服务重启，后台生成任务已中断，请重新发起"

# 启动恢复派生的后台任务强引用（不保存的话可能被 GC 掉，任务悄悄消失）
_background_tasks: set[asyncio.Task] = set()


async def _load_document(db, document_id: int):
    """读取任务对应的文档（会话替身可能没有 ``get``，此时跳过文档状态修正）。"""
    getter = getattr(db, "get", None)
    if getter is None:
        return None
    return await getter(Document, document_id)


async def recover_ingestion_jobs(
    db,
    *,
    tenant_id: str | None = None,
    schedule,
) -> dict:
    """把 ``queued``/``running`` 的入库任务恢复到可执行状态，返回分类结果。

    Args:
        db: 数据库会话（调用方负责关闭）
        tenant_id: 非空时按 ``Document.tenant_id`` 过滤（保持 join documents 的
            SQL 形态；auth 关闭 / 超管不限租户时不加这个条件）
        schedule: ``callable(job_id)``，对「可恢复」的任务调用一次

    Returns:
        ``{"recovered": [job_id...], "failed": [job_id...]}``
    """
    stmt = (
        select(IngestionJob)
        .join(Document, Document.id == IngestionJob.document_id)
        .where(IngestionJob.status.in_(ACTIVE_JOB_STATUSES))
    )
    if tenant_id:
        stmt = stmt.where(Document.tenant_id == tenant_id)

    jobs = (await db.execute(stmt)).scalars().all()

    recovered: list[int] = []
    failed: list[int] = []

    for job in jobs:
        attempts = int(job.attempts or 0)
        max_attempts = int(job.max_attempts or 0)
        if attempts >= max_attempts:
            # 僵尸任务：重启中断后再没有重试额度，必须收敛到终态而不是继续挂着
            _transition_job(job, "failed")
            job.error = ZOMBIE_JOB_ERROR
            document = await _load_document(db, job.document_id)
            # 只修「没 ready」的文档：已 ready 的不能被一次重启恢复打回 error
            if document is not None and document.status != "ready":
                document.status = "error"
            failed.append(job.id)
            logger.warning(
                "入库任务 %s 重启后已无重试次数（%s/%s），收敛为 failed",
                job.id, attempts, max_attempts,
            )
            continue

        _transition_job(job, "queued")
        job.error = None
        schedule(job.id)
        recovered.append(job.id)

    # 整个函数只提交一次（既有测试与调用方都依赖这一语义）
    await db.commit()

    # 恢复是「状态可能被重启打断」的场景：提交后按数据库实际计数校准 gauge，
    # 避免进程内增减与重启前残留不一致。失败只记 debug，不影响恢复结果。
    await refresh_ingestion_job_metrics(db)

    logger.info(
        "入库任务恢复：可恢复 %s 条，僵尸收敛 %s 条", len(recovered), len(failed)
    )
    return {"recovered": recovered, "failed": failed}


async def fail_stale_generating_reports(db) -> list[int]:
    """把所有 ``generating`` 报告收敛为 ``failed``，返回被改动的 id 列表。

    ``ready`` / ``failed`` 不动（SQL 已经过滤过，这里再判一次，防止替身/脏数据）。
    """
    rows = (
        await db.execute(select(Report).where(Report.status == "generating"))
    ).scalars().all()

    now = utc_now_naive()
    changed: list[int] = []
    for report in rows:
        if report.status != "generating":
            continue
        report.status = "failed"
        report.error = REPORT_INTERRUPTED_ERROR
        report.completed_at = now
        changed.append(report.id)

    if changed:
        logger.warning("清理僵尸报告 %s 条：%s", len(changed), changed)
    return changed


# ── 启动恢复派生的后台任务：创建 / 回收 ──────────────────────


def _forget_task(task: asyncio.Task) -> None:
    """任务结束后清理强引用，并取回异常避免 "never retrieved" 噪音。"""
    _background_tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.warning(
            "启动恢复派生的入库任务失败：%s: %s", type(exc).__name__, exc
        )


def spawn_background_task(coro) -> asyncio.Task:
    """``asyncio.create_task`` + 强引用登记（否则任务可能被 GC 提前回收）。"""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_forget_task)
    return task


def active_background_task_count() -> int:
    """当前仍未被回收的后台任务数（测试与关闭阶段日志用）。"""
    return len(_background_tasks)


async def cancel_background_tasks() -> int:
    """取消并回收启动恢复派生的后台任务，返回被取消的数量。

    关闭阶段调用：被取消的入库任务停在 ``running``（``attempts`` 已 +1），
    下次启动会按同一套规则再次恢复——**不要**在这里等它跑完，否则一次长入库
    会把进程退出堵死。
    """
    pending = [task for task in list(_background_tasks) if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    _background_tasks.difference_update(pending)
    if pending:
        logger.info("已取消并回收 %s 个启动恢复后台任务", len(pending))
    return len(pending)


async def run_startup_recovery() -> dict:
    """lifespan 启动恢复入口：恢复入库任务 + 清理僵尸报告 + 调度后台任务。

    使用独立会话；空租户过滤（跨租户全量）。调度刻意放在**事务提交之后**，
    避免 worker 在状态还没落库时就去读任务行。

    **事务失败隔离**：报告清理失败时不只是记日志，还必须 ``rollback()``。
    SQL 出错后 SQLAlchemy 会话进入「必须回滚」的失效态，不回滚的话紧接着
    ``recover_ingestion_jobs`` 的 ``db.execute`` 会直接抛
    ``PendingRollbackError: transaction is rolled back``——入库恢复照样被切断，
    「报告清理失败不连累入库恢复」就成了一句空话。回滚后再让它跑在干净事务里。

    返回摘要字典；本函数自身不吞异常之外的兜底由调用方（lifespan）负责。
    """
    if not settings.startup_recovery_enabled:
        logger.info("启动恢复已关闭（STARTUP_RECOVERY_ENABLED=false）")
        return {"enabled": False, "recovered": [], "failed": [], "reports": []}

    pending_jobs: list[int] = []
    report_ids: list[int] = []

    async with AsyncSessionLocal() as db:
        try:
            report_ids = await fail_stale_generating_reports(db)
        except Exception:
            # 第一步：先留住原始异常（logger.exception 在这里绑定的是它）
            logger.exception("清理僵尸报告失败（回滚后继续恢复入库任务）")
            report_ids = []
            try:
                # 第二步：把会话从失效态救回来，否则下面必然 PendingRollbackError
                await db.rollback()
            except Exception:
                # 回滚也失败：会话确实不可用，入库恢复会随之失败。
                # 单独记一条，不覆盖上面那条真正的失败原因。
                logger.exception("回滚报告清理事务失败（入库恢复可能随之失败）")
        # 该函数内部会 commit 一次（正常路径总共只提交一次）；报告的改动
        # 与入库恢复在同一个事务里一起提交。
        summary = await recover_ingestion_jobs(
            db, tenant_id=None, schedule=pending_jobs.append
        )

    for job_id in pending_jobs:
        spawn_background_task(run_ingestion_job(job_id))

    logger.info(
        "启动恢复完成：调度入库任务 %s 条，僵尸任务 %s 条，僵尸报告 %s 条",
        len(pending_jobs), len(summary["failed"]), len(report_ids),
    )
    return {
        "enabled": True,
        "recovered": summary["recovered"],
        "failed": summary["failed"],
        "reports": report_ids,
    }
