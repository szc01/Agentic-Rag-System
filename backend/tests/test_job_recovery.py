"""F15：后台任务与启动恢复。

修复前的三个断点：
  1. 恢复逻辑只存在于 ``app.api.admin.recover_ingestion_jobs`` 路由里，必须有人手动
     点一下，进程重启后 ``queued``/``running`` 任务无人处理；
  2. 该路由的 SQL 带 ``attempts < max_attempts``，**尝试次数已耗尽的僵尸任务被静默
     跳过**，永远停在 running、文档永远停在 parsing；
  3. ``status="generating"`` 的报告没有任何收敛逻辑，重启后用户永远等不到终态。

本文件的用例按「共享恢复函数 → 启动入口 → 后台任务生命周期」三组组织。
"""
import asyncio
import logging
from types import SimpleNamespace

import pytest

from app.config import settings
from app.models.report import Report
from app.services import job_recovery as jr


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


class _Session:
    """按查询实体的类型分派假数据；记录 commit / rollback 次数。"""

    def __init__(self, jobs=(), reports=(), documents=None):
        self.jobs = list(jobs)
        self.reports = list(reports)
        self.documents = documents or {}
        self.statements: list = []
        self.commits = 0
        self.rollbacks = 0
        self.gets: list = []

    async def execute(self, stmt):
        self.statements.append(stmt)
        entity = stmt.column_descriptions[0]["entity"]
        if entity is Report:
            return _Rows(self.reports)
        return _Rows(self.jobs)

    async def get(self, _model, pk):
        self.gets.append(pk)
        return self.documents.get(pk)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


def _job(job_id=1, status="running", attempts=0, max_attempts=3, document_id=10):
    return SimpleNamespace(
        id=job_id, status=status, attempts=attempts,
        max_attempts=max_attempts, document_id=document_id, error=None,
    )


def _report(report_id=1, status="generating"):
    return SimpleNamespace(id=report_id, status=status, error=None, completed_at=None)


# ── 1. 共享恢复函数 ─────────────────────────────────


class TestRecoverIngestionJobs:
    @pytest.mark.asyncio
    async def test_requeues_active_jobs_and_schedules_them(self):
        queued = _job(1, status="queued")
        running = _job(2, status="running", attempts=1)
        db = _Session([queued, running])
        scheduled: list[int] = []

        summary = await jr.recover_ingestion_jobs(db, schedule=scheduled.append)

        assert summary == {"recovered": [1, 2], "failed": []}
        assert scheduled == [1, 2]
        assert [j.status for j in (queued, running)] == ["queued", "queued"]
        assert running.error is None
        assert db.commits == 1, "只能提交一次事务"

    @pytest.mark.asyncio
    async def test_zombie_job_is_failed_and_never_scheduled(self):
        """attempts >= max_attempts：收敛为 failed，不调度，文档置 error。"""
        zombie = _job(3, status="running", attempts=3, max_attempts=3, document_id=42)
        document = SimpleNamespace(id=42, status="parsing")
        db = _Session([zombie], documents={42: document})
        scheduled: list[int] = []

        summary = await jr.recover_ingestion_jobs(db, schedule=scheduled.append)

        assert summary == {"recovered": [], "failed": [3]}
        assert scheduled == [], "僵尸任务不能被重新调度"
        assert zombie.status == "failed"
        assert zombie.error == jr.ZOMBIE_JOB_ERROR
        assert document.status == "error"
        assert db.commits == 1

    @pytest.mark.asyncio
    async def test_zombie_job_does_not_flip_ready_document_to_error(self):
        zombie = _job(4, attempts=5, max_attempts=3, document_id=43)
        document = SimpleNamespace(id=43, status="ready")
        db = _Session([zombie], documents={43: document})

        await jr.recover_ingestion_jobs(db, schedule=lambda _id: None)

        assert zombie.status == "failed"
        assert document.status == "ready", "已 ready 的文档不能被重启恢复打回 error"

    @pytest.mark.asyncio
    async def test_mixed_batch_splits_recovered_and_failed(self):
        good = _job(5, status="queued", attempts=1)
        zombie = _job(6, status="running", attempts=3)
        db = _Session([good, zombie], documents={10: SimpleNamespace(status="parsing")})
        scheduled: list[int] = []

        summary = await jr.recover_ingestion_jobs(db, schedule=scheduled.append)

        assert summary == {"recovered": [5], "failed": [6]}
        assert scheduled == [5]
        assert good.status == "queued" and zombie.status == "failed"
        assert db.commits == 1

    @pytest.mark.asyncio
    async def test_tenant_filter_is_applied_to_sql(self):
        from sqlalchemy.dialects import postgresql

        db = _Session([])
        await jr.recover_ingestion_jobs(db, tenant_id="tenant-a", schedule=lambda _id: None)

        compiled = db.statements[0].compile(dialect=postgresql.dialect())
        sql = str(compiled)
        assert "documents.tenant_id" in sql
        assert "tenant-a" in [str(v) for v in compiled.params.values()]


class TestFailStaleGeneratingReports:
    @pytest.mark.asyncio
    async def test_only_generating_reports_are_failed(self):
        generating = _report(1, "generating")
        ready = _report(2, "ready")
        already_failed = _report(3, "failed")
        db = _Session(reports=[generating, ready, already_failed])

        changed = await jr.fail_stale_generating_reports(db)

        assert changed == [1]
        assert generating.status == "failed"
        assert generating.error == jr.REPORT_INTERRUPTED_ERROR
        assert generating.completed_at is not None
        assert ready.status == "ready" and ready.error is None
        assert already_failed.status == "failed" and already_failed.error is None

    @pytest.mark.asyncio
    async def test_no_generating_reports_is_a_noop(self):
        ready = _report(1, "ready")
        db = _Session(reports=[ready])

        assert await jr.fail_stale_generating_reports(db) == []
        assert ready.status == "ready"


# ── 2. 启动入口 run_startup_recovery ─────────────────


class _SessionFactory:
    def __init__(self, session):
        self.session = session
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.session


class _PoisonedSession:
    """模拟 SQLAlchemy 的事务失效语义（R5-1 要钉住的那一层）。

    真实行为：``execute`` 抛出数据库级异常后，会话的 Transaction 进入失效态，
    在 ``rollback()`` 之前**任何**后续 ``execute`` 都直接抛
    ``PendingRollbackError: transaction is rolled back`` —— 语句根本到不了数据库。
    之前用「把 fail_stale_generating_reports 整个替换成抛错」的测试只覆盖了控制流，
    覆盖不到这一层，所以漏掉了「没 rollback → 入库恢复被连带切断」。
    """

    def __init__(self, jobs=(), rollback_fails=False):
        self.jobs = list(jobs)
        self.rollback_fails = rollback_fails
        self.rollback_calls = 0
        self.commits = 0
        self.poisoned = False

    async def execute(self, stmt):
        from sqlalchemy.exc import PendingRollbackError

        entity = stmt.column_descriptions[0]["entity"]
        if entity is Report:
            self.poisoned = True
            raise RuntimeError('relation "reports" does not exist')
        if self.poisoned:
            raise PendingRollbackError("transaction is rolled back")
        return _Rows(self.jobs)

    async def rollback(self):
        self.rollback_calls += 1
        if self.rollback_fails:
            raise RuntimeError("rollback failed")
        self.poisoned = False  # 回滚成功，事务重新可用

    async def commit(self):
        self.commits += 1

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


class TestRunStartupRecovery:
    @pytest.mark.asyncio
    async def test_recovers_jobs_and_cleans_reports_then_schedules(self, monkeypatch):
        job = _job(11, status="running", attempts=1)
        zombie = _job(12, status="running", attempts=3)
        report = _report(21, "generating")
        db = _Session([job, zombie], reports=[report], documents={10: SimpleNamespace(status="parsing")})
        factory = _SessionFactory(db)
        monkeypatch.setattr(jr, "AsyncSessionLocal", factory)
        monkeypatch.setattr(settings, "startup_recovery_enabled", True)

        ran: list[int] = []

        async def fake_run_ingestion_job(job_id):
            ran.append(job_id)

        monkeypatch.setattr(jr, "run_ingestion_job", fake_run_ingestion_job)

        summary = await jr.run_startup_recovery()
        for _ in range(3):
            await asyncio.sleep(0)

        assert summary == {"enabled": True, "recovered": [11], "failed": [12], "reports": [21]}
        assert ran == [11], "只有可恢复任务会被调度执行"
        assert report.status == "failed"
        assert job.status == "queued" and zombie.status == "failed"
        assert db.commits == 1
        assert jr.active_background_task_count() == 0  # 任务结束后强引用被回收

    @pytest.mark.asyncio
    async def test_disabled_switch_does_not_touch_database(self, monkeypatch):
        def _boom():
            raise AssertionError("关闭时不应建立会话")

        monkeypatch.setattr(jr, "AsyncSessionLocal", _boom)
        monkeypatch.setattr(settings, "startup_recovery_enabled", False)

        summary = await jr.run_startup_recovery()

        assert summary["enabled"] is False
        assert summary["recovered"] == [] and summary["failed"] == []

    @pytest.mark.asyncio
    async def test_report_cleanup_failure_does_not_block_job_recovery(self, monkeypatch):
        job = _job(13, status="running", attempts=0)
        db = _Session([job])

        async def boom(_db):
            raise RuntimeError("report table exploded")

        monkeypatch.setattr(jr, "fail_stale_generating_reports", boom)
        monkeypatch.setattr(jr, "AsyncSessionLocal", _SessionFactory(db))
        monkeypatch.setattr(settings, "startup_recovery_enabled", True)

        ran: list[int] = []

        async def fake_run(job_id):
            ran.append(job_id)

        monkeypatch.setattr(jr, "run_ingestion_job", fake_run)

        summary = await jr.run_startup_recovery()
        for _ in range(3):
            await asyncio.sleep(0)

        assert summary["recovered"] == [13]
        assert summary["reports"] == []
        assert ran == [13]


class TestStartupRecoveryTransactionSafety:
    """R5-1：报告清理失败后必须回滚，否则会话失效、入库恢复被连带中断。

    区别于此前的 test_report_cleanup_failure_does_not_block_job_recovery：
    那条把 ``fail_stale_generating_reports`` 整个替换成抛错函数，会话本身仍是
    健康的，所以即使不 rollback 也能继续跑；本类用 ``_PoisonedSession`` 复刻
    「SQL 报错后不 rollback 就 PendingRollbackError」这一真实语义。
    """

    @pytest.mark.asyncio
    async def test_report_failure_rolls_back_then_recovers_jobs(self, monkeypatch):
        job = _job(41, status="running", attempts=1)
        db = _PoisonedSession([job])
        monkeypatch.setattr(jr, "AsyncSessionLocal", _SessionFactory(db))
        monkeypatch.setattr(settings, "startup_recovery_enabled", True)

        ran: list[int] = []

        async def fake_run(job_id):
            ran.append(job_id)

        monkeypatch.setattr(jr, "run_ingestion_job", fake_run)

        summary = await jr.run_startup_recovery()  # 不得抛出
        for _ in range(3):
            await asyncio.sleep(0)

        assert db.rollback_calls == 1, "报告清理失败后必须先回滚，否则会话保持失效"
        assert summary == {
            "enabled": True, "recovered": [41], "failed": [], "reports": [],
        }, "报告清理失败不能连累入库恢复"
        assert job.status == "queued"
        assert ran == [41], "恢复的任务必须真正被调度"
        assert db.commits == 1, "正常路径仍然只提交一次"

    @pytest.mark.asyncio
    async def test_healthy_path_does_not_roll_back(self, monkeypatch):
        """没有异常时不应该多回滚一次（回滚会丢掉报告清理的改动）。"""
        job = _job(42, status="running", attempts=0)
        report = _report(5, "generating")
        db = _Session([job], reports=[report])
        monkeypatch.setattr(jr, "AsyncSessionLocal", _SessionFactory(db))
        monkeypatch.setattr(settings, "startup_recovery_enabled", True)

        async def fake_run(_job_id):
            return None

        monkeypatch.setattr(jr, "run_ingestion_job", fake_run)

        summary = await jr.run_startup_recovery()
        for _ in range(3):
            await asyncio.sleep(0)

        assert summary["reports"] == [5]
        assert report.status == "failed"
        assert db.rollbacks == 0
        assert db.commits == 1

    @pytest.mark.asyncio
    async def test_rollback_failure_keeps_both_errors_visible(self, monkeypatch, caplog):
        """回滚本身失败：单独记一条，且不能盖掉「清理僵尸报告失败」那条原始异常。"""
        db = _PoisonedSession([], rollback_fails=True)
        monkeypatch.setattr(jr, "AsyncSessionLocal", _SessionFactory(db))
        monkeypatch.setattr(settings, "startup_recovery_enabled", True)
        caplog.set_level(logging.ERROR, logger="app.services.job_recovery")

        with pytest.raises(Exception):
            # 会话确实救不回来时入库恢复必然失败，异常上抛给 lifespan 兜底
            await jr.run_startup_recovery()

        assert db.rollback_calls == 1
        assert "清理僵尸报告失败" in caplog.text, "原始失败原因必须留在日志里"
        assert "回滚报告清理事务失败" in caplog.text
        assert "relation \"reports\" does not exist" in caplog.text


# ── 3. lifespan 接线与后台任务生命周期 ────────────────


class TestLifespanWiring:
    @pytest.mark.asyncio
    async def test_lifespan_calls_startup_recovery_when_enabled(self, fresh_app, monkeypatch):
        import app as app_pkg

        calls: list[int] = []

        async def fake_recover():
            calls.append(1)
            return {"enabled": True, "recovered": [], "failed": [], "reports": []}

        monkeypatch.setattr(app_pkg.settings, "startup_recovery_enabled", True)
        monkeypatch.setattr(jr, "run_startup_recovery", fake_recover)

        async with app_pkg.lifespan(fresh_app):
            assert calls == [1], "恢复必须在 yield 之前完成"

        assert calls == [1]

    @pytest.mark.asyncio
    async def test_lifespan_skips_startup_recovery_when_disabled(self, fresh_app, monkeypatch):
        import app as app_pkg

        calls: list[int] = []

        async def fake_recover():
            calls.append(1)

        monkeypatch.setattr(app_pkg.settings, "startup_recovery_enabled", False)
        monkeypatch.setattr(jr, "run_startup_recovery", fake_recover)

        async with app_pkg.lifespan(fresh_app):
            pass

        assert calls == []

    @pytest.mark.asyncio
    async def test_lifespan_survives_startup_recovery_failure(self, fresh_app, monkeypatch):
        import app as app_pkg

        async def boom():
            raise RuntimeError("database down")

        monkeypatch.setattr(app_pkg.settings, "startup_recovery_enabled", True)
        monkeypatch.setattr(jr, "run_startup_recovery", boom)

        entered = False
        async with app_pkg.lifespan(fresh_app):
            entered = True
        assert entered, "恢复失败不能挡住启动"

    @pytest.mark.asyncio
    async def test_lifespan_cancels_spawned_tasks_on_shutdown(self, fresh_app, monkeypatch):
        import app as app_pkg

        holding: list[asyncio.Task] = []

        async def fake_recover():
            async def long_ingestion():
                await asyncio.sleep(30)

            holding.append(jr.spawn_background_task(long_ingestion()))
            return {"enabled": True, "recovered": [1], "failed": [], "reports": []}

        monkeypatch.setattr(app_pkg.settings, "startup_recovery_enabled", True)
        monkeypatch.setattr(jr, "run_startup_recovery", fake_recover)

        baseline = jr.active_background_task_count()
        async with app_pkg.lifespan(fresh_app):
            assert jr.active_background_task_count() == baseline + 1

        assert holding[0].cancelled(), "关闭时必须取消启动恢复派生的任务"
        assert jr.active_background_task_count() == baseline


class TestBackgroundTaskLifecycle:
    @pytest.mark.asyncio
    async def test_cancel_background_tasks_cancels_and_forgets(self):
        started = asyncio.Event()

        async def sleeper():
            started.set()
            await asyncio.sleep(30)

        task = jr.spawn_background_task(sleeper())
        await asyncio.wait_for(started.wait(), timeout=2)
        baseline = jr.active_background_task_count() - 1

        cancelled = await jr.cancel_background_tasks()

        assert cancelled == 1
        assert task.cancelled()
        assert jr.active_background_task_count() == baseline

    @pytest.mark.asyncio
    async def test_cancelled_job_can_be_recovered_again(self):
        """取消后任务行仍停在 running —— 下次启动必须还能被恢复。"""
        job = _job(31, status="queued", attempts=1, max_attempts=3)
        db = _Session([job])

        async def long_ingestion():
            job.status = "running"
            await asyncio.sleep(30)

        jr.spawn_background_task(long_ingestion())
        await asyncio.sleep(0)
        await jr.cancel_background_tasks()
        assert job.status == "running"

        scheduled: list[int] = []
        summary = await jr.recover_ingestion_jobs(db, schedule=scheduled.append)

        assert summary["recovered"] == [31]
        assert scheduled == [31]
        assert job.status == "queued"

    @pytest.mark.asyncio
    async def test_failed_background_task_is_logged_and_forgotten(self, caplog):
        async def boom():
            raise RuntimeError("ingestion crashed")

        jr.spawn_background_task(boom())
        for _ in range(3):
            await asyncio.sleep(0)

        assert jr.active_background_task_count() == 0, "异常任务也必须被回收，不能留在集合里"
        assert "启动恢复派生的入库任务失败" in caplog.text
