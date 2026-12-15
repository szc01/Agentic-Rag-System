"""F18：统一 UTC naive 时间工具、app/ 内 .utcnow() 清零、completed_at 口径"""
import os
import warnings
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.utils.time import utc_now_naive

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(BACKEND_DIR, "app")


class TestUtcNowNaive:
    def test_returns_naive_datetime(self):
        now = utc_now_naive()
        assert isinstance(now, datetime)
        assert now.tzinfo is None

    def test_close_to_current_utc(self):
        before = datetime.now(timezone.utc).replace(tzinfo=None)
        now = utc_now_naive()
        after = datetime.now(timezone.utc).replace(tzinfo=None)
        assert before - timedelta(seconds=5) <= now <= after + timedelta(seconds=5)

    def test_no_deprecation_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            utc_now_naive()
        assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    def test_app_has_no_utcnow_calls(self):
        marker = "." + "utcnow("
        offenders = []
        for dirpath, dirnames, filenames in os.walk(APP_DIR):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for name in filenames:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as f:
                    if marker in f.read():
                        offenders.append(os.path.relpath(path, APP_DIR))
        assert offenders == [], f"app/ 内仍在使用已弃用的 utcnow()：{offenders}"


class _Scalars:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return list(self._rows)


class _ReportSession:
    def __init__(self, reports):
        self._reports = reports
        self.commits = 0

    async def execute(self, stmt):  # noqa: ARG002
        return _Scalars(self._reports)

    async def commit(self):
        self.commits += 1


class _Ctx:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *exc_info):
        return False


class _ReportDb:
    def __init__(self, report):
        self.report = report
        self.commits = 0

    async def get(self, model, pk):  # noqa: ARG002
        return self.report

    async def commit(self):
        self.commits += 1


class _FakeReport:
    def __init__(self, **kwargs):
        self.id = 1
        self.topic = "测试主题"
        self.depth = 1
        self.status = "generating"
        self.error = None
        self.completed_at = None
        self.content = None
        self.citations = None
        self.stats = None
        for key, value in kwargs.items():
            setattr(self, key, value)


def _report_result():
    return {
        "answer": "# 报告\n正文",
        "citations": [],
        "trace": {"sub_queries": ["q"], "chunks_retrieved": 3, "iterations": 1},
        "confidence_score": 0.8,
    }


class TestCompletedAtUsesNaiveUtc:
    @pytest.mark.asyncio
    async def test_job_recovery_failure_sets_naive_completed_at(self):
        from app.services.job_recovery import fail_stale_generating_reports

        report = _FakeReport()
        session = _ReportSession([report])
        changed = await fail_stale_generating_reports(session)

        assert changed == [1]
        assert report.status == "failed"
        assert isinstance(report.completed_at, datetime)
        assert report.completed_at.tzinfo is None

    @pytest.mark.asyncio
    async def test_report_success_sets_naive_completed_at(self):
        from app.api import report as rmod

        report = _FakeReport()
        db = _ReportDb(report)
        with patch.object(rmod, "AsyncSessionLocal", return_value=_Ctx(db)), \
             patch(
                 "app.graph.run_agentic_report",
                 new=AsyncMock(return_value=_report_result()),
             ):
            await rmod._generate_report_task(1, {"tenant_id": "tenant-a", "owner_id": 7})

        assert report.status == "ready"
        assert isinstance(report.completed_at, datetime)
        assert report.completed_at.tzinfo is None
        assert db.commits == 1

    @pytest.mark.asyncio
    async def test_report_failure_sets_naive_completed_at(self):
        from app.api import report as rmod

        report = _FakeReport()
        db = _ReportDb(report)
        with patch.object(rmod, "AsyncSessionLocal", return_value=_Ctx(db)), \
             patch(
                 "app.graph.run_agentic_report",
                 new=AsyncMock(side_effect=RuntimeError("图执行失败")),
             ):
            await rmod._generate_report_task(1, None)

        assert report.status == "failed"
        assert "RuntimeError" in report.error
        assert isinstance(report.completed_at, datetime)
        assert report.completed_at.tzinfo is None
        assert db.commits == 1
