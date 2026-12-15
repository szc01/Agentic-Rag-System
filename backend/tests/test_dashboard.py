"""F18：看板延迟聚合（percentile_cont）、scope 过滤、参数边界、时间口径"""
import pytest
from sqlalchemy.dialects import postgresql

from app.access import AccessScope
from app.api import dashboard as dmod


TENANT_SCOPE = AccessScope(
    tenant_id="tenant-a", owner_id=7, is_admin=False, demo_mode=False
)
ADMIN_SCOPE = AccessScope(tenant_id="tenant-a", owner_id=None, is_admin=True, demo_mode=False)


class _Result:
    def __init__(self, row):
        self._row = row

    def one(self):
        return self._row

    def all(self):
        return []

    def scalars(self):
        raise AssertionError("metrics 不应再对 QueryLog.latency_ms 做全量 scalars().all()")


class _CapturingSession:
    """按调用顺序返回预设行，同时留下每条 statement 以便编译检查。"""

    def __init__(self, rows):
        self.statements = []
        self._rows = list(rows)

    async def execute(self, stmt):
        self.statements.append(stmt)
        return _Result(self._rows.pop(0))


def _sql(stmt) -> str:
    return str(
        stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True})
    ).lower()


def _latency_rows(count=10, avg=120.5, p95=240.4):
    return [(count, avg, p95), (500, 0.12, 0.012)]


class TestMetricsAggregation:
    @pytest.mark.asyncio
    async def test_p95_uses_percentile_cont_within_group(self):
        session = _CapturingSession(_latency_rows())
        data = await dmod.retrieval_metrics(days=7, db=session, scope=TENANT_SCOPE)

        assert len(session.statements) == 2, "延迟与成本应各一条聚合 SQL"
        latency_sql = _sql(session.statements[0])
        assert "percentile_cont" in latency_sql
        assert "within group" in latency_sql
        assert "query_logs.latency_ms" in latency_sql
        assert data["p95_latency_ms"] == 240
        assert data["avg_latency_ms"] == 120.5
        assert data["total_queries_in_period"] == 10

    @pytest.mark.asyncio
    async def test_scope_filter_applied_to_latency_and_cost(self):
        session = _CapturingSession(_latency_rows())
        await dmod.retrieval_metrics(days=7, db=session, scope=TENANT_SCOPE)

        for stmt in session.statements:
            sql = _sql(stmt)
            assert "query_logs.tenant_id" in sql, sql
            assert "query_logs.owner_id" in sql, sql
            assert "tenant-a" in sql or "tenant-a" in str(stmt.compile().params).lower()

    @pytest.mark.asyncio
    async def test_scope_filter_keeps_tenant_only_for_admin(self):
        session = _CapturingSession(_latency_rows())
        await dmod.retrieval_metrics(days=7, db=session, scope=ADMIN_SCOPE)

        for stmt in session.statements:
            sql = _sql(stmt)
            assert "query_logs.tenant_id" in sql
            assert "query_logs.owner_id" not in sql

    @pytest.mark.asyncio
    async def test_no_full_latency_pull(self):
        """不允许再出现「只 select latency_ms 再 Python 排序」的查询。"""
        session = _CapturingSession(_latency_rows())
        await dmod.retrieval_metrics(days=7, db=session, scope=TENANT_SCOPE)

        for stmt in session.statements:
            sql = _sql(stmt)
            assert "select query_logs.latency_ms" not in sql, sql
            assert "order by" not in sql or "within group" in sql

    @pytest.mark.asyncio
    async def test_empty_window_returns_zeros(self):
        session = _CapturingSession([(0, None, None), (0, None, None)])
        data = await dmod.retrieval_metrics(days=7, db=session, scope=TENANT_SCOPE)

        assert data["avg_latency_ms"] == 0.0
        assert data["p95_latency_ms"] == 0
        assert data["total_queries_in_period"] == 0
        assert data["total_llm_tokens"] == 0
        assert data["total_estimated_cost_cny"] == 0.0
        assert data["avg_estimated_cost_cny"] == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("p95,expected", [(240.4, 240), (240.5, 240), (240.6, 241), (0.0, 0)])
    async def test_p95_rounding_policy(self, p95, expected):
        session = _CapturingSession([(5, 10.0, p95), (0, 0.0, 0.0)])
        data = await dmod.retrieval_metrics(days=7, db=session, scope=TENANT_SCOPE)
        assert data["p95_latency_ms"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize("days", [1, 7, 365])
    async def test_days_boundary_accepted_by_direct_call(self, days):
        session = _CapturingSession(_latency_rows())
        data = await dmod.retrieval_metrics(days=days, db=session, scope=TENANT_SCOPE)
        assert data["period_days"] == days


class _AnyResult:
    def all(self):
        return []

    def one(self):
        return (0, None, None)

    def scalars(self):
        return self


class _AnySession:
    async def execute(self, stmt):  # noqa: ARG002
        return _AnyResult()


class _PoisonSession:
    """任何真正落到 SQL 层的调用都会失败：用来证明参数校验先于业务执行。"""

    async def execute(self, stmt):  # noqa: ARG002
        raise AssertionError("参数非法时不应触碰数据库")


@pytest.fixture
def client_without_db():
    """参数校验失败时 handler 不应执行：注入的 session 一被查询就炸。"""
    from fastapi.testclient import TestClient

    from app import app as fastapi_app
    from app.database import get_db

    async def _poison_db():
        yield _PoisonSession()

    fastapi_app.dependency_overrides[get_db] = _poison_db
    try:
        yield TestClient(fastapi_app)
    finally:
        fastapi_app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def client_with_fake_db():
    from fastapi.testclient import TestClient

    from app import app as fastapi_app
    from app.database import get_db

    async def _fake_db():
        yield _AnySession()

    fastapi_app.dependency_overrides[get_db] = _fake_db
    try:
        yield TestClient(fastapi_app)
    finally:
        fastapi_app.dependency_overrides.pop(get_db, None)


class TestQueryParamBounds:
    @pytest.mark.parametrize(
        "path,params",
        [
            ("/api/dashboard/hot-queries", {"limit": 0}),
            ("/api/dashboard/hot-queries", {"limit": 101}),
            ("/api/dashboard/hot-queries", {"days": 0}),
            ("/api/dashboard/hot-queries", {"days": 366}),
            ("/api/dashboard/hot-queries", {"limit": 10**9}),
            ("/api/dashboard/low-confidence", {"limit": 0}),
            ("/api/dashboard/low-confidence", {"limit": 201}),
            ("/api/dashboard/metrics", {"days": 0}),
            ("/api/dashboard/metrics", {"days": 366}),
        ],
    )
    def test_out_of_range_returns_422_without_db(self, client_without_db, path, params):
        resp = client_without_db.get(path, params=params)
        assert resp.status_code == 422, resp.text

    @pytest.mark.parametrize(
        "path,params",
        [
            ("/api/dashboard/hot-queries", {"limit": 1, "days": 1}),
            ("/api/dashboard/hot-queries", {"limit": 100, "days": 365}),
            ("/api/dashboard/low-confidence", {"limit": 1}),
            ("/api/dashboard/low-confidence", {"limit": 200}),
            ("/api/dashboard/metrics", {"days": 365}),
            ("/api/dashboard/metrics", {"days": 1}),
        ],
    )
    def test_boundary_values_pass_validation(self, client_with_fake_db, path, params):
        resp = client_with_fake_db.get(path, params=params)
        assert resp.status_code == 200, resp.text

    def test_defaults_kept(self, client_with_fake_db):
        resp = client_with_fake_db.get("/api/dashboard/hot-queries")
        assert resp.status_code == 200
