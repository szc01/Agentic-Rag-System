"""F34：真实 PostgreSQL + pgvector 集成测试的开关与安全护栏。

默认不连库；只有显式同时设置 RUN_PG_INTEGRATION=1 与 PG_INTEGRATION_URL 才运行。
任何清理/建表前都先校验库名必须以 ``_test`` 结尾，避免误清开发库。
"""
from __future__ import annotations

import os

from sqlalchemy.engine import make_url

INTEGRATION_SKIP_REASON = (
    "真实 PostgreSQL+pgvector 集成未开启：先执行 "
    "docker compose -f docker-compose.integration.yml up -d，再设置 "
    "RUN_PG_INTEGRATION=1 与 "
    "PG_INTEGRATION_URL=postgresql+asyncpg://rag_test:rag_test@localhost:55432/rag_test"
)


def integration_enabled() -> bool:
    return (
        os.environ.get("RUN_PG_INTEGRATION", "").strip() == "1"
        and bool(os.environ.get("PG_INTEGRATION_URL", "").strip())
    )


def validate_integration_url(url: str | None) -> str:
    """校验集成测试连接串：非空、PostgreSQL、库名以 ``_test`` 结尾。"""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("PG_INTEGRATION_URL 未设置")
    parsed = make_url(raw)
    if parsed.get_backend_name() != "postgresql":
        raise ValueError(f"PG_INTEGRATION_URL 必须是 PostgreSQL 连接串，实际为 {parsed.drivername!r}")
    database = (parsed.database or "").strip()
    if not database.endswith("_test"):
        raise ValueError(
            f"拒绝连接非测试库 {database!r}：PG_INTEGRATION_URL 的库名必须以 _test 结尾"
        )
    return raw
