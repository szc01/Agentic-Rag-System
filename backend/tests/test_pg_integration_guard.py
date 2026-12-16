"""F34：集成测试栈的静态护栏（无需 Docker / PostgreSQL，默认全量会运行）。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from tests.pg_integration_support import (
    INTEGRATION_SKIP_REASON,
    integration_enabled,
    validate_integration_url,
)

ROOT = Path(__file__).resolve().parents[2]


def test_validate_integration_url_requires_test_database_suffix():
    good = "postgresql+asyncpg://rag_test:rag_test@localhost:55432/rag_test"
    assert validate_integration_url(good) == good

    for bad in (
        "",
        "   ",
        "postgresql+asyncpg://rag_user:rag_pass@localhost:5432/rag_db",
        "postgresql+asyncpg://rag_user:rag_pass@localhost:5432/rag_test_backup",
        "mysql+asyncpg://rag_test:rag_test@localhost:3306/rag_test",
    ):
        with pytest.raises(ValueError):
            validate_integration_url(bad)


def test_integration_compose_is_independent_from_main_stack():
    main = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    integ = yaml.safe_load(
        (ROOT / "docker-compose.integration.yml").read_text(encoding="utf-8")
    )

    pg = integ["services"]["postgres"]
    assert pg["image"] == "pgvector/pgvector:pg16"
    assert pg["environment"]["POSTGRES_DB"] == "rag_test"
    assert pg["environment"]["POSTGRES_USER"] == "rag_test"
    assert "55432:5432" in pg["ports"]
    assert "healthcheck" in pg
    assert any("scripts/init-db.sql" in str(v) for v in pg.get("volumes", []))
    assert any("integration" in str(v) for v in pg.get("volumes", []))

    redis = integ["services"]["redis"]
    assert redis["image"] == "redis:7-alpine"
    assert "56379:6379" in redis["ports"]
    assert "healthcheck" in redis

    main_containers = {
        svc.get("container_name") for svc in main["services"].values()
        if svc.get("container_name")
    }
    integ_containers = {
        svc.get("container_name") for svc in integ["services"].values()
        if svc.get("container_name")
    }
    assert main_containers
    assert integ_containers
    assert main_containers.isdisjoint(integ_containers)

    main_volumes = set((main.get("volumes") or {}).keys())
    integ_volumes = set((integ.get("volumes") or {}).keys())
    assert main_volumes.isdisjoint(integ_volumes)

    main_networks = set((main.get("networks") or {}).keys())
    integ_networks = set((integ.get("networks") or {}).keys())
    assert main_networks.isdisjoint(integ_networks)


def test_integration_marker_and_skip_reason_documented():
    pytest_ini = (ROOT / "backend" / "pytest.ini").read_text(encoding="utf-8")
    assert "integration:" in pytest_ini
    assert "RUN_PG_INTEGRATION=1" in INTEGRATION_SKIP_REASON
    assert "PG_INTEGRATION_URL=" in INTEGRATION_SKIP_REASON
    assert "docker compose -f docker-compose.integration.yml up -d" in INTEGRATION_SKIP_REASON
    # 未显式开启时绝不能判定为已启用
    if "RUN_PG_INTEGRATION" not in os.environ and "PG_INTEGRATION_URL" not in os.environ:
        assert integration_enabled() is False
