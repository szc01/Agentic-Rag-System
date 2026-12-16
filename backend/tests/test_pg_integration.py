"""F34：真实 PostgreSQL + pgvector 集成测试（默认跳过，不拖慢默认测试）。

启动测试栈：
    docker compose -f docker-compose.integration.yml up -d --wait
显式开启后才连接测试库（库名必须以 _test 结尾）：
    RUN_PG_INTEGRATION=1 \
    PG_INTEGRATION_URL=postgresql+asyncpg://rag_test:rag_test@localhost:55432/rag_test \
    python -m pytest tests/test_pg_integration.py -q
清理：
    docker compose -f docker-compose.integration.yml down -v
"""
from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.access import AccessScope
from app.models.bm25_index_state import BM25IndexState
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.services.retriever import HybridRetriever
from tests.pg_integration_support import (
    INTEGRATION_SKIP_REASON,
    integration_enabled,
    validate_integration_url,
)

PG_URL = os.environ.get("PG_INTEGRATION_URL", "").strip()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not integration_enabled(), reason=INTEGRATION_SKIP_REASON),
]

DIMENSION = 1024
QUERY_VECTOR = [1.0] + [0.0] * (DIMENSION - 1)
TABLES = "chunks, documents, users, ingestion_jobs, query_logs, reports, bm25_index_state"


def _vec(weights: dict[int, float]) -> list[float]:
    vector = [0.0] * DIMENSION
    for idx, value in weights.items():
        vector[idx] = float(value)
    return vector


def _admin(tenant_id: str) -> AccessScope:
    return AccessScope(tenant_id=tenant_id, owner_id=None, is_admin=True, demo_mode=False)


def _analyst(tenant_id: str, owner_id: int) -> AccessScope:
    return AccessScope(tenant_id=tenant_id, owner_id=owner_id, is_admin=False, demo_mode=False)


async def _truncate_all(engine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE TABLE {TABLES} RESTART IDENTITY CASCADE"))


@pytest_asyncio.fixture
async def pg_stack():
    url = validate_integration_url(PG_URL)
    engine = create_async_engine(url, pool_size=10, max_overflow=10, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    from app import database as database_module

    original_engine = database_module.engine
    database_module.engine = engine  # 让 ensure_schema() 复用被测连接串
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await database_module.ensure_schema()
        await _truncate_all(engine)
        yield engine, session_factory
    finally:
        try:
            await _truncate_all(engine)
        finally:
            await engine.dispose()
            database_module.engine = original_engine


async def _create_user(
    session: AsyncSession,
    username: str,
    tenant_id: str,
    role: str = "analyst",
) -> int:
    user = User(
        username=username,
        tenant_id=tenant_id,
        password_hash="integration-test-not-a-real-hash",
        role=role,
    )
    session.add(user)
    await session.flush()
    return user.id


async def _add_document(
    session: AsyncSession,
    *,
    tenant_id: str,
    owner_id: int | None,
    filename: str,
    embedding: list[float] | None = None,
    file_type: str = "txt",
    title: str = "",
    metadata: dict | None = None,
    content: str | None = None,
    chunk_index: int = 0,
) -> tuple[int, int]:
    doc = Document(
        tenant_id=tenant_id,
        owner_id=owner_id,
        filename=filename,
        file_path=f"/integration/{filename}",
        file_type=file_type,
        title=title or filename,
        total_chunks=1,
        status="ready",
    )
    session.add(doc)
    await session.flush()
    chunk = Chunk(
        tenant_id=tenant_id,
        owner_id=owner_id,
        document_id=doc.id,
        chunk_index=chunk_index,
        content=content if content is not None else f"内容 {filename}",
        embedding=embedding if embedding is not None else QUERY_VECTOR,
        metadata_=metadata or {},
        token_count=4,
    )
    session.add(chunk)
    await session.flush()
    return doc.id, chunk.id


@pytest.mark.asyncio
async def test_schema_creates_vector_extension_and_hnsw_index(pg_stack):
    engine, _session_factory = pg_stack
    async with engine.connect() as conn:
        ext = (await conn.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )).scalar_one_or_none()
        assert ext == "vector"

        indexdef = (await conn.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE tablename = 'chunks' AND indexname = 'ix_chunks_embedding_hnsw'"
            )
        )).scalar_one_or_none()
        assert indexdef is not None
        assert "USING hnsw" in indexdef
        assert "embedding vector_cosine_ops" in indexdef

        tables = set((await conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public'"
            )
        )).scalars().all())
        assert {"users", "documents", "chunks", "bm25_index_state", "ingestion_jobs"} <= tables


@pytest.mark.asyncio
async def test_vector_search_cosine_ordering_and_document_filter(pg_stack):
    _engine, session_factory = pg_stack
    async with session_factory() as session:
        owner_id = await _create_user(session, "order-user", "tenant-order")
        _doc_fast, c_fast = await _add_document(
            session, tenant_id="tenant-order", owner_id=owner_id,
            filename="fast.md", embedding=_vec({0: 1.0}),
        )
        doc_mid, c_mid = await _add_document(
            session, tenant_id="tenant-order", owner_id=owner_id,
            filename="mid.md", embedding=_vec({0: 1.0, 1: 1.0}),
        )
        doc_slow, c_slow = await _add_document(
            session, tenant_id="tenant-order", owner_id=owner_id,
            filename="slow.md", embedding=_vec({0: 0.1, 1: 1.0}),
        )
        await session.commit()

        retriever = HybridRetriever(reranker_enabled=False)
        scope = _admin("tenant-order")
        rows = await retriever._vector_search(QUERY_VECTOR, 3, session, access_scope=scope)
        assert [cid for cid, _score in rows] == [c_fast, c_mid, c_slow]
        assert rows[0][1] == pytest.approx(1.0, abs=1e-4)
        assert rows[1][1] == pytest.approx(1 / (2 ** 0.5), abs=1e-4)
        assert rows[2][1] < rows[1][1]

        filtered = await retriever._vector_search(
            QUERY_VECTOR, 1, session, access_scope=scope,
            filters={"document_ids": [doc_slow, doc_mid]},
        )
        assert [cid for cid, _score in filtered] == [c_mid]

        only_slow = await retriever._vector_search(
            QUERY_VECTOR, 5, session, access_scope=scope,
            filters={"document_ids": [doc_slow]},
        )
        assert [cid for cid, _score in only_slow] == [c_slow]


@pytest.mark.asyncio
async def test_vector_search_file_type_and_metadata_filters_fail_closed(pg_stack):
    _engine, session_factory = pg_stack
    async with session_factory() as session:
        owner_id = await _create_user(session, "filter-user", "tenant-filter")
        _doc_pdf, c_pdf = await _add_document(
            session, tenant_id="tenant-filter", owner_id=owner_id,
            filename="table.pdf", file_type="pdf",
            embedding=_vec({0: 1.0}),
            metadata={"is_table": True, "source_type": "pdf", "page_num": 1},
        )
        doc_md, c_md = await _add_document(
            session, tenant_id="tenant-filter", owner_id=owner_id,
            filename="note.md", file_type="md",
            embedding=_vec({0: 1.0, 1: 1.0}),
            metadata={},  # 缺失 is_table/source_type 属性
        )
        _doc_txt, c_txt = await _add_document(
            session, tenant_id="tenant-filter", owner_id=owner_id,
            filename="plain.txt", file_type="txt",
            embedding=_vec({0: 0.1, 1: 1.0}),
            metadata={"is_table": False},
        )
        await session.commit()

        retriever = HybridRetriever(reranker_enabled=False)
        scope = _admin("tenant-filter")

        md_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=scope,
            filters={"file_types": ["markdown"]},  # md 别名应对上库里的 md
        )
        assert [cid for cid, _score in md_rows] == [c_md]

        table_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=scope,
            filters={"metadata": {"is_table": True}},
        )
        assert [cid for cid, _score in table_rows] == [c_pdf]

        not_table_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=scope,
            filters={"metadata": {"is_table": False}},
        )
        assert [cid for cid, _score in not_table_rows] == [c_txt]

        source_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=scope,
            filters={"metadata": {"source_type": "pdf"}},
        )
        assert [cid for cid, _score in source_rows] == [c_pdf]

        # 缺失 metadata 属性的 chunk 与 document_ids 过滤 AND 后 fail-closed
        combined = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=scope,
            filters={"document_ids": [doc_md], "metadata": {"is_table": True}},
        )
        assert combined == []

        only_md_doc = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=scope,
            filters={"document_ids": [doc_md], "file_types": ["md"]},
        )
        assert [cid for cid, _score in only_md_doc] == [c_md]


@pytest.mark.asyncio
async def test_vector_search_access_scope_isolation_and_filter_and(pg_stack):
    _engine, session_factory = pg_stack
    async with session_factory() as session:
        owner1 = await _create_user(session, "scope-u1", "tenant-a")
        owner2 = await _create_user(session, "scope-u2", "tenant-a")
        owner3 = await _create_user(session, "scope-u3", "tenant-b")
        _doc1, c1 = await _add_document(
            session, tenant_id="tenant-a", owner_id=owner1,
            filename="u1.pdf", file_type="pdf",
            metadata={"is_table": True},
        )
        doc2, c2 = await _add_document(
            session, tenant_id="tenant-a", owner_id=owner2,
            filename="u2.md", file_type="md",
            metadata={"is_table": True},
        )
        doc3, c3 = await _add_document(
            session, tenant_id="tenant-b", owner_id=owner3,
            filename="u3.pdf", file_type="pdf",
            metadata={"is_table": True},
        )
        await session.commit()

        retriever = HybridRetriever(reranker_enabled=False)

        analyst_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_analyst("tenant-a", owner1)
        )
        assert [cid for cid, _score in analyst_rows] == [c1]

        admin_a_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_admin("tenant-a")
        )
        assert {cid for cid, _score in admin_a_rows} == {c1, c2}

        admin_b_rows = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_admin("tenant-b")
        )
        assert [cid for cid, _score in admin_b_rows] == [c3]

        # 过滤器只能收窄，不能越过 owner / tenant 边界
        cross_owner = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_analyst("tenant-a", owner1),
            filters={"document_ids": [doc2]},
        )
        assert cross_owner == []

        cross_tenant = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_admin("tenant-a"),
            filters={"document_ids": [doc3]},
        )
        assert cross_tenant == []

        filtered_md = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_admin("tenant-a"),
            filters={"file_types": ["md"]},
        )
        assert [cid for cid, _score in filtered_md] == [c2]

        filtered_table = await retriever._vector_search(
            QUERY_VECTOR, 10, session, access_scope=_admin("tenant-a"),
            filters={"metadata": {"is_table": True}},
        )
        assert {cid for cid, _score in filtered_table} == {c1, c2}


@pytest.mark.asyncio
async def test_hnsw_index_path_with_seqscan_off(pg_stack):
    _engine, session_factory = pg_stack
    async with session_factory() as session:
        owner_id = await _create_user(session, "hnsw-user", "tenant-hnsw")
        for i in range(8):
            await _add_document(
                session, tenant_id="tenant-hnsw", owner_id=owner_id,
                filename=f"h{i}.txt",
                embedding=_vec({0: 1.0, 1: 0.05 * (i + 1)}),
            )
        await session.commit()

        await session.execute(text("SET LOCAL enable_seqscan = off"))
        explain_stmt = (
            select(Chunk.id)
            .where(Chunk.embedding.isnot(None))
            .order_by(Chunk.embedding.cosine_distance(QUERY_VECTOR))
            .limit(5)
        )
        compiled_sql = str(explain_stmt.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        ))
        plan_rows = (await session.execute(
            text("EXPLAIN (FORMAT TEXT) " + compiled_sql)
        )).scalars().all()
        plan = "\n".join(str(line) for line in plan_rows).lower()
        assert "ix_chunks_embedding_hnsw" in plan


@pytest.mark.asyncio
async def test_hybrid_search_real_pg_and_bm25_snapshot_roundtrip(pg_stack):
    _engine, session_factory = pg_stack
    async with session_factory() as session:
        owner_id = await _create_user(session, "hybrid-user", "tenant-hybrid")
        _doc1, c1 = await _add_document(
            session, tenant_id="tenant-hybrid", owner_id=owner_id,
            filename="alpha.txt", title="Alpha 文档", file_type="txt",
            content="alpha 检索 测试内容", embedding=_vec({0: 1.0}),
            metadata={"section": "s1"},
        )
        _doc2, c2 = await _add_document(
            session, tenant_id="tenant-hybrid", owner_id=owner_id,
            filename="beta.txt", title="Beta 文档", file_type="txt",
            content="beta 其他内容", embedding=_vec({0: 0.1, 1: 1.0}),
        )
        await session.commit()

        retriever = HybridRetriever(reranker_enabled=False, top_k=2)
        results = await retriever.hybrid_search(
            "alpha", QUERY_VECTOR, session,
            top_k=2, mode="hybrid", enhance="none",
            access_scope=_admin("tenant-hybrid"),
            rerank_override=False, apply_diversity=False,
        )
        assert [r.chunk_id for r in results] == [c1, c2]
        assert results[0].document_title == "Alpha 文档"
        assert results[0].content == "alpha 检索 测试内容"
        assert results[0].metadata == {"section": "s1"}
        assert results[0].vector_score == pytest.approx(1.0, abs=1e-4)
        assert results[0].final_score >= results[1].final_score > 0

        snapshot_row = (await session.execute(
            select(BM25IndexState).where(BM25IndexState.singleton_id == "singleton")
        )).scalar_one_or_none()
        assert snapshot_row is not None
        assert snapshot_row.chunk_count == 2
        assert snapshot_row.state.get("version") == 3
        assert snapshot_row.state.get("revision") == 1

        # 新实例只通过 JSONB 快照恢复，不重新全量扫描 chunks
        reloaded = HybridRetriever(reranker_enabled=False)
        await reloaded.ensure_index(session)
        assert reloaded._index_built is True
        assert reloaded._chunk_ids == {c1, c2}
        assert reloaded._snapshot_revision == 1
        assert reloaded._chunk_attributes[c1]["metadata"] == {"section": "s1"}


@pytest.mark.asyncio
async def test_concurrent_sessions_search_write_delete(pg_stack):
    _engine, session_factory = pg_stack
    async with session_factory() as session:
        owner_a = await _create_user(session, "conc-a", "tenant-conc-a")
        owner_b = await _create_user(session, "conc-b", "tenant-conc-b")
        _doc_a_keep, c_a_keep = await _add_document(
            session, tenant_id="tenant-conc-a", owner_id=owner_a,
            filename="a-keep.txt", embedding=_vec({0: 1.0}),
        )
        _doc_a_del, c_a_del = await _add_document(
            session, tenant_id="tenant-conc-a", owner_id=owner_a,
            filename="a-delete.txt", embedding=_vec({0: 1.0}),
        )
        _doc_b_keep, c_b_keep = await _add_document(
            session, tenant_id="tenant-conc-b", owner_id=owner_b,
            filename="b-keep.txt", embedding=_vec({0: 1.0}),
        )
        await session.commit()

    scope_a = _analyst("tenant-conc-a", owner_a)
    scope_b = _analyst("tenant-conc-b", owner_b)
    retriever = HybridRetriever(reranker_enabled=False)

    async def search_worker(scope: AccessScope, rounds: int = 4) -> set[int]:
        seen: set[int] = set()
        for _ in range(rounds):
            async with session_factory() as session:
                rows = await retriever._vector_search(
                    QUERY_VECTOR, 20, session, access_scope=scope
                )
                seen.update(cid for cid, _score in rows)
            await asyncio.sleep(0)
        return seen

    async def add_docs(tenant_id: str, owner_id: int, prefix: str) -> list[int]:
        ids: list[int] = []
        async with session_factory() as session:
            for i in range(2):
                _doc_id, chunk_id = await _add_document(
                    session, tenant_id=tenant_id, owner_id=owner_id,
                    filename=f"{prefix}-{i}.txt",
                    embedding=_vec({0: 1.0, 1: 0.02 * (i + 1)}),
                )
                ids.append(chunk_id)
            await session.commit()
        return ids

    async def delete_one(chunk_id: int) -> None:
        async with session_factory() as session:
            await session.execute(delete(Chunk).where(Chunk.id == chunk_id))
            await session.commit()

    results = await asyncio.gather(
        search_worker(scope_a),
        search_worker(scope_a),
        search_worker(scope_b),
        add_docs("tenant-conc-a", owner_a, "a-new"),
        add_docs("tenant-conc-b", owner_b, "b-new"),
        delete_one(c_a_del),
    )
    seen_a = results[0] | results[1]
    seen_b = results[2]
    new_a = set(results[3])
    new_b = set(results[4])

    async with session_factory() as session:
        rows = (await session.execute(
            select(Chunk.id, Chunk.tenant_id, Chunk.owner_id)
        )).all()
    tenant_a_ids = {row.id for row in rows if row.tenant_id == "tenant-conc-a"}
    tenant_b_ids = {row.id for row in rows if row.tenant_id == "tenant-conc-b"}

    assert tenant_a_ids == {c_a_keep} | new_a
    assert tenant_b_ids == {c_b_keep} | new_b
    assert c_a_del not in tenant_a_ids
    assert len(tenant_a_ids) == 3
    assert len(tenant_b_ids) == 3

    # 并发检索若看到删除前的 chunk 仍属本租户；绝不能出现另一租户的 chunk
    assert seen_a <= tenant_a_ids | {c_a_del}
    assert seen_a.isdisjoint(tenant_b_ids)
    assert seen_b <= tenant_b_ids
    assert seen_b.isdisjoint(tenant_a_ids | {c_a_del})
    assert seen_a and seen_b
