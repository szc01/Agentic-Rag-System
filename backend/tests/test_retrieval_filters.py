"""F29：检索元数据过滤（模型 / 两路召回 / 快照 / 全链路透传）。

覆盖点与任务清单逐条对应：
  - 过滤模型：document_ids / file_types / metadata 的规范化、上限与非法输入；
  - BM25：过滤在打分和 top-k 截断之前生效，缺属性 fail-closed；
  - 向量：过滤条件下推到 SQL，AccessScope 条件始终保留；
  - hybrid / rewrite(+HyDE)：同一份 filters 透传到每个子查询；
  - 快照 v2 fallback、v3 属性往返、增量写入；
  - Graph / REST / SSE / 报告 / MCP 的透传与 422 / ToolError。
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.access import AccessScope
from app.retrieval_filters import RetrievalFilters, coerce_filters, parse_filters_param
from app.services.agents.types import CriticVerdict, SubQuery
from app.services.bm25_persistence import (
    SCHEMA_VERSION,
    apply_snapshot,
    load_snapshot,
    save_snapshot,
)
from app.services.retriever import HybridRetriever, RetrievalResult


# ── 1. 过滤模型 ────────────────────────────────────────────────


class TestRetrievalFilterModel:
    def test_empty_values_mean_no_constraint(self):
        for value in (None, {}, {"document_ids": [], "file_types": [], "metadata": {}}):
            filters = coerce_filters(value)
            assert filters is None

    def test_document_ids_are_deduplicated_and_positive(self):
        filters = RetrievalFilters(document_ids=[3, 1, 3, 2])
        assert filters.document_ids == [3, 1, 2]
        assert filters.document_id_set == frozenset({1, 2, 3})

    @pytest.mark.parametrize("bad", [0, -1, True, "1", 1.5, [1, 0], "1,2"])
    def test_invalid_document_ids_raise(self, bad):
        with pytest.raises(ValueError):
            RetrievalFilters(document_ids=bad)

    def test_document_ids_limit_is_fifty(self):
        assert len(RetrievalFilters(document_ids=list(range(1, 51))).document_ids) == 50
        with pytest.raises(ValueError):
            RetrievalFilters(document_ids=list(range(1, 52)))

    def test_file_types_are_normalized_and_aliases_are_expanded(self):
        filters = RetrievalFilters(file_types=[" .PDF ", "PDF", "Markdown", "html"])
        assert filters.file_types == ["pdf", "markdown", "html"]
        assert filters.file_type_set == frozenset({"pdf", "md", "markdown", "html", "htm"})

    @pytest.mark.parametrize("bad", [["exe"], [""], ["pdf", "exe"], "pdf", [1]])
    def test_invalid_file_types_raise(self, bad):
        with pytest.raises(ValueError):
            RetrievalFilters(file_types=bad)

    def test_all_allowed_file_types_are_accepted(self):
        values = ["pdf", "docx", "md", "markdown", "txt", "html", "htm"]
        filters = RetrievalFilters(file_types=values)
        assert len(filters.file_types) == 7
        assert len(filters.file_types) <= 10

    def test_metadata_whitelist_and_scalar_types(self):
        filters = RetrievalFilters(
            metadata={
                "source_type": " pdf ",
                "is_table": True,
                "is_code": False,
                "is_heading": True,
                "page_num": 3,
            }
        )
        assert filters.metadata == {
            "source_type": "pdf",
            "is_table": True,
            "is_code": False,
            "is_heading": True,
            "page_num": 3,
        }

    @pytest.mark.parametrize(
        "metadata",
        [
            {"unknown": "x"},
            {"is_table": "true"},
            {"page_num": 0},
            {"page_num": True},
            {"section": ""},
            {"section": "x" * 201},
            {"source_type": 1},
            {"page_num": "3"},
        ],
    )
    def test_invalid_metadata_raises(self, metadata):
        with pytest.raises(ValueError):
            RetrievalFilters(metadata=metadata)

    def test_metadata_limit_is_five_keys(self):
        with pytest.raises(ValueError):
            RetrievalFilters(
                metadata={
                    "source_type": "pdf",
                    "is_table": True,
                    "is_code": False,
                    "is_heading": True,
                    "page_num": 1,
                    "section": "x",
                }
            )

    def test_unknown_top_level_field_is_rejected(self):
        with pytest.raises(ValueError):
            RetrievalFilters(tenant_id="other")

    def test_matches_is_fail_closed_for_missing_attributes(self):
        filters = RetrievalFilters(
            document_ids=[1], file_types=["pdf"], metadata={"is_table": True}
        )
        assert filters.matches(
            document_id=1, file_type="pdf", metadata={"is_table": True}
        )
        assert not filters.matches(document_id=None, file_type="pdf", metadata={"is_table": True})
        assert not filters.matches(document_id=1, file_type="md", metadata={"is_table": True})
        assert not filters.matches(document_id=1, file_type="pdf", metadata={})
        assert not filters.matches(document_id=1, file_type="pdf", metadata=None)

    def test_parse_filters_param_accepts_json_and_rejects_bad_json(self):
        parsed = parse_filters_param('{"document_ids": [2]}')
        assert parsed.document_ids == [2]
        assert parse_filters_param("") is None
        assert parse_filters_param("null") is None
        with pytest.raises(ValueError):
            parse_filters_param("{not json")
        with pytest.raises(ValueError):
            parse_filters_param("[1, 2]")


# ── 2. BM25 过滤（top-k 前生效）────────────────────────────────


def _chunk(
    cid: int,
    content: str,
    *,
    document_id: int | None,
    file_type: str,
    metadata: dict | None = None,
    tenant_id: str = "default",
    owner_id: int | None = None,
) -> dict:
    return {
        "chunk_id": cid,
        "content": content,
        "tenant_id": tenant_id,
        "owner_id": owner_id,
        "document_id": document_id,
        "file_type": file_type,
        "metadata": metadata or {},
    }


class TestBM25Filtering:
    @staticmethod
    def _retriever() -> HybridRetriever:
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index(
            [
                _chunk(1, "alpha alpha alpha alpha", document_id=1, file_type="pdf"),
                _chunk(2, "alpha alpha alpha", document_id=2, file_type="pdf"),
                _chunk(3, "alpha alpha", document_id=3, file_type="md"),
                _chunk(
                    4,
                    "alpha",
                    document_id=3,
                    file_type="md",
                    metadata={"is_table": True, "source_type": "report"},
                ),
                # 噪声：让 alpha 的 df < n/2，BM25 idf 才为正
                *[
                    _chunk(90 + i, "beta", document_id=90 + i, file_type="txt")
                    for i in range(20)
                ],
            ]
        )
        return r

    def test_filter_applies_before_top_k_truncation(self):
        r = self._retriever()
        assert [cid for cid, _ in r._bm25_search("alpha", 2)] == [1, 2]

        filters = RetrievalFilters(document_ids=[3])
        assert [cid for cid, _ in r._bm25_search("alpha", 2, filters=filters)] == [3, 4]

    def test_file_type_and_metadata_and_combination(self):
        r = self._retriever()
        assert [cid for cid, _ in r._bm25_search(
            "alpha", 5, filters=RetrievalFilters(file_types=["markdown"])
        )] == [3, 4]
        assert [cid for cid, _ in r._bm25_search(
            "alpha", 5, filters=RetrievalFilters(metadata={"is_table": True})
        )] == [4]
        assert [cid for cid, _ in r._bm25_search(
            "alpha",
            5,
            filters=RetrievalFilters(
                document_ids=[3],
                file_types=["md"],
                metadata={"is_table": True},
            ),
        )] == [4]

    def test_access_scope_and_filters_are_anded(self):
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index(
            [
                _chunk(1, "alpha", document_id=1, file_type="pdf", tenant_id="a"),
                _chunk(2, "alpha", document_id=2, file_type="pdf", tenant_id="b"),
            ]
        )
        scope = AccessScope(tenant_id="a", owner_id=1, is_admin=False, demo_mode=False)
        # 传 B 租户的 document_id 只能得到空结果，不能泄露其存在性
        filters = RetrievalFilters(document_ids=[2])
        assert r._bm25_search("alpha", 5, access_scope=scope, filters=filters) == []

    def test_missing_attributes_are_not_matched(self):
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index(
            [
                {"chunk_id": 1, "content": "alpha"},
                {"chunk_id": 2, "content": "beta"},
                {"chunk_id": 3, "content": "beta"},
            ]
        )
        assert r._bm25_search(
            "alpha", 5, filters=RetrievalFilters(document_ids=[1])
        ) == []
        assert [cid for cid, _ in r._bm25_search("alpha", 5)] == [1]


# ── 3. 向量过滤（SQL 下推）─────────────────────────────────────


class _EmptyResult:
    def all(self):
        return []


class _CapturingDB:
    def __init__(self):
        self.stmt = None

    async def execute(self, stmt):
        self.stmt = stmt
        return _EmptyResult()


class TestVectorFiltering:
    @pytest.mark.asyncio
    async def test_filters_and_scope_are_both_in_sql(self):
        db = _CapturingDB()
        r = HybridRetriever(reranker_enabled=False)
        scope = AccessScope(tenant_id="tenant-a", owner_id=7, is_admin=False, demo_mode=False)
        filters = RetrievalFilters(
            document_ids=[1, 2],
            file_types=[".PDF"],
            metadata={"is_table": True, "source_type": "企业秘密"},
        )

        await r._vector_search([0.1] * 1024, 10, db, access_scope=scope, filters=filters)

        sql = str(db.stmt.compile(dialect=postgresql.dialect()))
        assert "chunks.document_id IN" in sql
        assert "lower(documents.file_type) IN" in sql
        assert "chunks.metadata ->>" in sql
        # AccessScope 条件没有被过滤参数替换掉
        assert "chunks.tenant_id =" in sql
        assert "chunks.owner_id =" in sql
        # 不可信字符串只走绑定参数，不出现在 SQL 文本里
        assert "企业秘密" not in sql
        assert sql.index("chunks.document_id IN") < sql.index("LIMIT")

    @pytest.mark.asyncio
    async def test_no_filters_keeps_old_sql_shape(self):
        db = _CapturingDB()
        r = HybridRetriever(reranker_enabled=False)
        await r._vector_search([0.1] * 1024, 5, db)
        sql = str(db.stmt.compile(dialect=postgresql.dialect()))
        assert "documents" not in sql
        assert "metadata" not in sql
        assert "chunks.embedding IS NOT NULL" in sql


# ── 4. hybrid / rewrite 透传 ───────────────────────────────────


class TestHybridAndRewritePropagation:
    @pytest.mark.asyncio
    async def test_hybrid_passes_same_filters_to_both_recall_paths(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        r._index_built = True
        filters = RetrievalFilters(document_ids=[9])
        seen = {}

        async def ensure_index(_db):
            return None

        def bm25(_query, _top_k, access_scope=None, filters=None):
            seen["bm25"] = filters
            return [(2, 1.0)]

        async def vector(_embedding, _top_k, _db, access_scope=None, filters=None):
            seen["vector"] = filters
            return [(2, 1.0)]

        async def hydrate(ranked, _db, bm25_map=None, vector_map=None, access_scope=None):
            return [RetrievalResult(chunk_id=cid, content="x", final_score=s) for cid, s in ranked]

        monkeypatch.setattr(r, "ensure_index", ensure_index)
        monkeypatch.setattr(r, "_bm25_search", bm25)
        monkeypatch.setattr(r, "_vector_search", vector)
        monkeypatch.setattr(r, "_hydrate_results", hydrate)

        out = await r.hybrid_search(
            "q", [0.1], None, top_k=1, access_scope=AccessScope(), filters=filters
        )

        assert [x.chunk_id for x in out] == [2]
        assert seen["bm25"] is filters
        assert seen["vector"] is filters

    @pytest.mark.asyncio
    async def test_rewrite_and_hyde_pass_filters_to_every_subquery(self, monkeypatch):
        from app.services import query_enhance

        r = HybridRetriever(reranker_enabled=False)
        filters = RetrievalFilters(file_types=["pdf"])
        calls = []

        async def fake_search(
            query,
            query_embedding,
            db,
            top_k=None,
            mode="hybrid",
            enhance="auto",
            access_scope=None,
            rerank_override=None,
            apply_diversity=None,
            filters=None,
        ):
            calls.append(
                {
                    "query": query,
                    "filters": filters,
                    "apply_diversity": apply_diversity,
                    "rerank_override": rerank_override,
                }
            )
            return [RetrievalResult(chunk_id=len(calls), content=query, final_score=0.5)]

        monkeypatch.setattr(r, "hybrid_search", fake_search)
        monkeypatch.setattr(
            query_enhance.query_enhancer,
            "rewrite",
            AsyncMock(return_value=["变体A", "变体B"]),
        )
        monkeypatch.setattr(
            query_enhance.query_enhancer,
            "hyde",
            AsyncMock(return_value="假设文档"),
        )

        out = await r._search_with_rewrite(
            "原始问题",
            [0.1],
            None,
            k=2,
            mode="hybrid",
            access_scope=AccessScope(),
            reranker_enabled=False,
            use_hyde=True,
            filters=filters,
        )

        assert len(calls) == 3
        assert [c["query"] for c in calls] == ["原始问题", "变体A", "变体B"]
        assert all(c["filters"] is filters for c in calls)
        assert all(c["apply_diversity"] is False for c in calls)
        assert len(out) == 2


# ── 5. 快照 v3 / 增量写入 ──────────────────────────────────────


class TestSnapshotV3:
    @pytest.mark.asyncio
    async def test_v2_snapshot_falls_back(self):
        row = MagicMock()
        row.state = {
            "version": 2,
            "postings": {},
            "chunk_freqs": {},
            "doc_lengths": {},
            "doc_freq": {},
            "chunk_ids": [],
            "total_tokens": 0,
        }
        row.chunk_count = 0
        db = AsyncMock()

        async def execute(stmt):
            result = MagicMock()
            if "count" in str(stmt).lower():
                result.scalar_one.return_value = 0
            else:
                result.scalar_one_or_none.return_value = row
            return result

        db.execute = execute
        assert await load_snapshot(db) is None

    @pytest.mark.asyncio
    async def test_attributes_round_trip_and_snapshot_version_is_three(self):
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index(
            [
                _chunk(
                    1,
                    "alpha",
                    document_id=11,
                    file_type="pdf",
                    metadata={"is_table": True, "source_type": "report", "ignored": "x"},
                ),
                _chunk(90, "beta", document_id=90, file_type="txt"),
                _chunk(91, "beta", document_id=91, file_type="txt"),
                _chunk(92, "beta", document_id=92, file_type="txt"),
            ]
        )
        existing = MagicMock()
        existing.state = {}
        session = AsyncMock()

        async def execute(_stmt):
            result = MagicMock()
            result.scalar_one_or_none.return_value = existing
            return result

        session.execute = execute
        assert await save_snapshot(r, session) is True
        assert existing.state["version"] == SCHEMA_VERSION == 3
        assert existing.state["chunk_attributes"]["1"] == {
            "document_id": 11,
            "file_type": "pdf",
            "metadata": {"is_table": True, "source_type": "report"},
        }

        row = MagicMock()
        row.state = existing.state
        row.chunk_count = 4
        load_db = AsyncMock()
        calls = {"n": 0}

        async def load_execute(_stmt):
            calls["n"] += 1
            result = MagicMock()
            if calls["n"] == 1:
                result.scalar_one_or_none.return_value = row
            else:
                result.scalar_one.return_value = 4
            return result

        load_db.execute = load_execute
        snap = await load_snapshot(load_db)
        assert snap is not None

        restored = HybridRetriever(reranker_enabled=False)
        apply_snapshot(restored, snap)
        assert restored._chunk_attributes[1]["document_id"] == 11
        assert [cid for cid, _ in restored._bm25_search(
            "alpha", 5, filters=RetrievalFilters(metadata={"source_type": "report"})
        )] == [1]

    @pytest.mark.asyncio
    async def test_incremental_update_chunks_carries_attributes(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index(
            [
                {"chunk_id": 90, "content": "beta"},
                {"chunk_id": 91, "content": "beta"},
            ]
        )

        async def ensure_index(_db):
            return None

        async def save(_r, _db, force=False):
            return True

        monkeypatch.setattr(r, "ensure_index", ensure_index)
        monkeypatch.setattr("app.services.bm25_persistence.save_snapshot", save)

        await r.update_chunks(
            [],
            [
                _chunk(
                    7,
                    "alpha",
                    document_id=70,
                    file_type="docx",
                    metadata={"is_code": True},
                )
            ],
            None,
        )
        assert [cid for cid, _ in r._bm25_search(
            "alpha", 5, filters=RetrievalFilters(document_ids=[70])
        )] == [7]
        assert r._chunk_attributes[7]["file_type"] == "docx"

    @pytest.mark.asyncio
    async def test_load_chunks_from_db_selects_filter_attributes(self):
        r = HybridRetriever(reranker_enabled=False)
        db = AsyncMock()

        async def execute(_stmt):
            result = MagicMock()
            result.all.return_value = [
                SimpleNamespace(
                    id=1,
                    content="alpha",
                    tenant_id="default",
                    owner_id=None,
                    document_id=5,
                    metadata_={"is_table": True},
                    file_type="pdf",
                )
            ]
            return result

        db.execute = execute
        chunks = await r._load_chunks_from_db(db)
        assert chunks == [
            {
                "chunk_id": 1,
                "content": "alpha",
                "tenant_id": "default",
                "owner_id": None,
                "document_id": 5,
                "file_type": "pdf",
                "metadata": {"is_table": True},
            }
        ]


# ── 6. Graph / REST / SSE ─────────────────────────────────────


def _patch_graph_agents(monkeypatch, seen_filters: list, *, extra_query: bool = False):
    from app.services.agents import critic as c
    from app.services.agents import planner as p
    from app.services.agents import retrieval as r
    from app.services.agents import synthesizer as s

    async def fake_plan(question, history=None):
        return [SubQuery("子查询1")]

    async def fake_retrieve(state, db):
        seen_filters.append(state.get("filters"))
        return {
            "retrieved_chunks": [],
            "current_query_index": state.get("current_query_index", 0) + 1,
        }

    calls = {"critic": 0}

    async def fake_critique(state):
        calls["critic"] += 1
        if extra_query and calls["critic"] == 1:
            return {
                "critic_verdict": CriticVerdict(
                    sufficient=False, confidence=0.2, suggested_queries=["补充查询"]
                )
            }
        return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.8)}

    async def fake_synthesize(state):
        return {
            "answer": "答案",
            "citations": [],
            "confidence_score": 0.8,
            "citation_valid": True,
        }

    async def fake_synthesize_stream(state):
        yield ("token", "答")
        yield ("result", {
            "answer": "答",
            "citations": [],
            "confidence_score": 0.8,
            "citation_valid": True,
        })

    monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
    monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
    monkeypatch.setattr(s.synthesizer_agent, "synthesize", fake_synthesize)
    monkeypatch.setattr(s.synthesizer_agent, "synthesize_stream", fake_synthesize_stream)


class TestGraphPropagation:
    @pytest.mark.asyncio
    async def test_run_agentic_query_writes_filters_into_state(self, monkeypatch):
        from app import graph as G

        seen = []
        _patch_graph_agents(monkeypatch, seen)
        await G.run_agentic_query(
            "问题", object(), filters={"document_ids": [1], "file_types": ["pdf"]}
        )
        assert seen == [{"document_ids": [1], "file_types": ["pdf"]}]

    @pytest.mark.asyncio
    async def test_critic_extra_query_inherits_filters(self, monkeypatch):
        from app import graph as G

        seen = []
        _patch_graph_agents(monkeypatch, seen, extra_query=True)
        await G.run_agentic_query("问题", object(), filters={"document_ids": [2]})
        assert seen == [{"document_ids": [2]}, {"document_ids": [2]}]

    @pytest.mark.asyncio
    async def test_stream_writes_filters_into_every_state(self, monkeypatch):
        from app import graph as G

        seen = []
        _patch_graph_agents(monkeypatch, seen)
        async for _ in G.run_agentic_query_stream(
            "问题", object(), filters={"metadata": {"is_table": True}}
        ):
            pass
        assert seen == [{"metadata": {"is_table": True}}]

    @pytest.mark.asyncio
    async def test_illegal_filters_raise_value_error(self):
        from app import graph as G

        with pytest.raises(ValueError):
            await G.run_agentic_query("问题", object(), filters={"document_ids": [0]})


class TestApiPropagation:
    @staticmethod
    def _client(monkeypatch, captured: dict):
        from fastapi.testclient import TestClient

        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.database import get_db

        async def fake_search_and_log(
            q, top_k, use_agentic, db, history=None, thread_id=None,
            access_scope=None, filters=None,
        ):
            captured["filters"] = filters
            return {
                "answer": "a",
                "citations": [],
                "confidence_score": 0.5,
                "citation_valid": True,
                "trace": {},
                "latency_ms": 1,
                "query_log_id": 1,
                "usage": {},
            }

        class _Session:
            def add(self, _obj):
                return None

            async def commit(self):
                return None

            async def rollback(self):
                return None

        async def override():
            yield _Session()

        monkeypatch.setattr(search_mod, "_search_and_log", fake_search_and_log)
        fastapi_app.dependency_overrides[get_db] = override
        return TestClient(fastapi_app), fastapi_app, get_db

    def test_get_search_parses_json_filters(self, monkeypatch):
        captured = {}
        client, app, dep = self._client(monkeypatch, captured)
        try:
            filters = {"document_ids": [1, 2], "file_types": ["pdf"]}
            resp = client.get(
                "/api/search",
                params={"q": "问题", "use_agentic": "false", "filters": json.dumps(filters)},
            )
        finally:
            app.dependency_overrides.pop(dep, None)
        assert resp.status_code == 200, resp.text
        assert captured["filters"].document_ids == [1, 2]
        assert captured["filters"].file_types == ["pdf"]

    def test_get_search_invalid_json_is_422(self, monkeypatch):
        captured = {}
        client, app, dep = self._client(monkeypatch, captured)
        try:
            resp = client.get("/api/search", params={"q": "问题", "filters": "{bad"})
        finally:
            app.dependency_overrides.pop(dep, None)
        assert resp.status_code == 422
        assert "filters 非法" in resp.text

    def test_post_chat_invalid_filter_value_is_422(self, monkeypatch):
        captured = {}
        client, app, dep = self._client(monkeypatch, captured)
        try:
            resp = client.post(
                "/api/search/chat",
                json={"question": "问题", "filters": {"document_ids": [0]}},
            )
        finally:
            app.dependency_overrides.pop(dep, None)
        assert resp.status_code == 422
        assert captured == {}

    def test_post_chat_passes_filters_object(self, monkeypatch):
        captured = {}
        client, app, dep = self._client(monkeypatch, captured)
        try:
            resp = client.post(
                "/api/search/chat",
                json={
                    "question": "问题",
                    "filters": {"metadata": {"is_table": True}, "file_types": ["md"]},
                },
            )
        finally:
            app.dependency_overrides.pop(dep, None)
        assert resp.status_code == 200, resp.text
        assert captured["filters"].metadata == {"is_table": True}
        assert captured["filters"].file_types == ["md"]

    @pytest.mark.asyncio
    async def test_stream_search_passes_filters(self, monkeypatch):
        from app.api import search as search_mod

        captured = {}
        filters = RetrievalFilters(document_ids=[3])

        async def fake_stream(question, db, history=None, thread_id=None,
                              access_scope=None, top_k=5, filters=None):
            captured["filters"] = filters
            yield {
                "type": "result",
                "answer": "a",
                "citations": [],
                "confidence_score": 0.5,
                "citation_valid": True,
                "trace": {},
            }

        async def fake_write(*_args, **_kwargs):
            return 1

        monkeypatch.setattr(search_mod, "run_agentic_query_stream", fake_stream)
        monkeypatch.setattr(search_mod, "_write_query_log", fake_write)

        class _Session:
            async def commit(self):
                return None

            async def rollback(self):
                return None

        async for _event, _data in search_mod._stream_search(
            "问题", 3, True, _Session(), filters=filters
        ):
            pass
        assert captured["filters"] is filters


# ── 7. 报告 / MCP / 入库 ───────────────────────────────────────


class TestReportAndMcp:
    @pytest.mark.asyncio
    async def test_report_task_carries_filters_and_records_stats(self, monkeypatch):
        from app.api import report as report_mod

        report = SimpleNamespace(
            topic="主题",
            depth=2,
            status="generating",
            content="",
            citations=[],
            stats={"filters": {"document_ids": [4]}},
            completed_at=None,
        )
        captured = {}

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def get(self, _model, _id):
                return report

            async def commit(self):
                return None

        async def fake_run(topic, depth, db, access_scope=None, filters=None):
            captured["filters"] = filters
            return {
                "answer": "# 报告",
                "citations": [],
                "confidence_score": 0.9,
                "trace": {"sub_queries": ["q"], "chunks_retrieved": 3, "iterations": 2},
            }

        monkeypatch.setattr(report_mod, "AsyncSessionLocal", lambda: _Session())
        monkeypatch.setattr("app.graph.run_agentic_report", fake_run)

        await report_mod._generate_report_task(
            1, {"tenant_id": "default"}, {"document_ids": [4], "file_types": ["PDF"]}
        )

        assert captured["filters"].document_ids == [4]
        assert captured["filters"].file_types == ["pdf"]
        assert report.stats["filters"] == {"document_ids": [4], "file_types": ["pdf"]}
        assert report.status == "ready"

    @pytest.mark.asyncio
    async def test_mcp_hybrid_search_accepts_filters(self, monkeypatch):
        import app.mcp_server as ms
        from app.mcp_server import mcp

        captured = {}

        class _FakeRetriever:
            async def hybrid_search(
                self, query, query_embedding, db, top_k=5, access_scope=None, filters=None
            ):
                captured["filters"] = filters
                return []

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _Session())
        monkeypatch.setattr(
            "app.services.embedding.embedding_service",
            SimpleNamespace(embed_query=lambda _q: [0.1]),
        )
        monkeypatch.setattr("app.services.retriever.retriever", _FakeRetriever())

        result = await mcp.call_tool(
            "hybrid_search",
            {"query": "q", "filters": {"document_ids": [8], "file_types": ["md"]}},
        )
        assert result.is_error is False
        assert captured["filters"].document_ids == [8]
        assert captured["filters"].file_types == ["md"]

    @pytest.mark.asyncio
    async def test_mcp_invalid_filters_is_readable_tool_error(self, monkeypatch):
        from mcp.server.mcpserver.exceptions import ToolError
        import app.mcp_server as ms
        from app.mcp_server import mcp

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _Session())
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool(
                "hybrid_search", {"query": "q", "filters": {"file_types": ["exe"]}}
            )
        assert "filters 非法" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_mcp_agentic_and_report_forward_filters(self, monkeypatch):
        import app.mcp_server as ms
        from app.mcp_server import mcp

        captured = {}

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

        async def fake_scope(_ctx, _db):
            return AccessScope()

        async def fake_agentic(question, db, thread_id=None, access_scope=None, top_k=5, filters=None):
            captured["agentic"] = filters
            return {
                "answer": "a",
                "citations": [],
                "confidence_score": 0.5,
                "trace": {"iterations": 1, "chunks_retrieved": 1},
            }

        async def fake_report(topic, depth, db, access_scope=None, filters=None):
            captured["report"] = filters
            return {"answer": "# report"}

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _Session())
        monkeypatch.setattr(ms, "_caller_scope", fake_scope)
        monkeypatch.setattr("app.graph.run_agentic_query", fake_agentic)
        monkeypatch.setattr("app.graph.run_agentic_report", fake_report)

        await mcp.call_tool(
            "agentic_search",
            {"question": "q", "filters": {"document_ids": [6]}},
        )
        await mcp.call_tool(
            "generate_report",
            {"topic": "t", "filters": {"file_types": ["html"]}},
        )

        assert captured["agentic"].document_ids == [6]
        assert captured["report"].file_types == ["html"]

    @pytest.mark.asyncio
    async def test_ingestion_payload_contains_filter_attributes(self, monkeypatch):
        from app.models.chunk import Chunk
        from app.services import ingestion as ingestion_mod

        service = ingestion_mod.IngestionService()
        doc = SimpleNamespace(
            id=5,
            file_path="x.md",
            file_type="md",
            tenant_id="default",
            owner_id=1,
            status="uploaded",
            total_chunks=0,
            title="",
            filename="x.md",
        )

        class _Session:
            def __init__(self):
                self.added = []

            async def get(self, _model, _id):
                return doc

            async def execute(self, stmt):
                result = MagicMock()
                result.all.return_value = []
                return result

            def add(self, obj):
                self.added.append(obj)

            async def commit(self):
                return None

        db = _Session()
        service._parse_and_chunk = lambda *_args: (
            [],
            [
                SimpleNamespace(
                    content="alpha",
                    chunk_index=0,
                    metadata={"is_table": True},
                    token_count=10,
                )
            ],
        )
        service.embedding = SimpleNamespace(embed_texts=lambda texts: [[0.1] * 4])
        captured = {}

        async def fake_update(remove_ids, add_chunks, _db):
            captured["remove"] = remove_ids
            captured["add"] = add_chunks

        monkeypatch.setattr(ingestion_mod.retriever, "update_chunks", fake_update)

        await service.ingest_document(db, 5)

        assert captured["remove"] == []
        assert captured["add"][0]["document_id"] == 5
        assert captured["add"][0]["file_type"] == "md"
        assert captured["add"][0]["metadata"] == {"is_table": True}
        # ORM 写入路径仍然使用同一份 metadata
        assert isinstance(db.added[0], Chunk)
        assert db.added[0].metadata_ == {"is_table": True}
