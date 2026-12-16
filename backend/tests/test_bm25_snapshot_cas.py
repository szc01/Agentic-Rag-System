"""F16：BM25 快照「合并写入 + revision CAS」。

修复前的两个断点：
  1. 入库替换旧版本时先 ``remove_chunks`` 再 ``add_chunks``，两次都在索引锁内
     全量序列化 JSONB 并写库 → 同一份文档变更两次 O(索引规模) 写放大；
  2. ``save_snapshot`` 直接覆盖单行快照，没有版本比较，后写者会静默覆盖新快照。

本文件的用例按「revision 语义 → CAS 行为 → 合并写入 → 重建路径」四组组织。
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.bm25_persistence import (
    SCHEMA_VERSION,
    BM25Snapshot,
    apply_snapshot,
    load_snapshot,
    save_snapshot,
)
from app.services.retriever import HybridRetriever


# ── 测试替身 ─────────────────────────────────────


class _SnapshotSession:
    """只服务单行快照读写的最小会话替身。"""

    def __init__(self, row=None):
        self.row = row
        self.statements: list = []
        self.added: list = []
        self.commits = 0
        self.rollbacks = 0

    async def execute(self, stmt):
        self.statements.append(stmt)
        result = MagicMock()
        result.scalar_one_or_none.return_value = self.row
        return result

    def add(self, obj):
        self.added.append(obj)
        obj.chunk_count = 0
        obj.total_tokens = 0
        obj.state = None
        self.row = obj  # 插入后同一次会话能查到

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


def _row(revision=0, *, marker="old"):
    """构造一行快照；``marker`` 用来验证"内容有没有被改写"。"""
    return SimpleNamespace(
        singleton_id="singleton",
        state={
            "version": SCHEMA_VERSION,
            "revision": revision,
            "marker": marker,
        },
        chunk_count=0,
        total_tokens=0,
        schema_version=SCHEMA_VERSION,
    )


def _retriever_with(chunks=(("深度学习", 1),)):
    """构造一个已建索引的 retriever（不走 ensure_index，直接塞 chunk）。"""
    r = HybridRetriever()
    for text, chunk_id in chunks:
        r._add_chunk(chunk_id, r._tokenize(text), tenant_id="tenant-a", owner_id=7)
    r._index_built = True
    return r


class _IdentityMapSession:
    """模拟 SQLAlchemy 的 identity map：查询命中缓存时返回旧对象。

    真实语义：同一个 session 之前已把快照行加载进 identity map（典型路径
    ``update_chunks → ensure_index → load_snapshot``），后续
    ``select(...).with_for_update()`` 虽然发出了 FOR UPDATE，但返回的仍是缓存
    对象、属性不会自动刷新；只有带 ``populate_existing=True`` 才会用数据库最新
    值覆盖缓存。R6-1 的回归就靠这个替身钉住。
    """

    def __init__(self, cached_row, db_row):
        self.cached_row = cached_row
        self.db_row = db_row
        self.statements: list = []
        self.commits = 0
        self.rollbacks = 0

    @staticmethod
    def _options(stmt) -> dict:
        getter = getattr(stmt, "get_execution_options", None)
        if getter is not None:
            return dict(getter() or {})
        return dict(getattr(stmt, "_execution_options", {}) or {})

    async def execute(self, stmt):
        self.statements.append(stmt)
        reuse_cache = not self._options(stmt).get("populate_existing")
        row = self.cached_row if reuse_cache else self.db_row
        result = MagicMock()
        result.scalar_one_or_none.return_value = row
        return result

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


# ── 1. revision 语义 ─────────────────────────────


class TestSnapshotRevision:
    @pytest.mark.asyncio
    async def test_first_save_sets_revision_one(self):
        r = _retriever_with()
        session = _SnapshotSession(_row(revision=0))

        assert await save_snapshot(r, session) is True
        assert session.row.state["revision"] == 1
        assert r._snapshot_revision == 1, "提交成功后内存基线必须推进"

    @pytest.mark.asyncio
    async def test_second_save_increments_to_two(self):
        r = _retriever_with()
        row = _row(revision=0)
        session = _SnapshotSession(row)

        assert await save_snapshot(r, session) is True
        assert row.state["revision"] == 1

        # 第二次保存：DB revision=1 与内存基线 1 一致 → 递增到 2
        assert await save_snapshot(r, session) is True
        assert row.state["revision"] == 2
        assert r._snapshot_revision == 2
        assert session.commits == 2

    @pytest.mark.asyncio
    async def test_insert_new_row_starts_at_one(self):
        r = _retriever_with()
        session = _SnapshotSession(None)

        assert await save_snapshot(r, session) is True
        assert len(session.added) == 1
        assert session.added[0].state["revision"] == 1

    @pytest.mark.asyncio
    async def test_load_snapshot_reads_revision(self):
        row = _row(revision=7)
        row.state.update({
            "postings": {}, "chunk_freqs": {}, "doc_lengths": {},
            "doc_freq": {}, "chunk_ids": [], "total_tokens": 0,
        })
        db = AsyncMock()
        calls = {"n": 0}

        async def execute(_stmt):
            calls["n"] += 1
            result = MagicMock()
            if calls["n"] == 1:
                result.scalar_one_or_none.return_value = row
            else:
                result.scalar_one.return_value = 0
            return result

        db.execute = execute

        snap = await load_snapshot(db)
        assert snap is not None
        assert snap.revision == 7

    @pytest.mark.asyncio
    async def test_legacy_snapshot_without_revision_loads_as_zero(self):
        """旧快照（升级前写入，没有 revision 字段）必须按 0 加载，不能报错。"""
        row = _row(revision=3)
        del row.state["revision"]
        row.state.update({
            "postings": {}, "chunk_freqs": {}, "doc_lengths": {},
            "doc_freq": {}, "chunk_ids": [], "total_tokens": 0,
        })
        db = AsyncMock()
        calls = {"n": 0}

        async def execute(_stmt):
            calls["n"] += 1
            result = MagicMock()
            if calls["n"] == 1:
                result.scalar_one_or_none.return_value = row
            else:
                result.scalar_one.return_value = 0
            return result

        db.execute = execute

        snap = await load_snapshot(db)
        assert snap is not None and snap.revision == 0

    def test_apply_snapshot_sets_revision_baseline(self):
        r = HybridRetriever()
        snap = BM25Snapshot(
            postings={}, chunk_freqs={}, doc_lengths={}, doc_freq={},
            chunk_ids=[], total_tokens=0, revision=5,
        )
        apply_snapshot(r, snap)
        assert r._snapshot_revision == 5
        assert r._index_built is True

    def test_apply_snapshot_defaults_missing_revision_to_zero(self):
        r = HybridRetriever()
        r._snapshot_revision = 9
        snap = BM25Snapshot(
            postings={}, chunk_freqs={}, doc_lengths={}, doc_freq={},
            chunk_ids=[], total_tokens=0,
        )
        apply_snapshot(r, snap)
        assert r._snapshot_revision == 0


# ── 2. CAS 行为 ─────────────────────────────────


class TestSnapshotCas:
    @pytest.mark.asyncio
    async def test_conflict_does_not_overwrite(self, caplog):
        r = _retriever_with()
        r._snapshot_revision = 1
        row = _row(revision=2, marker="newer-writer")
        session = _SnapshotSession(row)

        assert await save_snapshot(r, session) is False
        assert row.state["marker"] == "newer-writer", "冲突时绝不能覆盖别人的快照"
        assert row.state["revision"] == 2
        assert session.commits == 0
        assert session.rollbacks >= 1, "要结束只读事务，否则会话保持失效"
        assert r._snapshot_revision == 1, "冲突时基线不应该被推进"
        assert "CAS 冲突" in caplog.text

    @pytest.mark.asyncio
    async def test_conflict_is_not_an_exception(self):
        """持久化失败/冲突都不能阻断入库业务：只返回 False。"""
        r = _retriever_with()
        r._snapshot_revision = 1
        session = _SnapshotSession(_row(revision=5))
        assert await save_snapshot(r, session) is False

    @pytest.mark.asyncio
    async def test_force_overwrites_and_increments_from_db_value(self):
        r = _retriever_with()
        r._snapshot_revision = 1          # 内存基线落后
        row = _row(revision=4)
        session = _SnapshotSession(row)

        assert await save_snapshot(r, session, force=True) is True
        assert row.state["revision"] == 5, "force 应以 DB 当前 revision 为基准 +1"
        assert r._snapshot_revision == 5
        assert session.commits == 1

    @pytest.mark.asyncio
    async def test_missing_row_with_positive_baseline_is_conflict(self):
        """基线说快照存在、行却没了：不能凭空插一行把 revision 重置成 1。"""
        r = _retriever_with()
        r._snapshot_revision = 3
        session = _SnapshotSession(None)

        assert await save_snapshot(r, session) is False
        assert session.added == []
        assert session.commits == 0
        assert session.rollbacks >= 1

    @pytest.mark.asyncio
    async def test_missing_row_with_force_inserts(self):
        r = _retriever_with()
        r._snapshot_revision = 3
        session = _SnapshotSession(None)

        assert await save_snapshot(r, session, force=True) is True
        assert session.added[0].state["revision"] == 1

    @pytest.mark.asyncio
    async def test_query_takes_row_lock(self):
        """CAS 必须建立在行锁上，否则两个写入者可能都读到旧 revision。"""
        from sqlalchemy.dialects import postgresql

        r = _retriever_with()
        session = _SnapshotSession(_row(revision=0))
        await save_snapshot(r, session)

        sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
        assert "FOR UPDATE" in sql.upper()

    @pytest.mark.asyncio
    async def test_rollback_failure_does_not_turn_false_into_exception(self):
        r = _retriever_with()
        r._snapshot_revision = 1
        session = _SnapshotSession(_row(revision=9))

        async def boom():
            raise RuntimeError("rollback exploded")

        session.rollback = boom
        assert await save_snapshot(r, session) is False

    @pytest.mark.asyncio
    async def test_conflict_detected_through_identity_map_cache(self):
        """R6-1：同一 session 已缓存旧行时，CAS 必须读到锁内的最新 revision。

        探针配置：identity map 里缓存的是 rev=1，数据库实际已是 rev=2。
        查询若不带 populate_existing，读到的仍是缓存对象 rev=1 → 误判一致 →
        把别人的新快照覆盖掉。
        """
        cached = _row(revision=1, marker="cached-row")
        fresh = _row(revision=2, marker="newer-writer")
        session = _IdentityMapSession(cached_row=cached, db_row=fresh)

        r = _retriever_with()
        r._snapshot_revision = 1

        assert await save_snapshot(r, session) is False
        assert session.commits == 0
        assert session.rollbacks >= 1
        assert cached.state["marker"] == "cached-row", "缓存对象不应被拿来当写入目标"
        assert fresh.state["revision"] == 2
        assert fresh.state["marker"] == "newer-writer", "冲突时绝不能覆盖别人的快照"
        assert r._snapshot_revision == 1

    @pytest.mark.asyncio
    async def test_force_reads_fresh_revision_through_identity_map(self):
        """force 也要基于数据库最新 revision 递增，不能用缓存旧值。"""
        cached = _row(revision=1)
        fresh = _row(revision=4)
        session = _IdentityMapSession(cached_row=cached, db_row=fresh)

        r = _retriever_with()
        r._snapshot_revision = 1

        assert await save_snapshot(r, session, force=True) is True
        assert fresh.state["revision"] == 5, "force 应以 DB 最新 revision 为基准 +1"
        assert cached.state["revision"] == 1
        assert r._snapshot_revision == 5
        assert session.commits == 1

    @pytest.mark.asyncio
    async def test_matching_revision_through_identity_map_still_writes(self):
        """缓存与 DB 一致时不能因为刷新而误判冲突。"""
        cached = _row(revision=3)
        fresh = _row(revision=3)
        session = _IdentityMapSession(cached_row=cached, db_row=fresh)

        r = _retriever_with()
        r._snapshot_revision = 3

        assert await save_snapshot(r, session) is True
        assert fresh.state["revision"] == 4
        assert session.commits == 1
        assert session.rollbacks == 0

    @pytest.mark.asyncio
    async def test_row_lock_query_requests_populate_existing(self):
        """行锁查询必须同时要求 populate_existing，否则锁内读的是缓存值。"""
        from sqlalchemy.dialects import postgresql

        session = _IdentityMapSession(cached_row=_row(revision=1), db_row=_row(revision=1))
        r = _retriever_with()
        r._snapshot_revision = 1
        await save_snapshot(r, session)

        stmt = session.statements[0]
        assert session._options(stmt).get("populate_existing") is True
        sql = str(stmt.compile(dialect=postgresql.dialect())).upper()
        assert "FOR UPDATE" in sql


# ── 3. 合并写入（update_chunks）──────────────────────


def _chunk(text, chunk_id, tenant="tenant-a", owner=7):
    return {
        "chunk_id": chunk_id, "content": text,
        "tenant_id": tenant, "owner_id": owner,
    }


class TestMergedUpdate:
    @pytest.mark.asyncio
    async def test_update_chunks_saves_exactly_once(self):
        """旧行为 remove + add 会 await save_snapshot 两次，合并后只能一次。"""
        r = _retriever_with([("旧文档内容", 1), ("公共词", 2)])
        with patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ) as m_save:
            await r.update_chunks([1], [_chunk("新文档内容", 3)], db=object())

        assert m_save.await_count == 1, f"写放大未消除：save 被调用 {m_save.await_count} 次"

    @pytest.mark.asyncio
    async def test_update_chunks_contrasts_with_separate_calls(self):
        """同一组增删若仍走两次独立调用，会留下两次保存（证明这条测试有牙）。"""
        r = _retriever_with([("旧文档内容", 1)])
        with patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ) as m_save:
            await r.remove_chunks([1], db=object())
            await r.add_chunks([_chunk("新文档内容", 3)], db=object())

        assert m_save.await_count == 2

    @pytest.mark.asyncio
    async def test_update_chunks_uses_default_force(self):
        r = _retriever_with([("旧文档内容", 1)])
        with patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ) as m_save:
            await r.update_chunks([1], [_chunk("新文档内容", 3)], db=object())

        assert m_save.await_args.kwargs.get("force", False) is False

    @pytest.mark.asyncio
    async def test_update_chunks_applies_scope_and_content(self):
        r = _retriever_with([("旧文档内容", 1)])
        with patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ):
            await r.update_chunks(
                [1], [_chunk("向量检索", 3, tenant="tenant-b", owner=9)], db=object()
            )

        assert 1 not in r._chunk_ids
        assert r._chunk_scopes[3] == ("tenant-b", 9)
        assert r._chunk_scopes.get(1) is None

    @pytest.mark.asyncio
    async def test_no_effective_change_does_not_save(self):
        r = _retriever_with([("旧文档内容", 1)])
        with patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ) as m_save:
            # 1 不存在、3 已索引 → 索引没有变化
            await r.update_chunks([999], [_chunk("旧文档内容", 1)], db=object())

        assert m_save.await_count == 0

    @pytest.mark.asyncio
    async def test_add_and_remove_keep_single_save_behaviour(self):
        """默认行为不变：两个方法各自仍只触发一次保存（既有调用方依赖）。"""
        r = _retriever_with([("旧文档内容", 1)])
        with patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ) as m_save:
            await r.add_chunks([_chunk("新内容", 5)], db=object())
            assert m_save.await_count == 1
            await r.remove_chunks([5], db=object())
            assert m_save.await_count == 2

    @pytest.mark.asyncio
    async def test_concurrent_updates_are_serialized(self):
        """update_chunks 与 add/remove 共用一把锁：并发时同时在跑的 save 峰值只能是 1。"""
        r = _retriever_with()
        state = {"inflight": 0, "peak": 0}

        async def slow_save(*_args, **_kwargs):
            state["inflight"] += 1
            state["peak"] = max(state["peak"], state["inflight"])
            await asyncio.sleep(0.01)
            state["inflight"] -= 1
            return True

        with patch("app.services.bm25_persistence.save_snapshot", side_effect=slow_save):
            await asyncio.gather(
                r.update_chunks([], [_chunk("甲", 11)], db=object()),
                r.update_chunks([], [_chunk("乙", 12)], db=object()),
                r.add_chunks([_chunk("丙", 13)], db=object()),
            )

        assert state["peak"] == 1
        assert {11, 12, 13} <= r._chunk_ids

    @pytest.mark.asyncio
    async def test_update_chunks_without_index_does_not_deadlock(self):
        """首次 cold start 直接在锁内 ensure_index 会自锁死，这里守住"锁外先构建"。"""
        r = HybridRetriever()
        with patch(
            "app.services.bm25_persistence.load_snapshot",
            AsyncMock(return_value=None),
        ), patch(
            "app.services.bm25_persistence.save_snapshot",
            AsyncMock(return_value=True),
        ), patch.object(
            r, "_load_chunks_from_db", AsyncMock(return_value=[])
        ):
            await asyncio.wait_for(
                r.update_chunks([], [_chunk("首查", 21)], db=object()), timeout=2
            )
        assert 21 in r._chunk_ids


# ── 4. 重建路径必须 force ────────────────────────────


class TestRebuildUsesForce:
    @pytest.mark.asyncio
    async def test_rebuild_from_db_uses_force(self):
        r = HybridRetriever()
        with patch.object(r, "_load_chunks_from_db", AsyncMock(return_value=[])), \
             patch("app.services.bm25_persistence.save_snapshot",
                   AsyncMock(return_value=True)) as m_save:
            await r.rebuild_from_db(db=object())

        assert m_save.await_args.kwargs.get("force") is True

    @pytest.mark.asyncio
    async def test_ensure_index_fallback_uses_force(self):
        r = HybridRetriever()
        with patch("app.services.bm25_persistence.load_snapshot", AsyncMock(return_value=None)), \
             patch.object(r, "_load_chunks_from_db", AsyncMock(return_value=[])), \
             patch("app.services.bm25_persistence.save_snapshot",
                   AsyncMock(return_value=True)) as m_save:
            await r.ensure_index(db=object())

        assert m_save.await_args.kwargs.get("force") is True

    @pytest.mark.asyncio
    async def test_ensure_index_snapshot_hit_does_not_save(self):
        snap = BM25Snapshot(
            postings={}, chunk_freqs={}, doc_lengths={}, doc_freq={},
            chunk_ids=[], total_tokens=0, revision=2,
        )
        r = HybridRetriever()
        with patch("app.services.bm25_persistence.load_snapshot", AsyncMock(return_value=snap)), \
             patch("app.services.bm25_persistence.save_snapshot",
                   AsyncMock(return_value=True)) as m_save:
            await r.ensure_index(db=object())

        assert m_save.await_count == 0
        assert r._snapshot_revision == 2


# ── 5. 入库管线真的走合并写入 ─────────────────────────


class _IngestionDb:
    def __init__(self, doc, existing_ids):
        self.doc = doc
        self.existing_ids = list(existing_ids)
        self.added: list = []
        self.commits = 0
        self._next_id = 100

    async def get(self, _model, _pk):
        return self.doc

    async def execute(self, _stmt):
        result = MagicMock()
        result.all.return_value = [(cid,) for cid in self.existing_ids]
        result.scalar_one.return_value = len(self.existing_ids)
        return result

    def add(self, obj):
        obj.id = self._next_id
        self._next_id += 1
        self.added.append(obj)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        return None


class _RetrieverSpy:
    def __init__(self):
        self.calls: list = []

    async def update_chunks(self, remove_ids, add_chunks, db):
        self.calls.append(("update", list(remove_ids), [c["chunk_id"] for c in add_chunks]))

    async def remove_chunks(self, ids, db):
        self.calls.append(("remove", list(ids)))

    async def add_chunks(self, chunks, db):
        self.calls.append(("add", [c["chunk_id"] for c in chunks]))


class TestIngestionUsesMergedUpdate:
    @pytest.mark.asyncio
    async def test_replace_document_calls_update_chunks_once(self, monkeypatch):
        from app.services import ingestion as ingestion_mod

        doc = SimpleNamespace(
            id=1, filename="a.md", file_path="a.md", status="queued",
            total_chunks=0, title=None, tenant_id="tenant-a", owner_id=7,
        )
        db = _IngestionDb(doc, existing_ids=[7, 8])
        spy = _RetrieverSpy()
        monkeypatch.setattr(ingestion_mod, "retriever", spy)
        monkeypatch.setattr(
            ingestion_mod.ingestion_service,
            "_parse_and_chunk",
            lambda *_args, **_kwargs: (
                [],
                [
                    SimpleNamespace(content="新正文一", chunk_index=0, metadata={}, token_count=4),
                    SimpleNamespace(content="新正文二", chunk_index=1, metadata={}, token_count=4),
                ],
            ),
        )
        monkeypatch.setattr(
            ingestion_mod.ingestion_service.embedding, "embed_texts",
            lambda texts: [[0.1] * 8 for _ in texts],
        )

        await ingestion_mod.ingestion_service.ingest_document(db, 1)

        assert [c[0] for c in spy.calls] == ["update"], (
            f"入库应只调用一次合并写入，实际：{spy.calls}"
        )
        assert spy.calls[0][1] == [7, 8], "旧分片 id 要传进 remove 侧"
        assert spy.calls[0][2] == [100, 101], "新分片 id 要传进 add 侧"

    @pytest.mark.asyncio
    async def test_empty_chunks_path_raises_without_touching_index(self, monkeypatch):
        """F23：空分片不再「ready + remove」，而是 EmptyDocumentError（doc → error）。

        旧版本分片必须原样保留（索引与 DB 都不动），让用户仍能检索到上一版内容。
        """
        from app.services import ingestion as ingestion_mod
        from app.services.parser import EmptyDocumentError

        doc = SimpleNamespace(
            id=2, filename="b.md", file_path="b.md", status="queued",
            total_chunks=3, title=None, tenant_id="tenant-a", owner_id=7,
        )
        db = _IngestionDb(doc, existing_ids=[9])
        spy = _RetrieverSpy()
        monkeypatch.setattr(ingestion_mod, "retriever", spy)
        monkeypatch.setattr(
            ingestion_mod.ingestion_service,
            "_parse_and_chunk",
            lambda *_args, **_kwargs: ([], []),
        )

        with pytest.raises(EmptyDocumentError):
            await ingestion_mod.ingestion_service.ingest_document(db, 2)

        assert doc.status == "error"
        assert spy.calls == [], "解析失败不能删旧分片（旧版本仍需可用）"
