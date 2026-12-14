"""F04：索引写锁、原子重建、查询改写不再污染实例级精排开关。"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from app.services.retriever import HybridRetriever


def _chunk(cid: int, content: str | None = None) -> dict:
    return {
        "chunk_id": cid,
        "content": content or f"分片{cid} 的测试内容",
        "tenant_id": "default",
        "owner_id": None,
    }


def _stub_search_pipeline(retriever: HybridRetriever, results: list):
    """把 hybrid_search 的 IO 依赖全部打桩，只留下精排开关这条逻辑。"""
    return patch.multiple(
        retriever,
        ensure_index=AsyncMock(),
        _bm25_search=MagicMock(return_value=[]),
        _vector_search=AsyncMock(return_value=[]),
        _hydrate_results=AsyncMock(return_value=results),
    )


class TestRerankOverride:
    @pytest.mark.asyncio
    async def test_rerank_override_does_not_mutate_state(self):
        """override 只影响本次调用，既不精排也不需要改 self.reranker_enabled。"""
        fake_results = [MagicMock() for _ in range(5)]

        # 实例开着精排 + 本次 override=False → 不精排，实例标记仍是 True
        r_on = HybridRetriever(reranker_enabled=True)
        rerank_on = AsyncMock(side_effect=lambda q, results, k: results[:k])
        with _stub_search_pipeline(r_on, fake_results), \
             patch.object(r_on, "_safe_rerank", rerank_on):
            await r_on.hybrid_search(
                "q", [0.1] * 4, object(), top_k=3, mode="vector", rerank_override=False
            )
        assert rerank_on.await_count == 0
        assert r_on.reranker_enabled is True

        # 实例关着精排 + 本次 override=True → 精排，实例标记仍是 False
        r_off = HybridRetriever(reranker_enabled=False)
        rerank_off = AsyncMock(side_effect=lambda q, results, k: results[:k])
        with _stub_search_pipeline(r_off, fake_results), \
             patch.object(r_off, "_safe_rerank", rerank_off):
            await r_off.hybrid_search(
                "q", [0.1] * 4, object(), top_k=3, mode="vector", rerank_override=True
            )
        assert rerank_off.await_count == 1
        assert r_off.reranker_enabled is False

    @pytest.mark.asyncio
    async def test_rewrite_does_not_flip_global_reranker_flag(self):
        """改写路径跑到一半时，另一个并发请求读到的仍应是 True。"""
        from app.services import query_enhance

        r = HybridRetriever(reranker_enabled=True)
        r.build_bm25_index([])
        entered = asyncio.Event()
        release = asyncio.Event()
        observed: dict = {}

        async def fake_rewrite(query):
            return []

        async def blocked_vector(self_, emb, db, **kwargs):
            entered.set()
            await release.wait()
            return []

        with patch.object(query_enhance.query_enhancer, "rewrite", side_effect=fake_rewrite), \
             patch.object(r, "_vector_search", blocked_vector):
            task = asyncio.create_task(
                r.hybrid_search("q", [0.1] * 4, object(), top_k=3, enhance="rewrite")
            )
            await entered.wait()
            observed["during"] = r.reranker_enabled
            release.set()
            await task

        assert observed["during"] is True
        assert r.reranker_enabled is True


class TestIndexLock:
    @pytest.mark.asyncio
    async def test_ensure_index_single_flight(self):
        """并发首查只构建一次：否则多个协程重复建索引并互相覆盖。"""
        r = HybridRetriever(reranker_enabled=False)

        async def slow_snapshot(db):
            await asyncio.sleep(0.01)
            return None

        async def slow_load(db):
            await asyncio.sleep(0.01)
            return [_chunk(1), _chunk(2)]

        load = AsyncMock(side_effect=slow_load)
        with patch.object(r, "_load_chunks_from_db", load), \
             patch("app.services.bm25_persistence.load_snapshot", side_effect=slow_snapshot), \
             patch("app.services.bm25_persistence.save_snapshot", AsyncMock(return_value=True)) as m_save:
            await asyncio.gather(r.ensure_index(object()), r.ensure_index(object()))

        assert load.await_count == 1
        assert m_save.await_count == 1
        assert r._index_built is True
        assert r._chunk_ids == {1, 2}

    @pytest.mark.asyncio
    async def test_add_chunks_serialized_by_index_lock(self):
        """两次增量写必须串行：save_snapshot 同时在跑的峰值只能是 1。"""
        r = HybridRetriever(reranker_enabled=False)
        r._index_built = True
        active = 0
        peak = 0

        async def slow_save(retriever_obj, db):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return True

        with patch("app.services.bm25_persistence.save_snapshot", side_effect=slow_save):
            await asyncio.gather(
                r.add_chunks([_chunk(1)], db=object()),
                r.add_chunks([_chunk(2)], db=object()),
            )

        assert peak == 1
        assert r._chunk_ids == {1, 2}

    @pytest.mark.asyncio
    async def test_add_chunks_without_index_does_not_deadlock(self):
        """``ensure_index`` 必须在锁外先跑：锁内再申请同一把非重入锁会自锁。"""
        r = HybridRetriever(reranker_enabled=False)

        with patch.object(r, "_load_chunks_from_db", AsyncMock(return_value=[])), \
             patch("app.services.bm25_persistence.load_snapshot", AsyncMock(return_value=None)), \
             patch("app.services.bm25_persistence.save_snapshot", AsyncMock(return_value=True)):
            await asyncio.wait_for(r.add_chunks([_chunk(11)], db=object()), timeout=2)

        assert r._index_built is True
        assert r._chunk_ids == {11}

    @pytest.mark.asyncio
    async def test_concurrent_add_and_remove_keep_index_consistent(self):
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index([_chunk(i) for i in range(1, 6)])

        with patch("app.services.bm25_persistence.save_snapshot", AsyncMock(return_value=True)):
            await asyncio.gather(
                *[r.add_chunks([_chunk(i)], db=object()) for i in range(6, 21)],
                *[r.remove_chunks([i], db=object()) for i in range(1, 6)],
            )

        assert r._chunk_ids == set(range(6, 21))


class TestRebuild:
    @pytest.mark.asyncio
    async def test_rebuild_keeps_old_index_until_new_ready(self):
        """查库期间旧索引必须仍可查：先 reset 再 await 会暴露空索引。"""
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index([
            _chunk(1, "旧索引里的 RAG 内容"),
            _chunk(2, "向量数据库存储嵌入向量"),
            _chunk(3, "LangChain 是 LLM 应用开发框架"),
        ])
        started = asyncio.Event()
        release = asyncio.Event()

        async def blocked_load(db):
            started.set()
            await release.wait()
            return [
                _chunk(7, "新索引里的 BM25 内容"),
                _chunk(8, "向量数据库存储嵌入向量"),
                _chunk(9, "LangChain 是 LLM 应用开发框架"),
            ]

        with patch.object(r, "_load_chunks_from_db", side_effect=blocked_load), \
             patch("app.services.bm25_persistence.save_snapshot", AsyncMock(return_value=True)):
            task = asyncio.create_task(r.rebuild_from_db(object()))
            await started.wait()
            hits = r._bm25_search("旧索引", 5)    # 重建阻塞中，旧索引仍然可查
            assert hits and hits[0][0] == 1
            release.set()
            chunk_count, vocab_size, saved_ok = await task

        assert (chunk_count, saved_ok) == (3, True)
        assert vocab_size > 0
        assert r._chunk_ids == {7, 8, 9}

    @pytest.mark.asyncio
    async def test_rebuild_from_db_swaps_index_and_returns_counts(self):
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index([_chunk(1), _chunk(2)])

        with patch.object(
            r, "_load_chunks_from_db",
            AsyncMock(return_value=[_chunk(7), _chunk(8), _chunk(9)]),
        ), patch(
            "app.services.bm25_persistence.save_snapshot", AsyncMock(return_value=True)
        ) as m_save:
            chunk_count, vocab_size, saved_ok = await r.rebuild_from_db(object())

        assert (chunk_count, saved_ok) == (3, True)
        assert vocab_size > 0
        assert r._chunk_ids == {7, 8, 9}
        assert 1 not in r._chunk_ids
        m_save.assert_awaited_once()

    def test_build_swaps_reference_instead_of_clearing_in_place(self):
        """构建期间旧索引仍完整可见，不存在「已清空、未填充」的空窗。"""
        r = HybridRetriever(reranker_enabled=False)
        r.build_bm25_index([_chunk(1)])
        old_ids = r._chunk_ids
        observed: list[int] = []
        original = HybridRetriever._add_chunk

        def spy(self, chunk_id, tokens, **kwargs):
            observed.append(len(r._chunk_ids))
            return original(self, chunk_id, tokens, **kwargs)

        with patch.object(HybridRetriever, "_add_chunk", spy):
            r.build_bm25_index([_chunk(2), _chunk(3)])

        assert observed == [1, 1]      # 构建过程中旧索引始终是 1 条
        assert r._chunk_ids == {2, 3}
        assert old_ids == {1}          # 旧结构只是被换下，没有被清空


class TestAdminRebuildEndpoint:
    @pytest.mark.asyncio
    async def test_admin_bm25_rebuild_uses_rebuild_from_db(self):
        from app.api import admin

        with patch.object(admin.retriever, "rebuild_from_db", AsyncMock(return_value=(3, 9, True))):
            resp = await admin.bm25_rebuild(db=AsyncMock())
        assert resp["chunk_count"] == 3
        assert resp["vocab_size"] == 9
        assert resp["status"] == "rebuilt"

        with patch.object(admin.retriever, "rebuild_from_db", AsyncMock(return_value=(3, 9, False))):
            with pytest.raises(HTTPException) as exc:
                await admin.bm25_rebuild(db=AsyncMock())
        assert exc.value.status_code == 500