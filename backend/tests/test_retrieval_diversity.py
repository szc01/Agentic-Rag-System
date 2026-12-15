"""F25：检索结果去重 / 单文档配额 / MMR 多样性。

背景：同一文档的多个片段经常占满 top-k。修复前 `hybrid_search` 直接把精排结果
截到 k，既不去重也没有文档配额，更不会在候选池里做多样性选择；reranker 关闭时
候选池只有 k 条，MMR 根本无从选择。

本文件覆盖：
- `select_diverse_results` 纯函数：去重、配额、回填、MMR、λ 边界、坏向量回退；
- `hybrid_search` 集成：reranker 开关两种情况下候选池都扩到 candidate_k；
- `RetrievalResult.embedding` 的 hydrate 与「不参与 repr/相等」约束。
"""
import math

import pytest

from app.access import AccessScope
from app.config import settings
from app.services.diversity import select_diverse_results
from app.services.retriever import HybridRetriever, RetrievalResult


def _r(chunk_id: int, doc_id=None, score: float = 0.5, embedding=None, **kwargs) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        content=kwargs.pop("content", f"分片{chunk_id}"),
        document_id=doc_id,
        final_score=score,
        embedding=list(embedding) if embedding else [],
        **kwargs,
    )


class TestSelectDiverseResults:
    def test_dedup_keeps_higher_score(self):
        candidates = [
            _r(1, 1, 0.5),
            _r(1, 1, 0.9),
            _r(2, 1, 0.8),
        ]
        out = select_diverse_results(
            candidates, 3, mmr_enabled=False, max_per_document=0
        )
        assert [c.chunk_id for c in out] == [1, 2]
        assert out[0].final_score == 0.9, "重复 chunk 必须保留分数更高的那条"

    def test_quota_limits_single_document(self):
        candidates = [
            _r(1, 10, 0.9),
            _r(2, 10, 0.8),
            _r(3, 10, 0.7),
            _r(4, 20, 0.6),
            _r(5, 20, 0.5),
        ]
        out = select_diverse_results(
            candidates, 3, mmr_enabled=False, max_per_document=2
        )
        assert [c.chunk_id for c in out] == [1, 2, 4]
        assert sum(1 for c in out if c.document_id == 10) == 2

    def test_quota_backfills_for_single_document_corpus(self):
        candidates = [_r(i, 10, 1.0 - i * 0.1) for i in range(1, 6)]
        out = select_diverse_results(
            candidates, 3, mmr_enabled=False, max_per_document=2
        )
        assert [c.chunk_id for c in out] == [1, 2, 3], "单文档语料不能被配额压成 2 条"

    def test_mmr_prefers_diverse_over_near_duplicate(self):
        # A、B 向量几乎相同；C 分数更低但方向正交
        candidates = [
            _r(1, 1, 0.90, embedding=[1.0, 0.0]),
            _r(2, 2, 0.85, embedding=[0.99, 0.01]),
            _r(3, 3, 0.60, embedding=[0.0, 1.0]),
        ]
        out = select_diverse_results(
            candidates, 2, mmr_enabled=True, mmr_lambda=0.5, max_per_document=0
        )
        assert [c.chunk_id for c in out] == [1, 3]

    def test_lambda_one_is_pure_relevance(self):
        candidates = [
            _r(1, 1, 0.90, embedding=[1.0, 0.0]),
            _r(2, 2, 0.85, embedding=[0.99, 0.01]),
            _r(3, 3, 0.60, embedding=[0.0, 1.0]),
        ]
        out = select_diverse_results(
            candidates, 2, mmr_enabled=True, mmr_lambda=1.0, max_per_document=0
        )
        assert [c.chunk_id for c in out] == [1, 2]

    def test_lambda_out_of_range_is_clamped(self):
        candidates = [
            _r(1, 1, 0.90, embedding=[1.0, 0.0]),
            _r(2, 2, 0.85, embedding=[0.99, 0.01]),
            _r(3, 3, 0.60, embedding=[0.0, 1.0]),
        ]
        high = select_diverse_results(
            candidates, 2, mmr_enabled=True, mmr_lambda=5.0, max_per_document=0
        )
        low = select_diverse_results(
            candidates, 2, mmr_enabled=True, mmr_lambda=-1.0, max_per_document=0
        )
        assert [c.chunk_id for c in high] == [1, 2], "λ>1 应按 1 处理（纯相关性）"
        assert [c.chunk_id for c in low] == [1, 3], "λ<0 应按 0 处理（纯多样性）"

    def test_bad_or_missing_embeddings_fall_back_to_relevance(self):
        candidates = [
            _r(1, 1, 0.9),                       # 无 embedding
            _r(2, 2, 0.8, embedding=[1.0]),      # 维度不一致
            _r(3, 3, 0.7, embedding=[0.0, 0.0]), # 零向量
            _r(4, 4, 0.6, embedding=[0.5, 0.5]),
        ]
        out = select_diverse_results(
            candidates, 3, mmr_enabled=True, mmr_lambda=0.0, max_per_document=0
        )
        # λ=0 时无向量的候选相似度按 0 处理，不会抛错；分数仍决定首轮顺序
        assert len(out) == 3
        assert [c.chunk_id for c in out][0] == 1

    def test_disabled_config_matches_old_order(self):
        candidates = [_r(i, i, 1.0 - i * 0.1) for i in range(1, 6)]
        out = select_diverse_results(
            candidates, 3, mmr_enabled=False, max_per_document=0
        )
        assert [c.chunk_id for c in out] == [1, 2, 3]

    def test_fields_are_preserved(self):
        item = RetrievalResult(
            chunk_id=7,
            content="正文",
            document_id=42,
            document_title="手册",
            metadata={"page_num": 3},
            chunk_index=5,
            bm25_score=0.4,
            vector_score=0.8,
            final_score=0.9,
            embedding=[0.1, 0.2],
        )
        out = select_diverse_results([item], 1, mmr_enabled=True, max_per_document=2)
        assert out == [item]
        assert out[0].metadata == {"page_num": 3}
        assert out[0].chunk_index == 5

    def test_non_positive_k_returns_empty(self):
        assert select_diverse_results([_r(1)], 0) == []
        assert select_diverse_results([], 3) == []


class TestHybridSearchDiversity:
    @staticmethod
    def _install(monkeypatch, retriever, count: int = 8, docs=None):
        docs = docs or [1, 1, 1, 1, 2, 2, 2, 2]
        calls: dict = {}

        async def ensure_index(_db):
            return None

        def bm25(_query, _top_k, access_scope=None, filters=None):
            return []

        async def vector(_embedding, top_k, _db, access_scope=None, filters=None):
            calls["vector_top_k"] = top_k
            return [(i + 1, 0.9 - i * 0.05) for i in range(count)]

        async def hydrate(ranked, _db, bm25_map=None, vector_map=None, access_scope=None):
            return [
                RetrievalResult(
                    chunk_id=cid,
                    content=f"分片{cid}",
                    document_id=docs[cid - 1],
                    final_score=score,
                    embedding=[1.0, 0.0],
                )
                for cid, score in ranked
            ]

        monkeypatch.setattr(retriever, "ensure_index", ensure_index)
        monkeypatch.setattr(retriever, "_bm25_search", bm25)
        monkeypatch.setattr(retriever, "_vector_search", vector)
        monkeypatch.setattr(retriever, "_hydrate_results", hydrate)
        return calls

    @pytest.mark.asyncio
    async def test_reranker_off_still_expands_pool_and_applies_quota(self, monkeypatch):
        monkeypatch.setattr(settings, "mmr_enabled", True)
        monkeypatch.setattr(settings, "max_chunks_per_document", 2)
        r = HybridRetriever(reranker_enabled=False)
        calls = self._install(monkeypatch, r, count=8)

        out = await r.hybrid_search(
            "q", [1.0, 0.0], None, top_k=3, mode="vector", access_scope=AccessScope()
        )

        assert calls["vector_top_k"] == 40, "候选池必须取到 max(k, rerank_candidates)*2"
        assert [x.chunk_id for x in out] == [1, 2, 5]
        assert sum(1 for x in out if x.document_id == 1) == 2

    @pytest.mark.asyncio
    async def test_reranker_path_keeps_pool_then_selects_k(self, monkeypatch):
        monkeypatch.setattr(settings, "mmr_enabled", True)
        monkeypatch.setattr(settings, "max_chunks_per_document", 2)
        r = HybridRetriever(reranker_enabled=True)
        self._install(monkeypatch, r, count=8)
        seen: dict = {}

        async def fake_rerank(query, candidates, k):
            seen["k"] = k
            seen["n"] = len(candidates)
            return candidates

        monkeypatch.setattr(r, "_safe_rerank", fake_rerank)

        out = await r.hybrid_search(
            "q", [1.0, 0.0], None, top_k=3, mode="vector", access_scope=AccessScope()
        )

        assert seen == {"k": 20, "n": 8}, "精排必须返回候选池而不是直接截到 k"
        assert len(out) == 3
        assert sum(1 for x in out if x.document_id == 1) == 2

    @pytest.mark.asyncio
    async def test_both_switches_off_matches_old_path(self, monkeypatch):
        monkeypatch.setattr(settings, "mmr_enabled", False)
        monkeypatch.setattr(settings, "max_chunks_per_document", 0)
        r = HybridRetriever(reranker_enabled=False)
        calls = self._install(monkeypatch, r, count=8)

        out = await r.hybrid_search(
            "q", [1.0, 0.0], None, top_k=3, mode="vector", access_scope=AccessScope()
        )

        assert calls["vector_top_k"] == 6, "两个开关都关时不应扩大候选池"
        assert [x.chunk_id for x in out] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_apply_diversity_false_keeps_raw_order(self, monkeypatch):
        """R8-1：显式关闭时不得去重/配额/MMR 重排。"""
        monkeypatch.setattr(settings, "mmr_enabled", True)
        monkeypatch.setattr(settings, "max_chunks_per_document", 2)
        r = HybridRetriever(reranker_enabled=False)
        calls = self._install(monkeypatch, r, count=8)

        out = await r.hybrid_search(
            "q",
            [1.0, 0.0],
            None,
            top_k=5,
            mode="vector",
            access_scope=AccessScope(),
            apply_diversity=False,
        )

        assert calls["vector_top_k"] == 10
        assert [x.chunk_id for x in out] == [1, 2, 3, 4, 5], "关闭多样性必须保留原始排名"


class TestRewritePathDiversity:
    @pytest.mark.asyncio
    async def test_subqueries_keep_raw_order_and_select_runs_once(self, monkeypatch):
        """R8-1：子查询各自不做多样性，RRF 拿到原始顺序，合并后只选一次。"""
        monkeypatch.setattr(settings, "mmr_enabled", True)
        monkeypatch.setattr(settings, "max_chunks_per_document", 2)
        r = HybridRetriever(reranker_enabled=False)
        TestHybridSearchDiversity._install(monkeypatch, r, count=8)

        from app.services import embedding as embedding_module
        from app.services.query_enhance import query_enhancer

        async def fake_rewrite(_query):
            return ["变体A"]

        class _FakeEmbedding:
            def embed_query(self, _text):
                return [1.0, 0.0]

        monkeypatch.setattr(query_enhancer, "rewrite", fake_rewrite)
        monkeypatch.setattr(embedding_module, "embedding_service", _FakeEmbedding())

        import app.services.retriever as retriever_module

        select_calls: list[tuple[int, list[int]]] = []
        real_select = retriever_module.select_diverse_results

        def spy_select(candidates, k, **kwargs):
            select_calls.append((k, [x.chunk_id for x in candidates]))
            return real_select(candidates, k, **kwargs)

        monkeypatch.setattr(retriever_module, "select_diverse_results", spy_select)

        merge_inputs: list[list[list[int]]] = []
        real_merge = r._rrf_merge_results

        def spy_merge(result_lists, top_k):
            merge_inputs.append([[x.chunk_id for x in rows] for rows in result_lists])
            return real_merge(result_lists, top_k)

        monkeypatch.setattr(r, "_rrf_merge_results", spy_merge)

        diversity_flags: list = []
        original_hybrid = HybridRetriever.hybrid_search

        async def spy_hybrid(self, *args, **kwargs):
            diversity_flags.append(kwargs.get("apply_diversity", "missing"))
            return await original_hybrid(self, *args, **kwargs)

        monkeypatch.setattr(HybridRetriever, "hybrid_search", spy_hybrid)

        out = await r._search_with_rewrite(
            "原问题",
            [1.0, 0.0],
            None,
            3,
            "vector",
            access_scope=AccessScope(),
        )

        assert diversity_flags == [False, False], "原始 query 与变体都必须关闭子查询多样性"
        assert merge_inputs == [[[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8]]], (
            "RRF 必须收到子查询原始排名，不能被 MMR/配额重排"
        )
        assert len(select_calls) == 1, "rewrite 路径只能有一次最终多样性选择"
        assert select_calls[0][0] == 3
        assert [x.chunk_id for x in out] == [1, 2, 5]


class TestRetrievalResultEmbedding:
    def test_embedding_is_hidden_from_repr_and_equality(self):
        with_vec = RetrievalResult(chunk_id=1, embedding=[1.0, 2.0])
        without = RetrievalResult(chunk_id=1)
        assert with_vec == without
        assert "embedding" not in repr(with_vec)

    @pytest.mark.asyncio
    async def test_hydrate_results_fills_embedding(self):
        from app.services.retriever import retriever as ret

        class _ChunkRow:
            id = 7
            content = "内容"
            document_id = 42
            metadata_ = {}
            chunk_index = 5
            embedding = [0.1, 0.2]

        class _Result:
            def all(self):
                return [(_ChunkRow(), "产品手册", "manual.pdf")]

        class _Db:
            async def execute(self, _stmt):
                return _Result()

        results = await ret._hydrate_results([(7, 0.9)], _Db(), {}, {})

        assert results[0].embedding == [0.1, 0.2]

    def test_coerce_embedding_handles_none_and_bad_values(self):
        assert HybridRetriever._coerce_embedding(None) == []
        assert HybridRetriever._coerce_embedding([1, 2.5]) == [1.0, 2.5]
        assert HybridRetriever._coerce_embedding(["x"]) == []
        assert HybridRetriever._coerce_embedding([math.nan]) == []
