"""F24：rewrite 与 HyDE 的组合语义 + 查询增强分派。

修复前：`hybrid_search` 只要 rewrite 开启就直接走 `_search_with_rewrite`，
HyDE 被完全忽略；组合开关下「原文向量检索」拿不到假设文档向量。
"""
import pytest

from app.access import AccessScope
from app.services.retriever import HybridRetriever, RetrievalResult


class FakeEmbedding:
    def __init__(self):
        self.texts: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return [float(len(text))]


async def _search_calls(monkeypatch, retriever):
    """把 retriever.hybrid_search 换成记录器，返回调用列表。"""
    calls: list[dict] = []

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
                "embedding": list(query_embedding),
                "top_k": top_k,
                "enhance": enhance,
                "rerank_override": rerank_override,
                "apply_diversity": apply_diversity,
            }
        )
        return []

    monkeypatch.setattr(retriever, "hybrid_search", fake_search)
    return calls


def _patch_enhancer(monkeypatch, rewrite, hyde):
    import app.services.query_enhance as qe

    monkeypatch.setattr(qe.query_enhancer, "rewrite", rewrite)
    monkeypatch.setattr(qe.query_enhancer, "hyde", hyde)


def _patch_embedding(monkeypatch):
    import app.services.embedding as emb_mod

    fake = FakeEmbedding()
    monkeypatch.setattr(emb_mod, "embedding_service", fake)
    return fake


class TestRewriteHydeCompose:
    @pytest.mark.asyncio
    async def test_both_enabled_uses_hyde_for_original_and_variant_embeddings(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        calls = await _search_calls(monkeypatch, r)
        _patch_enhancer(
            monkeypatch,
            rewrite=_async_return(["变体A", "变体B"]),
            hyde=_async_return("假设文档"),
        )
        emb = _patch_embedding(monkeypatch)

        out = await r._search_with_rewrite(
            "原始问题", [1.0], None, k=2, mode="hybrid",
            reranker_enabled=False, use_hyde=True,
        )

        assert out == []
        # HyDE 只调用一次，且只影响原文这一路的向量
        assert emb.texts == ["假设文档", "变体A", "变体B"]
        assert calls[0]["query"] == "原始问题"
        assert calls[0]["embedding"] == [4.0]  # len("假设文档")
        assert calls[1]["query"] == "变体A"
        assert calls[1]["embedding"] == [3.0]
        assert calls[2]["query"] == "变体B"
        assert all(c["enhance"] == "none" for c in calls)
        assert all(c["rerank_override"] is False for c in calls)

    @pytest.mark.asyncio
    async def test_hyde_empty_falls_back_to_original_embedding(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        calls = await _search_calls(monkeypatch, r)
        _patch_enhancer(
            monkeypatch,
            rewrite=_async_return(["变体A"]),
            hyde=_async_return(""),
        )
        emb = _patch_embedding(monkeypatch)

        await r._search_with_rewrite(
            "原始问题", [7.0], None, k=1, mode="hybrid",
            reranker_enabled=False, use_hyde=True,
        )

        assert calls[0]["embedding"] == [7.0], "HyDE 返回空必须回退原始 query 向量"
        assert emb.texts == ["变体A"], "空 HyDE 不应触发向量化"

    @pytest.mark.asyncio
    async def test_hyde_exception_falls_back_to_original_embedding(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        calls = await _search_calls(monkeypatch, r)

        async def boom(_query):
            raise RuntimeError("hyde model down")

        _patch_enhancer(monkeypatch, rewrite=_async_return([]), hyde=boom)
        _patch_embedding(monkeypatch)

        await r._search_with_rewrite(
            "原始问题", [8.0], None, k=1, mode="hybrid",
            reranker_enabled=False, use_hyde=True,
        )

        assert calls[0]["embedding"] == [8.0]
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_empty_variants_still_use_hyde(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        calls = await _search_calls(monkeypatch, r)
        _patch_enhancer(
            monkeypatch,
            rewrite=_async_return([]),
            hyde=_async_return("假设文档"),
        )
        _patch_embedding(monkeypatch)

        await r._search_with_rewrite(
            "原始问题", [1.0], None, k=1, mode="hybrid",
            reranker_enabled=False, use_hyde=True,
        )

        assert len(calls) == 1
        assert calls[0]["embedding"] == [4.0]

    @pytest.mark.asyncio
    async def test_merged_results_are_deduplicated_and_rescored(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        _patch_enhancer(
            monkeypatch,
            rewrite=_async_return(["变体A"]),
            hyde=_async_return("假设文档"),
        )
        _patch_embedding(monkeypatch)

        async def fake_search(query, query_embedding, db, top_k=None, **kwargs):
            if query == "原始问题":
                return [
                    RetrievalResult(chunk_id=1, content="一", final_score=0.9),
                    RetrievalResult(chunk_id=2, content="二", final_score=0.5),
                ]
            return [
                RetrievalResult(chunk_id=1, content="一", final_score=0.8),
                RetrievalResult(chunk_id=3, content="三", final_score=0.4),
            ]

        monkeypatch.setattr(r, "hybrid_search", fake_search)

        out = await r._search_with_rewrite(
            "原始问题", [1.0], None, k=3, mode="hybrid",
            reranker_enabled=False, use_hyde=True,
        )

        assert [x.chunk_id for x in out] == [1, 2, 3]
        assert out[0].final_score == 1.0  # 两路第一 → 归一化 1.0
        assert all(0.0 < x.final_score <= 1.0 for x in out)


class TestEnhanceDispatch:
    @pytest.mark.asyncio
    async def test_auto_both_enabled_passes_hyde_flag(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        r.query_rewrite_enabled = True
        r.hyde_enabled = True
        captured: list[dict] = []

        async def fake_rewrite_search(*args, **kwargs):
            captured.append(kwargs)
            return []

        monkeypatch.setattr(r, "_search_with_rewrite", fake_rewrite_search)

        out = await r.hybrid_search(
            "q", [1.0], None, top_k=1, enhance="auto", access_scope=AccessScope()
        )

        assert out == []
        assert captured[0]["use_hyde"] is True
        # 不得改写实例字段（F05 并发安全）
        assert r.query_rewrite_enabled is True
        assert r.hyde_enabled is True

    @pytest.mark.asyncio
    async def test_explicit_rewrite_disables_hyde(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)
        captured: list[dict] = []

        async def fake_rewrite_search(*args, **kwargs):
            captured.append(kwargs)
            return []

        monkeypatch.setattr(r, "_search_with_rewrite", fake_rewrite_search)

        await r.hybrid_search(
            "q", [1.0], None, top_k=1, enhance="rewrite", access_scope=AccessScope()
        )

        assert captured[0]["use_hyde"] is False

    @pytest.mark.asyncio
    async def test_explicit_hyde_uses_hypothetical_embedding(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)

        async def never_rewrite(*_args, **_kwargs):
            raise AssertionError("enhance=hyde 不应触发 rewrite 分支")

        monkeypatch.setattr(r, "_search_with_rewrite", never_rewrite)
        monkeypatch.setattr(r, "_hyde_embedding", _async_return([9.9]))

        monkeypatch.setattr(r, "ensure_index", _async_return(None))
        monkeypatch.setattr(r, "_bm25_search", lambda *a, **k: [])

        seen: list[list[float]] = []

        async def fake_vector(embedding, top_k, db, access_scope=None, filters=None):
            seen.append(list(embedding))
            return []

        monkeypatch.setattr(r, "_vector_search", fake_vector)

        async def fake_hydrate(*args, **kwargs):
            return []

        monkeypatch.setattr(r, "_hydrate_results", fake_hydrate)

        await r.hybrid_search(
            "q", [1.0], None, top_k=1, enhance="hyde", access_scope=AccessScope()
        )

        assert seen == [[9.9]]

    @pytest.mark.asyncio
    async def test_explicit_none_skips_both(self, monkeypatch):
        r = HybridRetriever(reranker_enabled=False)

        async def boom(*_args, **_kwargs):
            raise AssertionError("enhance=none 不应触发增强")

        monkeypatch.setattr(r, "_search_with_rewrite", boom)
        monkeypatch.setattr(r, "_hyde_embedding", boom)

        monkeypatch.setattr(r, "ensure_index", _async_return(None))
        monkeypatch.setattr(r, "_bm25_search", lambda *a, **k: [])
        monkeypatch.setattr(r, "_vector_search", _async_return([]))

        async def fake_hydrate(*args, **kwargs):
            return []

        monkeypatch.setattr(r, "_hydrate_results", fake_hydrate)

        out = await r.hybrid_search(
            "q", [1.0], None, top_k=1, enhance="none", access_scope=AccessScope()
        )
        assert out == []


def _async_return(value):
    async def inner(*_args, **_kwargs):
        return value

    return inner
