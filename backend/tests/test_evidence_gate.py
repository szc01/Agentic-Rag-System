"""F21：证据不足门限与统一拒答。

修复前的问题：
  1. 只要 hybrid_search 返回了 chunks，Synthesizer 就调 LLM——哪怕相关度极低；
  2. Critic.confidence_threshold 从未参与判断；
  3. 单轮路径用 max(final_score) 当置信度，而 final 是 RRF 归一化分
     （top 结果天然接近 1.0），根本区分不出「相关」与「恰好检索到」；
  4. 零结果与低相关度的拒答文案、置信度、citation_valid 口径不统一。

判定优先级见 app/services/evidence.py：零 chunks 一律不足 → rerank 优先 →
vector 次之 → 只有 final/bm25 时跳过分数门限。
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.retriever import RetrievalResult


# ── 替身 ──────────────────────────────────────────────────


def _chunk(rerank=0.01, vector=0.2, **extra) -> dict:
    """一条「检索到了但明显不相关」的 chunk。"""
    item = {
        "chunk_id": 1,
        "content": "与问题无关的一段内容",
        "document_title": "噪声文档",
        "metadata": {},
        "scores": {"bm25": 2.0, "vector": vector, "rerank": rerank, "final": 0.9},
    }
    item.update(extra)
    return item


class _ExplodingLLM:
    """证据不足时任何 LLM 调用都应立刻失败（用来钉住「不调 LLM」）。"""

    def __init__(self):
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs):
        self.calls += 1
        raise AssertionError("证据不足时不应调用 LLM（ainvoke）")

    async def astream(self, *_args, **_kwargs):
        self.calls += 1
        raise AssertionError("证据不足时不应调用 LLM（astream）")
        yield  # pragma: no cover


class _FakeDb:
    def __init__(self):
        self.add = MagicMock()
        self.commit = AsyncMock()


class _FakeEmbedding:
    def embed_query(self, _q):
        return [0.1] * 4


class _FakeRetriever:
    def __init__(self, results):
        self.results = results

    async def hybrid_search(self, *_args, **_kwargs):
        return self.results


# ── 1. 判定函数边界 ───────────────────────────────────────


class TestEvaluateEvidence:
    def test_no_chunks_is_insufficient_even_when_gate_disabled(self):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence([], enabled=False)
        assert decision.sufficient is False
        assert decision.reason == "no_chunks"

    @pytest.mark.parametrize(
        "score, expected",
        [(0.50, True), (0.11, True), (0.10, True), (0.09, False), (0.001, False)],
    )
    def test_rerank_threshold_boundary(self, score, expected):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [_chunk(rerank=score)],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert decision.sufficient is expected
        assert decision.score_kind == "rerank"
        assert decision.score == pytest.approx(score)

    def test_rerank_zero_falls_back_to_vector_high(self):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [_chunk(rerank=0.0, vector=0.75)],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert decision.sufficient is True
        assert decision.score_kind == "vector"
        assert decision.score == pytest.approx(0.75)

    def test_rerank_zero_falls_back_to_vector_low(self):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [_chunk(rerank=0.0, vector=0.10)],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert decision.sufficient is False
        assert decision.reason == "low_vector"

    @pytest.mark.parametrize(
        "score, expected", [(0.30, True), (0.29, False), (0.90, True)]
    )
    def test_vector_threshold_boundary(self, score, expected):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [{"chunk_id": 1, "scores": {"vector": score, "final": 0.9}}],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert decision.sufficient is expected
        assert decision.score_kind == "vector"

    def test_max_rerank_wins_across_chunks(self):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [_chunk(rerank=0.01), _chunk(rerank=0.02, chunk_id=2)],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert decision.sufficient is False
        assert decision.score == pytest.approx(0.02)

    def test_final_only_skips_score_gate(self):
        """只有 RRF final / bm25 的构造数据（既有测试、离线评测）不受影响。"""
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [{"chunk_id": 1, "scores": {"bm25": 3.2, "final": 0.95}}],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert decision.sufficient is True
        assert decision.reason == "no_absolute_score"

    def test_disabled_gate_passes_low_score_but_still_rejects_empty(self):
        from app.services.evidence import evaluate_evidence

        low = evaluate_evidence(
            [_chunk(rerank=0.001)], enabled=False,
            min_rerank_score=0.10, min_vector_score=0.30,
        )
        assert low.sufficient is True
        assert low.reason == "gate_disabled"

        empty = evaluate_evidence([], enabled=False)
        assert empty.sufficient is False

    def test_nan_and_missing_scores_are_ignored(self):
        from app.services.evidence import evaluate_evidence

        decision = evaluate_evidence(
            [{"chunk_id": 1, "scores": {"rerank": float("nan"), "vector": None}}],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        # 没有可用绝对信号 → 跳过分数门限
        assert decision.sufficient is True
        assert decision.reason == "no_absolute_score"

    def test_retrieval_result_objects_are_supported(self):
        from app.services.evidence import evaluate_evidence

        high = evaluate_evidence(
            [RetrievalResult(chunk_id=1, rerank_score=0.8, vector_score=0.9)],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert high.sufficient is True and high.score_kind == "rerank"

        low = evaluate_evidence(
            [RetrievalResult(chunk_id=1, rerank_score=0.01, vector_score=0.2)],
            enabled=True,
            min_rerank_score=0.10,
            min_vector_score=0.30,
        )
        assert low.sufficient is False and low.reason == "low_rerank"

    def test_settings_defaults_are_used_when_not_injected(self):
        from app.services.evidence import evaluate_evidence

        # 默认配置：rerank 0.10 / vector 0.30
        decision = evaluate_evidence([_chunk(rerank=0.05)])
        assert decision.sufficient is False
        assert decision.threshold == pytest.approx(0.10)


# ── 2. Synthesizer 三个出口：拒绝时不调 LLM ────────────────


class TestSynthesizerGate:
    @pytest.mark.asyncio
    async def test_sync_synthesize_refuses_without_calling_llm(self):
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        llm = _ExplodingLLM()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            result = await synthesizer_agent.synthesize({
                "question": "无关问题",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": None,
            })

        assert llm.calls == 0
        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert result["citations"] == []
        assert result["confidence_score"] == 0.0
        assert result["citation_valid"] is False

    @pytest.mark.asyncio
    async def test_stream_synthesize_emits_refusal_token_and_result(self):
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        llm = _ExplodingLLM()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            events = [
                (kind, payload)
                async for kind, payload in synthesizer_agent.synthesize_stream({
                    "question": "无关问题",
                    "retrieved_chunks": [_chunk()],
                    "critic_verdict": None,
                })
            ]

        assert llm.calls == 0
        tokens = [payload for kind, payload in events if kind == "token"]
        assert tokens == [INSUFFICIENT_EVIDENCE_ANSWER]
        result = events[-1][1]
        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert result["citations"] == []
        assert result["confidence_score"] == 0.0
        assert result["citation_valid"] is False

    @pytest.mark.asyncio
    async def test_report_synthesize_refuses_without_calling_llm(self):
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        llm = _ExplodingLLM()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            result = await synthesizer_agent.synthesize_report({
                "question": "无关主题",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": None,
            })

        assert llm.calls == 0
        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert result["citation_valid"] is False

    @pytest.mark.asyncio
    async def test_degraded_path_also_refuses_low_score_chunks(self):
        """LLM 已失败（降级路径）时，低相关度片段也不该被抽成答案。"""
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        result = synthesizer_agent._fallback_result([_chunk()])
        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert result["citations"] == []

    @pytest.mark.asyncio
    async def test_final_only_chunks_still_reach_llm(self):
        """兼容：只有 scores.final 的既有构造数据不受门限影响。"""
        from app.services.agents.synthesizer import synthesizer_agent

        response = MagicMock()
        response.content = "答案见[1]。\n\n```json\n{\"confidence\": 0.8}\n```"
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=response)

        chunk = _chunk()
        chunk.pop("scores")
        chunk["scores"] = {"final": 0.9}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(synthesizer_agent, "llm", llm)
            result = await synthesizer_agent.synthesize({
                "question": "问题",
                "retrieved_chunks": [chunk],
                "critic_verdict": None,
            })

        assert llm.ainvoke.await_count == 1
        assert result["citation_valid"] is True


# ── 3. 单轮检索 ───────────────────────────────────────────


class TestSingleRoundGate:
    @pytest.mark.asyncio
    async def test_low_score_single_round_refuses(self, monkeypatch):
        from app.api import search as search_mod
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        low = RetrievalResult(
            chunk_id=1,
            content="无关内容",
            document_title="噪声文档",
            metadata={},
            rerank_score=0.01,
            vector_score=0.2,
            final_score=0.9,
        )
        monkeypatch.setattr(search_mod, "embedding_service", _FakeEmbedding())
        monkeypatch.setattr(search_mod, "retriever", _FakeRetriever([low]))

        result = await search_mod._single_round_search("无关问题", 5, object())

        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert result["citations"] == []
        assert result["confidence_score"] == 0.0
        assert result["citation_valid"] is False
        assert result["trace"]["chunks_retrieved"] == 1

    @pytest.mark.asyncio
    async def test_high_score_single_round_returns_answer(self, monkeypatch):
        from app.api import search as search_mod

        high = RetrievalResult(
            chunk_id=1,
            content="相关内容",
            document_id=1,
            document_title="技术文档",
            metadata={"section": "1.1"},
            chunk_index=0,
            rerank_score=0.9,
            vector_score=0.8,
            final_score=0.9,
        )
        monkeypatch.setattr(search_mod, "embedding_service", _FakeEmbedding())
        monkeypatch.setattr(search_mod, "retriever", _FakeRetriever([high]))

        result = await search_mod._single_round_search("相关问题", 5, object())

        assert "相关内容" in result["answer"]
        assert result["citation_valid"] is True
        assert len(result["citations"]) == 1


# ── 4. SSE 集成：token 与 done.answer 都是拒答文本 ──────────


class TestSseStreamGate:
    @pytest.mark.asyncio
    async def test_stream_search_emits_refusal_token_and_done_answer(self, monkeypatch):
        from app.api.search import _stream_search
        from app.services.agents import critic as c
        from app.services.agents import planner as p
        from app.services.agents import retrieval as r
        from app.services.agents import synthesizer as s
        from app.services.agents.types import CriticVerdict, SubQuery
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        async def fake_plan(question, history=None):
            return [SubQuery(query="子查询1")]

        async def fake_retrieve(state, db):
            return {"retrieved_chunks": [_chunk()], "current_query_index": 1}

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.8)}

        llm = _ExplodingLLM()
        monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
        monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
        monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
        monkeypatch.setattr(s.synthesizer_agent, "llm", llm)

        db = _FakeDb()
        events = [
            (event, data)
            async for event, data in _stream_search("无关问题", 5, True, db)
        ]

        assert llm.calls == 0
        tokens = [json.loads(data) for event, data in events if event == "token"]
        assert tokens == [INSUFFICIENT_EVIDENCE_ANSWER]
        assert [json.loads(data) for event, data in events if event == "citations"] == [[]]
        done = json.loads(events[-1][1])
        assert done["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert done["confidence_score"] == 0.0
        assert done["citation_valid"] is False
        # 拒答也要落库，便于看板统计
        assert db.add.call_count == 1


# ── 5. 配置与文档同步 ─────────────────────────────────────


class TestConfigAndDocs:
    def test_config_defaults(self):
        from app.config import Settings

        settings = Settings()
        assert settings.evidence_gate_enabled is True
        assert settings.evidence_min_rerank_score == pytest.approx(0.10)
        assert settings.evidence_min_vector_score == pytest.approx(0.30)

    def test_env_example_documents_gate(self):
        from pathlib import Path

        env = (Path(__file__).resolve().parents[2] / ".env.example").read_text(
            encoding="utf-8"
        )
        assert "EVIDENCE_GATE_ENABLED=true" in env
        assert "EVIDENCE_MIN_RERANK_SCORE=0.10" in env
        assert "EVIDENCE_MIN_VECTOR_SCORE=0.30" in env

    def test_refusal_constant_differs_from_no_citation(self):
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER, NO_CITATION_ANSWER

        assert INSUFFICIENT_EVIDENCE_ANSWER != NO_CITATION_ANSWER
