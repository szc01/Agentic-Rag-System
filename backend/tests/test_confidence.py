"""F13：置信度语义统一 + 数值规范化。

修复前的问题（每条对应下面一个测试类）：
  1. ``synthesize`` 用 LLM 自报 JSON confidence，而 ``synthesize_stream`` /
     ``synthesize_report`` 用 ``CriticVerdict.confidence``（无 Critic 时 0.7）——
     同一张图因入口不同给出不同结论；
  2. ``_parse_response`` 直接 ``meta.get("confidence", 0.7)``，``_parse_verdict``
     直接把 JSON 塞进 dataclass：``"high"`` / ``1.7`` / ``-0.2`` / ``NaN`` 会污染结果，
     对外序列化时还会抛异常；
  3. ``graph._state_to_result`` 的 ``max(0.0, min(1.0, ...))`` 遇到字符串直接 TypeError。
"""
import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.agents.types import CriticVerdict, SubQuery


def _chunk(chunk_id=1, content="RAG 是检索增强生成技术", title="技术文档") -> dict:
    return {
        "chunk_id": chunk_id,
        "content": content,
        "document_title": title,
        "metadata": {},
        "scores": {"final": 0.9},
    }


def _mock_llm(content: str):
    response = MagicMock()
    response.content = content
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


def _answer_with_confidence(raw_literal: str) -> str:
    """构造「正文 + 尾部 JSON 元数据」的 LLM 输出（confidence 用原始字面量）。"""
    return (
        "答案见[1]。\n\n```json\n"
        '{"confidence": ' + raw_literal + ', "citations": [{"id": 1, '
        '"document_title": "技术文档", "section": "", "snippet": "片段"}]}\n```'
    )


# ── 1. 规范化函数本身 ────────────────────────────────


class TestNormalizeConfidence:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (0.85, 0.85),
            (1.7, 1.0),
            (-0.2, 0.0),
            ("0.42", 0.42),
            (0, 0.0),
            (1, 1.0),
        ],
    )
    def test_numeric_values_are_clamped(self, value, expected):
        from app.services.agents.synthesizer import _normalize_confidence

        assert _normalize_confidence(value, 0.7) == pytest.approx(expected)

    @pytest.mark.parametrize("value", [None, "high", "", object(), [], {}])
    def test_non_numeric_falls_back_to_default(self, value):
        from app.services.agents.synthesizer import _normalize_confidence

        assert _normalize_confidence(value, 0.7) == 0.7

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_nan_and_inf_fall_back_to_default(self, value):
        from app.services.agents.synthesizer import _normalize_confidence

        assert _normalize_confidence(value, 0.7) == 0.7


# ── 2. 同步 synthesize：Critic 优先 / 无 Critic 用规范化后的 LLM 值 ──


class TestSynthesizeConfidence:
    @pytest.mark.asyncio
    async def test_critic_confidence_wins_over_llm_self_report(self):
        """有 Critic 时忽略 LLM 自报的 0.95，取 Critic 的 0.4（三条路径同一口径）。"""
        from app.services.agents.synthesizer import synthesizer_agent

        llm = _mock_llm(_answer_with_confidence("0.95"))
        with patch.object(synthesizer_agent, "llm", llm):
            result = await synthesizer_agent.synthesize({
                "question": "RAG 是什么",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.4),
            })

        assert result["citation_valid"] is True
        assert result["confidence_score"] == pytest.approx(0.4)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "literal, expected",
        [("0.85", 0.85), ("1.7", 1.0), ("-0.2", 0.0), ('"high"', 0.7), ("NaN", 0.7)],
    )
    async def test_without_critic_uses_normalized_llm_confidence(self, literal, expected):
        from app.services.agents.synthesizer import synthesizer_agent

        llm = _mock_llm(_answer_with_confidence(literal))
        with patch.object(synthesizer_agent, "llm", llm):
            result = await synthesizer_agent.synthesize({
                "question": "RAG 是什么",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": None,
            })

        assert result["confidence_score"] == pytest.approx(expected)

    @pytest.mark.asyncio
    async def test_invalid_citation_zeroes_confidence_even_with_critic(self):
        """越界引用 → 0.0，Critic 的 0.4 也不能把它抬上去。"""
        from app.services.agents.synthesizer import synthesizer_agent

        llm = _mock_llm("答案见[9]。\n\n```json\n{\"confidence\": 0.95}\n```")
        with patch.object(synthesizer_agent, "llm", llm):
            result = await synthesizer_agent.synthesize({
                "question": "RAG 是什么",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.4),
            })

        assert result["citation_valid"] is False
        assert result["confidence_score"] == 0.0


# ── 3. Critic 自身解析 ───────────────────────────────


class TestCriticVerdictConfidence:
    @pytest.mark.parametrize(
        "literal, expected",
        [
            ('"bad"', 0.3),
            ("NaN", 0.3),
            ("2.0", 1.0),
            ("-1", 0.0),
            ("0.8", 0.8),
        ],
    )
    def test_parse_verdict_normalizes_confidence(self, literal, expected):
        from app.services.agents.critic import critic_agent

        verdict = critic_agent._parse_verdict(
            '{"sufficient": true, "confidence": ' + literal
            + ', "missing_aspects": [], "suggested_queries": [], "reasoning": "ok"}'
        )
        assert verdict.confidence == pytest.approx(expected)
        assert verdict.sufficient is True

    def test_missing_confidence_uses_default(self):
        from app.services.agents.critic import critic_agent

        verdict = critic_agent._parse_verdict('{"sufficient": true, "reasoning": "ok"}')
        assert verdict.confidence == pytest.approx(0.3)


# ── 4. 流式 / 报告：与同步同一口径，引用无效必为 0 ──────────────────


class _Chunk:
    def __init__(self, content):
        self.content = content


class TestStreamAndReportConfidence:
    @staticmethod
    async def _run_stream(state, tokens):
        from app.services.agents.synthesizer import synthesizer_agent

        async def fake_astream(_messages):
            for token in tokens:
                yield _Chunk(token)

        llm = MagicMock()
        llm.astream = fake_astream

        result = None
        with patch.object(synthesizer_agent, "llm", llm):
            async for kind, payload in synthesizer_agent.synthesize_stream(state):
                if kind == "result":
                    result = payload
        return result

    @pytest.mark.asyncio
    async def test_stream_uses_critic_confidence(self):
        result = await self._run_stream(
            {
                "question": "什么是 RAG",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.88),
            },
            ["答案[1]。"],
        )
        assert result["citation_valid"] is True
        assert result["confidence_score"] == pytest.approx(0.88)

    @pytest.mark.asyncio
    async def test_stream_without_critic_defaults_to_0_7(self):
        result = await self._run_stream(
            {"question": "什么是 RAG", "retrieved_chunks": [_chunk()]},
            ["答案[1]。"],
        )
        assert result["confidence_score"] == pytest.approx(0.7)

    @pytest.mark.asyncio
    async def test_stream_without_citation_zeroes_confidence(self):
        result = await self._run_stream(
            {
                "question": "什么是 RAG",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.9),
            },
            ["没有标注引用的答案。"],
        )
        assert result["citation_valid"] is False
        assert result["confidence_score"] == 0.0

    @pytest.mark.asyncio
    async def test_stream_normalizes_malformed_critic_confidence(self):
        """Critic 对象被塞进 "high"（例如别人手工拼 state）也不能让结果非数值。"""
        result = await self._run_stream(
            {
                "question": "什么是 RAG",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence="high"),
            },
            ["答案[1]。"],
        )
        assert result["confidence_score"] == pytest.approx(0.7)

    @pytest.mark.asyncio
    async def test_report_uses_critic_confidence(self):
        from app.services.agents.synthesizer import synthesizer_agent

        body = "## 背景\n内容[1]。\n\n## 参考文献\n[1] 《技术文档》"
        with patch.object(synthesizer_agent, "llm", _mock_llm(body)):
            result = await synthesizer_agent.synthesize_report({
                "question": "RAG 调研",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.85),
            })
        assert result["citation_valid"] is True
        assert result["confidence_score"] == pytest.approx(0.85)

    @pytest.mark.asyncio
    async def test_report_without_citation_zeroes_confidence(self):
        from app.services.agents.synthesizer import synthesizer_agent

        body = "## 背景\n没有任何引用的正文。\n\n## 参考文献\n"
        with patch.object(synthesizer_agent, "llm", _mock_llm(body)):
            result = await synthesizer_agent.synthesize_report({
                "question": "RAG 调研",
                "retrieved_chunks": [_chunk()],
                "critic_verdict": CriticVerdict(sufficient=True, confidence=0.85),
            })
        assert result["citation_valid"] is False
        assert result["confidence_score"] == 0.0


# ── 5. 对外输出兜底：非法值不抛异常，恒在 [0, 1] ─────────────────


class TestResultSerializationSafety:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (0.42, 0.42),
            (2.0, 1.0),
            (-1.0, 0.0),
            ("abc", 0.0),
            (None, 0.0),
            (float("nan"), 0.0),
            (float("inf"), 0.0),
        ],
    )
    def test_state_to_result_clamps_and_never_raises(self, value, expected):
        from app.graph import _state_to_result

        result = _state_to_result(
            {"answer": "a", "citations": [], "confidence_score": value}, latency_ms=1
        )
        assert 0.0 <= result["confidence_score"] <= 1.0
        assert result["confidence_score"] == pytest.approx(expected)

    @pytest.mark.asyncio
    async def test_stream_result_clamps_malformed_confidence(self, monkeypatch):
        """流式 result 事件同样兜底：Synthesizer 给出 NaN 也不会输出 NaN。"""
        from app import graph as G
        from app.services.agents import critic as c
        from app.services.agents import planner as p
        from app.services.agents import retrieval as r
        from app.services.agents import synthesizer as s

        async def fake_plan(question, history=None):
            return [SubQuery("子查询1")]

        async def fake_retrieve(state, db):
            return {"retrieved_chunks": [_chunk()], "current_query_index": 1}

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

        async def fake_stream(state):
            yield ("token", "答案[1]。")
            yield ("result", {
                "answer": "答案[1]。",
                "citations": [],
                "confidence_score": float("nan"),
                "citation_valid": True,
            })

        monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
        monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
        monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
        monkeypatch.setattr(s.synthesizer_agent, "synthesize_stream", fake_stream)

        events = [evt async for evt in G.run_agentic_query_stream("问题", object())]
        result = events[-1]
        assert result["type"] == "result"
        assert not math.isnan(result["confidence_score"])
        assert result["confidence_score"] == 0.0


# ── 6. 降级路径保持低分 ─────────────────────────────


class TestDegradedConfidenceStaysLow:
    @pytest.mark.asyncio
    async def test_sync_fallback_uses_low_confidence(self, monkeypatch):
        from app.services.agents.synthesizer import synthesizer_agent

        async def boom(*_args, **_kwargs):
            raise TimeoutError("llm down")

        monkeypatch.setattr(
            "app.services.agents.synthesizer.guarded_ainvoke", boom
        )
        result = await synthesizer_agent.synthesize({
            "question": "RAG 是什么",
            "retrieved_chunks": [_chunk()],
            "critic_verdict": CriticVerdict(sufficient=True, confidence=0.95),
        })
        # 降级答案走抽取式引用，仍然是「有效引用但低置信」，不会被 Critic 的 0.95 抬高
        assert result["citation_valid"] is True
        assert result["confidence_score"] == pytest.approx(0.3)

    @pytest.mark.asyncio
    async def test_no_chunk_fallback_is_zero(self):
        from app.services.agents.synthesizer import synthesizer_agent

        result = synthesizer_agent._fallback_result([])
        assert result["confidence_score"] == 0.0
        assert result["citation_valid"] is False
