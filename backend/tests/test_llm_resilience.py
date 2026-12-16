"""F09：LLM 超时 / 有限重试 / 进程内熔断 / 可观测降级。

审查重点（对应清单「我会按此复核」）：
  - 降级真的能避免 500 / 半截答案，且不掩盖 CitationValidationError 与编程错误；
  - 流式「首 token 前可降级、首 token 后必须报错」的边界有测试证明；
  - 熔断器在用例间隔离（conftest autouse 复位），不会因顺序误触发；
  - 指标 label 低基数（role / reason 各只有固定取值）。

所有用例都不发网络请求：要么直接检查模型对象字段，要么把 agent.llm 换成 mock。
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import settings
from app.services.llm import (
    CircuitBreaker,
    LLMCircuitOpenError,
    build_chat_model,
    classify_failure,
    guarded_ainvoke,
    guarded_astream,
    llm_circuit_breaker,
    record_llm_fallback,
)
from app.services.agents.types import CriticVerdict


# ── 工具 ────────────────────────────────────────

def _counter(role: str, reason: str) -> float:
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(
        "rag_llm_fallbacks_total", {"role": role, "reason": reason}
    ) or 0.0


class _Chunk:
    """模拟 ChatOpenAI.astream 产出的 chunk。"""

    def __init__(self, content):
        self.content = content


def _mock_llm(content: str = "ok"):
    resp = MagicMock()
    resp.content = content
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=resp)
    return llm


class _FakeClock:
    """可注入时间源：避免测试 sleep 真实 30 秒冷却。"""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ── 1. 模型构造：按角色设置超时 + 重试来自 settings ──

class TestBuildChatModel:
    def test_role_timeouts_and_retries_from_settings(self, monkeypatch):
        monkeypatch.setattr(settings, "llm_timeout_seconds", 11.0)
        monkeypatch.setattr(settings, "llm_synthesizer_timeout_seconds", 61.0)
        monkeypatch.setattr(settings, "llm_enhancer_timeout_seconds", 7.5)
        monkeypatch.setattr(settings, "llm_max_retries", 3)

        planner = build_chat_model("planner", temperature=0.0, max_tokens=1024)
        critic = build_chat_model("critic", temperature=0.0, max_tokens=1024)
        synth = build_chat_model("synthesizer", temperature=0.2, max_tokens=4096,
                                 stream_usage=True)
        enhancer = build_chat_model("enhancer", temperature=0.0, max_tokens=512)

        # 按已安装的 langchain-openai（1.6.2）实际字段名断言：request_timeout / max_retries
        assert planner.request_timeout == 11.0
        assert critic.request_timeout == 11.0
        assert synth.request_timeout == 61.0
        assert enhancer.request_timeout == 7.5
        for m in (planner, critic, synth, enhancer):
            assert m.max_retries == 3

    def test_timeout_and_retries_reach_openai_client(self):
        """不能只看包装字段：底层 openai 客户端必须真的带上超时与重试。"""
        m = build_chat_model("planner", temperature=0.0, max_tokens=16)
        assert m.root_client.timeout == m.request_timeout
        assert m.root_client.max_retries == settings.llm_max_retries

    def test_agent_params_are_preserved(self):
        synth = build_chat_model("synthesizer", temperature=0.2, max_tokens=4096,
                                 stream_usage=True)
        assert synth.temperature == 0.2
        assert synth.max_tokens == 4096
        assert synth.stream_usage is True
        assert synth.model_name == settings.llm_model

    def test_unknown_role_is_rejected(self):
        with pytest.raises(ValueError):
            build_chat_model("nobody")

    def test_model_base_url_and_api_key_can_be_overridden(self):
        """文档写的是「显式传入可覆盖」，实现必须真的允许覆盖（R4-3）。"""
        m = build_chat_model(
            "planner",
            model="other-model",
            base_url="http://127.0.0.1:9/v1",
            api_key="sk-override-test",
        )
        assert m.model_name == "other-model"
        assert m.openai_api_key.get_secret_value() == "sk-override-test"
        assert str(m.openai_api_base).startswith("http://127.0.0.1:9")
        # 覆盖不影响超时/重试的补齐
        assert m.request_timeout == settings.llm_timeout_seconds
        assert m.max_retries == settings.llm_max_retries


# ── 2. 熔断器 ───────────────────────────────────

class TestCircuitBreaker:
    def test_opens_after_threshold_and_short_circuits(self):
        clock = _FakeClock()
        cb = CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0,
                            time_source=clock)
        assert cb.is_open is False
        for _ in range(2):
            cb.record_failure()
        assert cb.is_open is False          # 还没到阈值
        cb.record_failure()
        assert cb.is_open is True           # 连续 3 次失败 → 打开
        with pytest.raises(LLMCircuitOpenError):
            cb.before_call("planner")

    def test_cooldown_allows_probe_and_success_closes(self):
        clock = _FakeClock()
        cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0,
                            time_source=clock)
        cb.record_failure()
        cb.record_failure()
        assert cb.is_open is True

        clock.advance(29.0)
        assert cb.is_open is True           # 冷却未满仍短路
        with pytest.raises(LLMCircuitOpenError):
            cb.before_call()

        clock.advance(2.0)                  # 冷却期满 → 允许探测（半开）
        assert cb.is_open is False
        cb.before_call()                    # 不再抛错
        cb.record_success()
        assert cb.consecutive_failures == 0
        assert cb.is_open is False

    def test_probe_failure_reopens_and_resets_cooldown(self):
        clock = _FakeClock()
        cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0,
                            time_source=clock)
        cb.record_failure()
        cb.record_failure()
        clock.advance(31.0)
        assert cb.is_open is False          # 放行探测

        cb.record_failure()                 # 探测失败 → 继续打开并重置计时
        assert cb.is_open is True
        clock.advance(29.0)
        assert cb.is_open is True           # 冷却从探测失败那刻重新算
        clock.advance(2.0)
        assert cb.is_open is False

    def test_success_resets_consecutive_counter(self):
        cb = CircuitBreaker(failure_threshold=3, cooldown_seconds=10.0,
                            time_source=_FakeClock())
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        assert cb.consecutive_failures == 0
        cb.record_failure()
        assert cb.is_open is False          # 计数已清零，不会因为历史失败打开

    def test_reset_closes_immediately(self):
        cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=999.0,
                            time_source=_FakeClock())
        cb.record_failure()
        assert cb.is_open is True
        cb.reset()
        assert cb.is_open is False
        assert cb.consecutive_failures == 0
        cb.before_call()                    # 不抛错

    def test_thresholds_come_from_settings_at_call_time(self, monkeypatch):
        monkeypatch.setattr(settings, "llm_circuit_failure_threshold", 2)
        monkeypatch.setattr(settings, "llm_circuit_cooldown_seconds", 5.0)
        clock = _FakeClock()
        cb = CircuitBreaker(time_source=clock)
        cb.record_failure()
        assert cb.is_open is False
        cb.record_failure()
        assert cb.is_open is True
        clock.advance(5.0)
        assert cb.is_open is False


# ── 3. 调用封装 ─────────────────────────────────

class TestGuardedWrappers:
    @pytest.mark.asyncio
    async def test_ainvoke_records_success_and_failure(self):
        cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=60.0,
                            time_source=_FakeClock())
        llm = _mock_llm("hi")
        out = await guarded_ainvoke(llm, ["m"], role="planner", breaker=cb)
        assert out.content == "hi"
        assert cb.consecutive_failures == 0

        llm.ainvoke = AsyncMock(side_effect=TimeoutError("boom"))
        with pytest.raises(TimeoutError):
            await guarded_ainvoke(llm, ["m"], role="planner", breaker=cb)
        assert cb.consecutive_failures == 1

    @pytest.mark.asyncio
    async def test_ainvoke_does_not_swallow_and_does_not_count_cancelled(self):
        cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=60.0,
                            time_source=_FakeClock())
        llm = MagicMock()
        llm.ainvoke = AsyncMock(side_effect=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await guarded_ainvoke(llm, ["m"], role="planner", breaker=cb)
        assert cb.consecutive_failures == 0   # 取消不是 LLM 故障
        assert cb.is_open is False

    @pytest.mark.asyncio
    async def test_stream_success_only_when_iteration_completes(self):
        cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=60.0,
                            time_source=_FakeClock())

        async def good(messages):
            for t in ["a", "b"]:
                yield _Chunk(t)

        llm = MagicMock()
        llm.astream = good
        got = [c.content async for c in guarded_astream(llm, ["m"], role="synthesizer",
                                                         breaker=cb)]
        assert got == ["a", "b"]
        assert cb.consecutive_failures == 0

        async def bad(messages):
            yield _Chunk("a")
            raise ConnectionError("上游断了")

        llm.astream = bad
        with pytest.raises(ConnectionError):
            async for _ in guarded_astream(llm, ["m"], role="synthesizer", breaker=cb):
                pass
        assert cb.consecutive_failures == 1   # 中途异常记一次失败

    @pytest.mark.asyncio
    async def test_stream_open_circuit_never_touches_underlying_llm(self):
        cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=60.0,
                            time_source=_FakeClock())
        cb.record_failure()

        called = {"n": 0}

        async def astream(messages):
            called["n"] += 1
            yield _Chunk("x")

        llm = MagicMock()
        llm.astream = astream

        with pytest.raises(LLMCircuitOpenError):
            async for _ in guarded_astream(llm, ["m"], role="synthesizer", breaker=cb):
                pass
        assert called["n"] == 0


class TestReasonClassification:
    def test_reasons_are_low_cardinality(self):
        assert classify_failure(LLMCircuitOpenError("x")) == "circuit_open"
        assert classify_failure(TimeoutError("x")) == "timeout"
        assert classify_failure(asyncio.TimeoutError()) == "timeout"
        assert classify_failure(ConnectionError("x")) == "error"

    def test_record_llm_fallback_increments_counter(self):
        before = _counter("planner", "timeout")
        assert record_llm_fallback("planner", TimeoutError("x")) == "timeout"
        assert _counter("planner", "timeout") == before + 1


# ── 4. Planner 降级 ─────────────────────────────

class TestPlannerDegradation:
    @pytest.mark.asyncio
    async def test_timeout_falls_back_to_single_original_query(self):
        from app.services.agents.planner import planner_agent

        before = _counter("planner", "timeout")
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        with patch.object(planner_agent, "llm", mock_llm):
            result = await planner_agent.plan("原始问题？")

        assert len(result) == 1
        assert result[0].query == "原始问题？"
        assert result[0].rationale == "Planner 降级：LLM 不可用"
        assert _counter("planner", "timeout") == before + 1

    @pytest.mark.asyncio
    async def test_generic_error_falls_back_and_counts_error(self):
        from app.services.agents.planner import planner_agent

        before = _counter("planner", "error")
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=ConnectionError("上游 502"))

        with patch.object(planner_agent, "llm", mock_llm):
            result = await planner_agent.plan("问题")

        assert result[0].query == "问题"
        assert _counter("planner", "error") == before + 1

    @pytest.mark.asyncio
    async def test_open_circuit_degrades_without_calling_llm(self):
        from app.services.agents.planner import planner_agent

        llm_circuit_breaker.record_failure()
        llm_circuit_breaker.record_failure()
        llm_circuit_breaker.record_failure()
        llm_circuit_breaker.record_failure()
        llm_circuit_breaker.record_failure()
        assert llm_circuit_breaker.is_open is True

        before = _counter("planner", "circuit_open")
        mock_llm = _mock_llm('[{"query": "不该被调用", "rationale": "x"}]')

        with patch.object(planner_agent, "llm", mock_llm):
            result = await planner_agent.plan("原始问题？")

        mock_llm.ainvoke.assert_not_awaited()
        assert result[0].query == "原始问题？"
        assert _counter("planner", "circuit_open") == before + 1

    @pytest.mark.asyncio
    async def test_bad_json_fallback_is_preserved(self):
        """原有「坏 JSON 回退」不能被降级逻辑吃掉。"""
        from app.services.agents.planner import planner_agent

        with patch.object(planner_agent, "llm", _mock_llm("这不是 JSON")):
            result = await planner_agent.plan("复杂问题？")
        assert len(result) == 1
        assert result[0].query == "复杂问题？"


# ── 5. Critic 降级 ──────────────────────────────

class TestCriticDegradation:
    @pytest.mark.asyncio
    async def test_timeout_returns_low_confidence_skip_verdict(self):
        from app.services.agents.critic import critic_agent

        before = _counter("critic", "timeout")
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        state = {
            "question": "RAG 是什么",
            "retrieved_chunks": [{"content": "片段", "document_title": "d"}],
            "iterations": 0,
        }
        with patch.object(critic_agent, "llm", mock_llm):
            result = await critic_agent.critique(state)

        verdict = result["critic_verdict"]
        assert verdict.sufficient is True            # 本轮不再补查
        assert verdict.confidence == 0.3             # 不是「高置信充分」
        assert verdict.suggested_queries == []
        assert verdict.missing_aspects == []
        assert "降级" in verdict.reasoning
        assert _counter("critic", "timeout") == before + 1

    @pytest.mark.asyncio
    async def test_open_circuit_degrades_without_calling_llm(self):
        from app.services.agents.critic import critic_agent

        for _ in range(settings.llm_circuit_failure_threshold):
            llm_circuit_breaker.record_failure()

        mock_llm = _mock_llm('{"sufficient": false, "confidence": 0.1}')
        state = {"question": "q", "retrieved_chunks": [], "iterations": 0}
        with patch.object(critic_agent, "llm", mock_llm):
            result = await critic_agent.critique(state)

        mock_llm.ainvoke.assert_not_awaited()
        assert result["critic_verdict"].confidence == 0.3


# ── 6. Synthesizer 同步降级 ─────────────────────

def _chunk(i: int) -> dict:
    return {
        "chunk_id": i,
        "content": f"片段内容{i}",
        "document_title": f"文档{i}",
        "metadata": {},
        "scores": {"final": 0.9},
    }


class TestSynthesizerDegradation:
    @pytest.mark.asyncio
    async def test_sync_fallback_with_chunks_has_valid_citation(self):
        from app.services.agents.synthesizer import synthesizer_agent

        before = _counter("synthesizer", "timeout")
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        state = {
            "question": "RAG 是什么？",
            "retrieved_chunks": [_chunk(1), _chunk(2)],
            "critic_verdict": None,
        }
        with patch.object(synthesizer_agent, "llm", mock_llm):
            result = await synthesizer_agent.synthesize(state)

        assert result["citation_valid"] is True
        assert "[1]" in result["answer"]
        assert result["confidence_score"] == 0.3
        assert len(result["citations"]) >= 1
        assert _counter("synthesizer", "timeout") == before + 1

    @pytest.mark.asyncio
    async def test_sync_fallback_without_chunks_is_refusal(self):
        """F21：零检索结果由证据门限直接拒答，不再走到 LLM 失败后的降级分支。"""
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import INSUFFICIENT_EVIDENCE_ANSWER

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=ConnectionError("断了"))

        state = {"question": "q", "retrieved_chunks": [], "critic_verdict": None}
        with patch.object(synthesizer_agent, "llm", mock_llm):
            result = await synthesizer_agent.synthesize(state)

        assert result["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
        assert result["citation_valid"] is False
        assert result["confidence_score"] == 0.0
        # 门限在调用 LLM 之前生效：mock 的 ConnectionError 不应被触发
        mock_llm.ainvoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_report_fallback_is_minimal_markdown_with_citations(self):
        from app.services.agents.synthesizer import synthesizer_agent

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        state = {
            "question": "RAG 报告",
            "retrieved_chunks": [_chunk(1), _chunk(2)],
            "critic_verdict": CriticVerdict(sufficient=True, confidence=0.8),
        }
        with patch.object(synthesizer_agent, "llm", mock_llm):
            result = await synthesizer_agent.synthesize_report(state)

        assert "## 背景" in result["answer"]
        assert "## 参考文献" in result["answer"]
        assert result["citation_valid"] is True
        assert result["confidence_score"] == 0.3

    @pytest.mark.asyncio
    async def test_fallback_strips_markers_from_source_content(self):
        """片段原文里自带 [9] 不能把降级答案打成越界引用。"""
        from app.services.agents.synthesizer import synthesizer_agent

        chunk = _chunk(1)
        chunk["content"] = "原文里有个 [9] 标记"
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        state = {"question": "q", "retrieved_chunks": [chunk], "critic_verdict": None}
        with patch.object(synthesizer_agent, "llm", mock_llm):
            result = await synthesizer_agent.synthesize(state)

        assert result["citation_valid"] is True
        assert "[9]" not in result["answer"]

    @pytest.mark.asyncio
    async def test_fallback_strips_markers_from_document_title(self):
        """R4-2：标题里的 [99] 同样会被引用校验当成越界标记，必须一起剥掉。"""
        from app.services.agents.synthesizer import synthesizer_agent

        chunk = _chunk(1)
        chunk["document_title"] = "文档[99]"
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        state = {"question": "q", "retrieved_chunks": [chunk], "critic_verdict": None}
        with patch.object(synthesizer_agent, "llm", mock_llm):
            result = await synthesizer_agent.synthesize(state)

        assert result["citation_valid"] is True
        assert result["confidence_score"] == 0.3
        assert "[99]" not in result["answer"]

    @pytest.mark.asyncio
    async def test_report_fallback_strips_markers_from_title_and_topic(self):
        from app.services.agents.synthesizer import synthesizer_agent

        chunk = _chunk(1)
        chunk["document_title"] = "文档[99]"
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=TimeoutError("超时"))

        state = {
            "question": "主题[77]",
            "retrieved_chunks": [chunk],
            "critic_verdict": None,
        }
        with patch.object(synthesizer_agent, "llm", mock_llm):
            result = await synthesizer_agent.synthesize_report(state)

        assert result["citation_valid"] is True
        assert result["confidence_score"] == 0.3
        assert "[99]" not in result["answer"]
        assert "[77]" not in result["answer"]

    @pytest.mark.asyncio
    async def test_cancelled_error_is_not_degraded(self):
        from app.services.agents.synthesizer import synthesizer_agent

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=asyncio.CancelledError())

        state = {"question": "q", "retrieved_chunks": [_chunk(1)], "critic_verdict": None}
        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(asyncio.CancelledError):
                await synthesizer_agent.synthesize(state)


# ── 7. Synthesizer 流式降级边界 ────────────────

class TestSynthesizerStreamDegradation:
    @staticmethod
    def _state(chunk_count: int = 1) -> dict:
        return {
            "question": "什么是 RAG",
            "retrieved_chunks": [_chunk(i + 1) for i in range(chunk_count)],
            "critic_verdict": CriticVerdict(sufficient=True, confidence=0.88),
        }

    @pytest.mark.asyncio
    async def test_failure_before_first_token_degrades_with_valid_result(self):
        from app.services.agents.synthesizer import synthesizer_agent

        async def failing_astream(messages):
            raise TimeoutError("拉流就失败")
            yield _Chunk("永远不会到这里")  # pragma: no cover

        mock_llm = MagicMock()
        mock_llm.astream = failing_astream

        tokens: list[str] = []
        result = None
        with patch.object(synthesizer_agent, "llm", mock_llm):
            async for kind, payload in synthesizer_agent.synthesize_stream(self._state(2)):
                if kind == "token":
                    tokens.append(payload)
                else:
                    result = payload

        assert result is not None, "首 token 前失败必须给出正常 result 事件"
        assert result["citation_valid"] is True
        assert result["confidence_score"] == 0.3
        assert "".join(tokens) == result["answer"]
        assert "[1]" in result["answer"]

    @pytest.mark.asyncio
    async def test_failure_after_first_token_propagates(self):
        """已推出 token 后失败：必须抛，不能悄悄发 done 把半截答案覆盖成成功。"""
        from app.services.agents.synthesizer import synthesizer_agent

        async def failing_astream(messages):
            yield _Chunk("前半句")
            raise ConnectionError("中途断了")

        mock_llm = MagicMock()
        mock_llm.astream = failing_astream

        tokens: list[str] = []
        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(ConnectionError):
                async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                    if kind == "token":
                        tokens.append(payload)

        assert tokens == ["前半句"]      # 只推出过已校验的那一个 token

    @pytest.mark.asyncio
    async def test_citation_validation_error_is_not_treated_as_llm_failure(self):
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import CitationValidationError

        async def bad_marker_astream(messages):
            for t in ["答案", "[", "9", "]"]:
                yield _Chunk(t)

        mock_llm = MagicMock()
        mock_llm.astream = bad_marker_astream

        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(CitationValidationError):
                async for _ in synthesizer_agent.synthesize_stream(self._state(2)):
                    pass

        # 不能因为降级逻辑而把越界当成 LLM 故障记账
        assert llm_circuit_breaker.consecutive_failures == 0

    @pytest.mark.asyncio
    async def test_open_circuit_degrades_before_any_token(self):
        from app.services.agents.synthesizer import synthesizer_agent

        for _ in range(settings.llm_circuit_failure_threshold):
            llm_circuit_breaker.record_failure()

        called = {"n": 0}

        async def astream(messages):
            called["n"] += 1
            yield _Chunk("不该被调用")

        mock_llm = MagicMock()
        mock_llm.astream = astream

        result = None
        with patch.object(synthesizer_agent, "llm", mock_llm):
            async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                if kind == "result":
                    result = payload

        assert called["n"] == 0
        assert result is not None and result["citation_valid"] is True

    @pytest.mark.asyncio
    async def test_normal_stream_still_works(self):
        """正常流不能被熔断封装改坏。"""
        from app.services.agents.synthesizer import synthesizer_agent

        async def good_astream(messages):
            for t in ["RAG", " 是检索增强生成[1]。"]:
                yield _Chunk(t)

        mock_llm = MagicMock()
        mock_llm.astream = good_astream

        tokens: list[str] = []
        result = None
        with patch.object(synthesizer_agent, "llm", mock_llm):
            async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                if kind == "token":
                    tokens.append(payload)
                else:
                    result = payload

        assert "".join(tokens) == "RAG 是检索增强生成[1]。"
        assert result["confidence_score"] == 0.88
        assert llm_circuit_breaker.consecutive_failures == 0


class TestStreamDegradationScope:
    """R4-1：降级捕获范围必须只覆盖「从 LLM 拉下一个 chunk」这一步。

    循环体里的 record_llm_usage / _chunk_to_text / 增量引用校验 / yield 出错时
    属于**编程错误**，必须原样抛出：不产出 token、不产出 result、不计入
    LLM_FALLBACKS、不给熔断器记失败。
    """

    @staticmethod
    def _state(chunk_count: int = 1) -> dict:
        return {
            "question": "什么是 RAG",
            "retrieved_chunks": [_chunk(i + 1) for i in range(chunk_count)],
            "critic_verdict": CriticVerdict(sufficient=True, confidence=0.88),
        }

    @staticmethod
    def _counters() -> dict:
        return {
            reason: _counter("synthesizer", reason)
            for reason in ("circuit_open", "timeout", "error")
        }

    @pytest.mark.asyncio
    async def test_body_error_before_first_token_propagates(self, monkeypatch):
        from app.services.agents import synthesizer as synth_mod
        from app.services.agents.synthesizer import synthesizer_agent

        async def good_astream(messages):
            yield _Chunk("LLM 正常产出的 token")

        mock_llm = MagicMock()
        mock_llm.astream = good_astream

        def boom(*_args, **_kwargs):
            raise RuntimeError("programmer bug")

        monkeypatch.setattr(synth_mod, "record_llm_usage", boom)

        before = self._counters()
        events: list[tuple[str, object]] = []
        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(RuntimeError, match="programmer bug"):
                async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                    events.append((kind, payload))

        assert events == [], "编程错误不能产出任何 token / result"
        assert self._counters() == before, "非 LLM 故障不得计入 LLM_FALLBACKS"
        assert llm_circuit_breaker.consecutive_failures == 0

    @pytest.mark.asyncio
    async def test_chunk_to_text_error_propagates(self, monkeypatch):
        from app.services.agents import synthesizer as synth_mod
        from app.services.agents.synthesizer import synthesizer_agent

        async def good_astream(messages):
            yield _Chunk("LLM 正常产出的 token")

        mock_llm = MagicMock()
        mock_llm.astream = good_astream

        def boom(*_args, **_kwargs):
            raise RuntimeError("chunk_to_text bug")

        monkeypatch.setattr(
            synth_mod.SynthesizerAgent, "_chunk_to_text", staticmethod(boom)
        )

        before = self._counters()
        events: list[tuple[str, object]] = []
        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(RuntimeError, match="chunk_to_text bug"):
                async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                    events.append((kind, payload))

        assert events == []
        assert self._counters() == before
        assert llm_circuit_breaker.consecutive_failures == 0

    @pytest.mark.asyncio
    async def test_body_error_after_first_token_propagates(self, monkeypatch):
        """已经推过 token 之后循环体出错，同样不能降级或补发 result。"""
        from app.services.agents import synthesizer as synth_mod
        from app.services.agents.synthesizer import synthesizer_agent

        async def good_astream(messages):
            yield _Chunk("前半句")
            yield _Chunk("后半句")

        mock_llm = MagicMock()
        mock_llm.astream = good_astream

        calls = {"n": 0}

        def flaky(*_args, **_kwargs):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise RuntimeError("programmer bug")

        monkeypatch.setattr(synth_mod, "record_llm_usage", flaky)

        before = self._counters()
        tokens: list[str] = []
        result = None
        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(RuntimeError, match="programmer bug"):
                async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                    if kind == "token":
                        tokens.append(payload)
                    else:
                        result = payload

        assert tokens == ["前半句"]
        assert result is None
        assert self._counters() == before
        assert llm_circuit_breaker.consecutive_failures == 0

    @pytest.mark.asyncio
    async def test_stream_fallback_strips_markers_from_title(self):
        """R4-2：流式降级同样不能被标题里的 [99] 打成无来源拒答。"""
        from app.services.agents.synthesizer import synthesizer_agent

        async def failing_astream(messages):
            raise TimeoutError("拉流就失败")
            yield _Chunk("永远不会到这里")  # pragma: no cover

        mock_llm = MagicMock()
        mock_llm.astream = failing_astream

        state = self._state(1)
        state["retrieved_chunks"][0]["document_title"] = "文档[99]"

        result = None
        with patch.object(synthesizer_agent, "llm", mock_llm):
            async for kind, payload in synthesizer_agent.synthesize_stream(state):
                if kind == "result":
                    result = payload

        assert result is not None
        assert result["citation_valid"] is True
        assert result["confidence_score"] == 0.3
        assert "[99]" not in result["answer"]


# ── 8. QueryEnhancer 接入熔断 ───────────────────

class TestQueryEnhancerDegradation:
    @pytest.mark.asyncio
    async def test_open_circuit_returns_empty_variants(self):
        from app.services.query_enhance import query_enhancer

        for _ in range(settings.llm_circuit_failure_threshold):
            llm_circuit_breaker.record_failure()

        mock_llm = _mock_llm('["变体1", "变体2"]')
        with patch.object(query_enhancer, "llm", mock_llm):
            variants = await query_enhancer.rewrite("原始 query")
            hyde = await query_enhancer.hyde("原始 query")

        mock_llm.ainvoke.assert_not_awaited()
        assert variants == []
        assert hyde == ""
