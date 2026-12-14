"""多轮对话历史测试：schema / 格式化 / 裁剪 / planner & synthesizer 把历史注入 prompt"""
import pytest
from pydantic import ValidationError
from unittest.mock import AsyncMock, MagicMock, patch


def _make_mock_llm(response_content: str):
    mock_response = MagicMock()
    mock_response.content = response_content
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)
    return mock_llm


class TestHistoryUtils:
    def test_normalize_history_accepts_dicts_and_objects(self):
        from app.utils.history import normalize_history

        assert normalize_history(None) == []
        assert normalize_history([]) == []

        assert normalize_history([{"role": "user", "content": "hi"}]) == [
            {"role": "user", "content": "hi"}
        ]

        class _Msg:
            role = "assistant"
            content = "hello"

        assert normalize_history([_Msg()]) == [{"role": "assistant", "content": "hello"}]

    def test_format_history_keeps_last_n_turns(self):
        from app.utils.history import format_history

        history = []
        for i in range(5):
            history.append({"role": "user", "content": f"q{i}"})
            history.append({"role": "assistant", "content": f"a{i}"})

        out = format_history(history, max_turns=2)
        assert "q4" in out and "a4" in out
        assert "q3" in out and "a3" in out
        assert "q0" not in out  # 过早的历史被截掉

    def test_format_history_empty(self):
        from app.utils.history import format_history
        assert format_history([]) == ""
        assert format_history(None) == ""


class TestTrimHistory:
    """F14：历史必须有界（条数 / 单条长度 / 总字符）。"""

    def test_keeps_only_last_max_messages(self):
        from app.utils.history import trim_history

        history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
            for i in range(100)
        ]
        out = trim_history(history)
        assert len(out) == 8
        assert out[0]["content"] == "m92"
        assert out[-1]["content"] == "m99"

    def test_truncates_single_message(self):
        from app.utils.history import trim_history

        out = trim_history([{"role": "user", "content": "x" * 3000}])
        assert len(out) == 1
        assert len(out[0]["content"]) == 2000

    def test_total_chars_budget_keeps_newest(self):
        from app.utils.history import trim_history

        history = [
            {"role": "user", "content": chr(ord("a") + i) * 2000} for i in range(8)
        ]
        out = trim_history(history)
        assert sum(len(m["content"]) for m in out) <= 8000
        assert out[-1]["content"] == "h" * 2000

    def test_budget_truncates_boundary_message(self):
        from app.utils.history import trim_history

        history = [
            {"role": "user", "content": "a" * 2000},
            {"role": "assistant", "content": "b" * 2000},
        ]
        out = trim_history(history, max_total_chars=3000)
        assert sum(len(m["content"]) for m in out) == 3000
        assert out[-1]["content"] == "b" * 2000      # 最新消息完整保留
        assert out[0]["content"] == "a" * 1000       # 边界消息截断

    def test_explicit_limits_override_settings(self):
        from app.utils.history import trim_history

        history = [{"role": "user", "content": "abcdefghij"} for _ in range(5)]
        out = trim_history(
            history, max_messages=2, max_chars_per_message=4, max_total_chars=100
        )
        assert len(out) == 2
        assert all(len(m["content"]) == 4 for m in out)

    def test_drops_non_dialog_roles(self):
        from app.utils.history import trim_history

        out = trim_history([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
        ])
        assert out == [{"role": "user", "content": "u"}]

    def test_normalize_history_trims_after_redaction(self):
        from app.utils.history import normalize_history

        history = [
            {"role": "user", "content": f"第{i}条，手机号 13800138000"} for i in range(20)
        ]
        out = normalize_history(history)
        assert len(out) <= 8
        assert all("13800138000" not in m["content"] for m in out)


class TestHistorySchemaBounds:
    """F14：API 入参也要有界，避免靠 body 塞超长历史。"""

    def test_more_than_50_messages_rejected(self):
        from app.schemas.query import SearchRequest

        with pytest.raises(ValidationError):
            SearchRequest(
                question="q",
                history=[{"role": "user", "content": "x"} for _ in range(51)],
            )

    def test_single_message_over_2000_chars_rejected(self):
        from app.schemas.query import SearchRequest

        with pytest.raises(ValidationError):
            SearchRequest(
                question="q",
                history=[{"role": "user", "content": "x" * 2001}],
            )

    def test_boundary_50_messages_of_2000_chars_ok(self):
        from app.schemas.query import SearchRequest

        req = SearchRequest(
            question="q",
            history=[{"role": "user", "content": "x" * 2000} for _ in range(50)],
        )
        assert len(req.history) == 50


class TestSearchRequestHistory:
    def test_search_request_accepts_history(self):
        from app.schemas.query import SearchRequest

        req = SearchRequest(
            question="它和向量维度有什么关系",
            history=[{"role": "user", "content": "介绍 RAG 的 chunking 策略"}],
        )
        assert req.history[0].role == "user"
        assert req.history[0].content == "介绍 RAG 的 chunking 策略"

    def test_search_request_history_defaults_to_none(self):
        from app.schemas.query import SearchRequest
        assert SearchRequest(question="q").history is None


class TestPlannerHistory:
    @pytest.mark.asyncio
    async def test_plan_injects_history_into_prompt(self):
        from app.services.agents.planner import planner_agent

        mock_llm = _make_mock_llm(
            '[{"query": "RAG chunking 与向量维度的关系", "rationale": ""}]'
        )
        with patch.object(planner_agent, "llm", mock_llm):
            await planner_agent.plan(
                "它和向量维度有什么关系",
                history=[
                    {"role": "user", "content": "介绍 RAG 的 chunking 策略"},
                    {"role": "assistant", "content": "chunking 按标题/段落边界切分文档。"},
                ],
            )

        human_content = mock_llm.ainvoke.call_args[0][0][-1].content
        assert "介绍 RAG 的 chunking 策略" in human_content
        assert "chunking 按标题/段落边界切分文档" in human_content


class TestSynthesizerHistory:
    @pytest.mark.asyncio
    async def test_synthesize_injects_history_into_prompt(self):
        from app.services.agents.synthesizer import synthesizer_agent

        mock_llm = _make_mock_llm(
            "chunk 越大向量维度要求越高[1]。\n\n```json\n"
            '{"confidence": 0.8, "citations": [{"id": 1, "document_title": "d", '
            '"section": "", "snippet": "x"}]}\n```'
        )
        with patch.object(synthesizer_agent, "llm", mock_llm):
            await synthesizer_agent.synthesize({
                "question": "它和向量维度有什么关系",
                "history": [{"role": "user", "content": "介绍 RAG 的 chunking 策略"}],
                "retrieved_chunks": [{
                    "chunk_id": 1,
                    "content": "chunk 内容",
                    "document_title": "d",
                    "metadata": {},
                    "scores": {"final": 0.9},
                }],
                "critic_verdict": None,
            })

        human_content = mock_llm.ainvoke.call_args[0][0][-1].content
        assert "介绍 RAG 的 chunking 策略" in human_content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
