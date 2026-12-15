"""SSE 真流式测试：mock LLM 流式输出，断言 token / 事件序列 / query_log 落库"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services.agents.types import SubQuery, CriticVerdict
from app.models.query_log import QueryLog


class _Chunk:
    """模拟 ChatOpenAI.astream 产出的 chunk"""
    def __init__(self, content):
        self.content = content


async def _fake_astream(messages):
    for token in ["RAG", " 是检索增强生成[1]。"]:
        yield _Chunk(token)


class TestSynthesizerStream:
    """Synthesizer 流式生成单元测试"""

    @pytest.mark.asyncio
    async def test_synthesize_stream_yields_tokens_then_result(self):
        from app.services.agents.synthesizer import synthesizer_agent

        mock_llm = MagicMock()
        mock_llm.astream = _fake_astream

        state = {
            "question": "什么是 RAG",
            "retrieved_chunks": [{
                "chunk_id": 1,
                "content": "RAG 是检索增强生成技术",
                "document_title": "技术文档",
                "metadata": {},
                "scores": {"final": 0.9},
            }],
            "critic_verdict": CriticVerdict(sufficient=True, confidence=0.88),
        }

        with patch.object(synthesizer_agent, "llm", mock_llm):
            tokens = []
            result = None
            async for kind, payload in synthesizer_agent.synthesize_stream(state):
                if kind == "token":
                    tokens.append(payload)
                else:
                    result = payload

        assert "".join(tokens) == "RAG 是检索增强生成[1]。"
        assert result["confidence_score"] == 0.88  # 取自 Critic
        assert len(result["citations"]) == 1
        assert result["citations"][0].document_title == "技术文档"


class TestSynthesizerStreamCitationGuard:
    """F03：越界标记必须在推出该 token 之前失败，且要接住被拆开的标记。"""

    @staticmethod
    def _state(chunk_count: int = 1) -> dict:
        return {
            "question": "什么是 RAG",
            "retrieved_chunks": [
                {
                    "chunk_id": i + 1,
                    "content": f"片段内容{i + 1}",
                    "document_title": "技术文档",
                    "metadata": {},
                    "scores": {"final": 0.9},
                }
                for i in range(chunk_count)
            ],
        }

    @pytest.mark.asyncio
    async def test_synthesize_stream_rejects_out_of_range_marker_incrementally(self):
        """标记被拆成 "[", "9", "]" 也要拦：校验用累计文本，不是单 token。"""
        from app.services.agents.synthesizer import synthesizer_agent
        from app.utils.citation import CitationValidationError

        async def fake_astream(messages):
            for token in ["答案", "[", "9", "]"]:
                yield _Chunk(token)

        mock_llm = MagicMock()
        mock_llm.astream = fake_astream

        tokens: list[str] = []
        with patch.object(synthesizer_agent, "llm", mock_llm):
            with pytest.raises(CitationValidationError):
                async for kind, payload in synthesizer_agent.synthesize_stream(self._state(2)):
                    if kind == "token":
                        tokens.append(payload)

        assert "".join(tokens) == "答案[9"   # 完成非法标记的 "]" 没有被推出
        assert tokens[-1] != "]"
        assert "[9]" not in "".join(tokens)

    @pytest.mark.asyncio
    async def test_synthesize_stream_accepts_marker_split_across_tokens(self):
        """合法的 [1] 被拆开也要能正常结束。"""
        from app.services.agents.synthesizer import synthesizer_agent

        async def fake_astream(messages):
            for token in ["答案[", "1", "]", "。"]:
                yield _Chunk(token)

        mock_llm = MagicMock()
        mock_llm.astream = fake_astream

        tokens: list[str] = []
        result = None
        with patch.object(synthesizer_agent, "llm", mock_llm):
            async for kind, payload in synthesizer_agent.synthesize_stream(self._state(1)):
                if kind == "token":
                    tokens.append(payload)
                else:
                    result = payload

        assert "".join(tokens) == "答案[1]。"
        assert result["citation_valid"] is True
        assert len(result["citations"]) == 1
        assert result["citations"][0].chunk_id == 1


class TestStreamSearch:
    """/chat/stream 事件序列 + query_log 落库测试"""

    @pytest.mark.asyncio
    async def test_stream_search_event_sequence(self):
        from app.api.search import _stream_search
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        async def fake_plan(q, history=None):
            return [SubQuery(query="子查询1", rationale="")]

        async def fake_retrieve(state, db):
            idx = state.get("current_query_index", 0)
            return {
                "retrieved_chunks": [{
                    "chunk_id": 1, "content": "RAG 检索增强", "document_title": "技术文档",
                    "metadata": {}, "scores": {"final": 0.9},
                }],
                "current_query_index": idx + 1,
            }

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

        mock_llm = MagicMock()
        mock_llm.astream = _fake_astream

        db = MagicMock()
        db.commit = AsyncMock()

        with patch.object(p.planner_agent, "plan", side_effect=fake_plan), \
             patch.object(r.retrieval_agent, "retrieve", side_effect=fake_retrieve), \
             patch.object(c.critic_agent, "critique", side_effect=fake_critique), \
             patch.object(s.synthesizer_agent, "llm", mock_llm):
            events = []
            async for event, data in _stream_search("什么是 RAG", 5, True, db):
                events.append((event, data))

        kinds = [e for e, _ in events]
        # 首事件是检索进度，末两个是 citations / done
        assert kinds[0] == "retrieval"
        assert "token" in kinds
        assert kinds[-2] == "citations"
        assert kinds[-1] == "done"

        # token 拼接成完整答案
        tokens = [json.loads(d) for e, d in events if e == "token"]
        assert "".join(tokens) == "RAG 是检索增强生成[1]。"

        done = json.loads(events[-1][1])
        assert done["confidence_score"] == 0.9
        assert done["trace"]["iterations"] == 1

        # query_log 已落库（流式结束后写）
        db.add.assert_called_once()
        log = db.add.call_args[0][0]
        assert isinstance(log, QueryLog)
        assert log.use_agentic is True
        assert log.status == "success"
        assert log.answer == "RAG 是检索增强生成[1]。"
        db.commit.assert_awaited()

    @pytest.mark.asyncio
    async def test_stream_search_emits_error_for_invalid_citation(self):
        """F03 端到端：越界引用走 error 事件，不产出 citations，也不落「成功」日志。"""
        from app.api.search import _stream_search
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        async def fake_plan(q, history=None):
            return [SubQuery(query="子查询1", rationale="")]

        async def fake_retrieve(state, db):
            return {
                "retrieved_chunks": [{
                    "chunk_id": 1, "content": "RAG 检索增强", "document_title": "技术文档",
                    "metadata": {}, "scores": {"final": 0.9},
                }],
                "current_query_index": 1,
            }

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

        async def fake_astream(messages):
            for token in ["答案见[", "9]", "。"]:
                yield _Chunk(token)

        mock_llm = MagicMock()
        mock_llm.astream = fake_astream

        db = MagicMock()
        db.commit = AsyncMock()

        with patch.object(p.planner_agent, "plan", side_effect=fake_plan), \
             patch.object(r.retrieval_agent, "retrieve", side_effect=fake_retrieve), \
             patch.object(c.critic_agent, "critique", side_effect=fake_critique), \
             patch.object(s.synthesizer_agent, "llm", mock_llm):
            events = []
            async for event, data in _stream_search("什么是 RAG", 5, True, db):
                events.append((event, json.loads(data)))

        kinds = [e for e, _ in events]
        assert "error" in kinds
        assert "citations" not in kinds          # 越界时不给引用列表
        assert kinds[-1] == "done"

        error_payload = next(d for e, d in events if e == "error")
        assert "引用编号" in error_payload["message"]
        assert "超出范围" in error_payload["message"]

        # 未把越界标记当正常 token 推给客户端
        assert all("[9]" not in d for e, d in events if e == "token")

        log = db.add.call_args[0][0]
        assert isinstance(log, QueryLog)
        assert log.status == "error"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
