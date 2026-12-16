"""F10：检索上下文去重与预算上限。

审查重点：
  - 去重保留**最高分**记录（相等保留先到者），且不改动 chunk dict 结构；
  - 排序按 scores.final 降序；条数 / 字符预算都按配置生效（调用时读取）；
  - 首条单独超预算时仍保留 1 条（不能让 retrieved_chunks 变空）；
  - Critic 摘要不再写死 15 条。
"""
from types import SimpleNamespace

import pytest

from app.config import settings
from app.services.agents.types import SubQuery


def _chunk(chunk_id: int, final: float, content: str = "片段", **extra) -> dict:
    ch = {
        "chunk_id": chunk_id,
        "content": content,
        "document_id": 1,
        "document_title": f"文档{chunk_id}",
        "metadata": {},
        "scores": {"bm25": 0.1, "vector": 0.2, "rerank": 0.0, "final": final},
    }
    ch.update(extra)
    return ch


class TestMergeDedup:
    def test_same_chunk_id_keeps_higher_final_score(self):
        from app.services.agents.retrieval import retrieval_agent

        existing = [_chunk(7, 0.40, sub_query="子查询A", sub_query_index=0)]
        incoming = [_chunk(7, 0.85, sub_query="子查询B", sub_query_index=1)]

        merged = retrieval_agent._merge_chunks(existing, incoming)

        assert len(merged) == 1
        winner = merged[0]
        assert winner["scores"]["final"] == 0.85
        # 胜出记录整体保留（字段来自高分那条），结构不变
        assert winner["sub_query"] == "子查询B"
        assert winner["sub_query_index"] == 1
        assert set(winner.keys()) == set(incoming[0].keys())

    def test_equal_score_keeps_first_arrival(self):
        from app.services.agents.retrieval import retrieval_agent

        existing = [_chunk(7, 0.5, sub_query="先到")]
        incoming = [_chunk(7, 0.5, sub_query="后到")]

        merged = retrieval_agent._merge_chunks(existing, incoming)

        assert len(merged) == 1
        assert merged[0]["sub_query"] == "先到"

    def test_result_is_sorted_by_final_desc(self):
        from app.services.agents.retrieval import retrieval_agent

        existing = [_chunk(1, 0.2), _chunk(2, 0.9)]
        incoming = [_chunk(3, 0.5), _chunk(4, 0.7)]

        merged = retrieval_agent._merge_chunks(existing, incoming)

        assert [c["chunk_id"] for c in merged] == [2, 4, 3, 1]

    def test_records_without_chunk_id_are_not_deduped(self):
        from app.services.agents.retrieval import retrieval_agent

        a = _chunk(1, 0.5)
        a.pop("chunk_id")
        b = dict(a)
        merged = retrieval_agent._merge_chunks([a], [b])
        assert len(merged) == 2


class TestMergeBudget:
    def test_truncates_to_agentic_max_chunks(self, monkeypatch):
        from app.services.agents.retrieval import retrieval_agent

        monkeypatch.setattr(settings, "agentic_max_chunks", 20)
        monkeypatch.setattr(settings, "agentic_max_context_chars", 10 ** 6)

        incoming = [_chunk(i, round(1 - i / 100, 4)) for i in range(1, 31)]
        merged = retrieval_agent._merge_chunks([], incoming)

        assert len(merged) == 20
        # 留下的是分数最高的 20 条
        assert merged[0]["chunk_id"] == 1
        assert all(c["scores"]["final"] >= merged[-1]["scores"]["final"] for c in merged)

    def test_char_budget_stops_before_overflow(self, monkeypatch):
        from app.services.agents.retrieval import retrieval_agent

        monkeypatch.setattr(settings, "agentic_max_chunks", 20)
        monkeypatch.setattr(settings, "agentic_max_context_chars", 250)

        incoming = [
            _chunk(1, 0.9, content="A" * 100),
            _chunk(2, 0.8, content="B" * 100),
            _chunk(3, 0.7, content="C" * 100),
        ]
        merged = retrieval_agent._merge_chunks([], incoming)

        assert [c["chunk_id"] for c in merged] == [1, 2]   # 第三条会超预算 → 停
        assert sum(len(c["content"]) for c in merged) <= 250

    def test_first_chunk_over_budget_is_still_kept(self, monkeypatch):
        from app.services.agents.retrieval import retrieval_agent

        monkeypatch.setattr(settings, "agentic_max_chunks", 20)
        monkeypatch.setattr(settings, "agentic_max_context_chars", 50)

        incoming = [
            _chunk(1, 0.9, content="A" * 500),
            _chunk(2, 0.8, content="B" * 10),
        ]
        merged = retrieval_agent._merge_chunks([], incoming)

        assert len(merged) == 1
        assert merged[0]["chunk_id"] == 1     # 单条超预算也不能让结果变空

    def test_settings_are_read_at_call_time(self, monkeypatch):
        from app.services.agents.retrieval import retrieval_agent

        monkeypatch.setattr(settings, "agentic_max_chunks", 2)
        monkeypatch.setattr(settings, "agentic_max_context_chars", 10 ** 6)
        incoming = [_chunk(i, 0.9 - i / 100) for i in range(1, 6)]
        assert len(retrieval_agent._merge_chunks([], incoming)) == 2

        monkeypatch.setattr(settings, "agentic_max_chunks", 4)
        assert len(retrieval_agent._merge_chunks([], incoming)) == 4


class TestRetrieveIntegration:
    """走一遍 retrieval_agent.retrieve：合并发生在真实入口，而不只是私有方法。"""

    @pytest.mark.asyncio
    async def test_retrieve_dedupes_across_sub_queries(self, monkeypatch):
        from app.services.agents import retrieval as retrieval_mod
        from app.services.retriever import RetrievalResult

        monkeypatch.setattr(
            retrieval_mod,
            "embedding_service",
            SimpleNamespace(embed_query=lambda q: [0.1] * 8),
        )

        class _FakeRetriever:
            async def hybrid_search(self, query, query_embedding, db, top_k, access_scope, filters=None):
                return [
                    RetrievalResult(
                        chunk_id=7,
                        content="第二次检索到的同一条",
                        document_title="文档7",
                        final_score=0.85,
                    )
                ]

        agent = retrieval_mod.RetrievalAgent()
        agent.set_retriever(_FakeRetriever())

        state = {
            "plan": [SubQuery("子查询B", "")],
            "current_query_index": 0,
            "retrieved_chunks": [
                _chunk(7, 0.40, content="第一次检索到的同一条", sub_query="子查询A",
                       sub_query_index=0)
            ],
        }

        update = await agent.retrieve(state, object())
        chunks = update["retrieved_chunks"]

        assert len(chunks) == 1
        assert chunks[0]["scores"]["final"] == 0.85
        assert chunks[0]["sub_query"] == "子查询B"
        assert update["current_query_index"] == 1


class TestCriticSummaryLimit:
    def test_shows_first_20_and_reports_remaining_10(self):
        from app.services.agents.critic import critic_agent

        chunks = [_chunk(i, 0.5, content=f"内容{i}") for i in range(1, 31)]
        summary = critic_agent._summarize_chunks(chunks)

        assert "[20]" in summary
        assert "[21]" not in summary
        assert "还有 10 条未展示" in summary

    def test_limit_follows_settings(self, monkeypatch):
        from app.services.agents.critic import critic_agent

        monkeypatch.setattr(settings, "critic_max_chunks", 5)
        chunks = [_chunk(i, 0.5, content=f"内容{i}") for i in range(1, 31)]
        summary = critic_agent._summarize_chunks(chunks)

        assert "[5]" in summary
        assert "[6]" not in summary
        assert "还有 25 条未展示" in summary

    def test_no_remainder_line_when_within_limit(self):
        from app.services.agents.critic import critic_agent

        chunks = [_chunk(i, 0.5) for i in range(1, 4)]
        summary = critic_agent._summarize_chunks(chunks)
        assert "未展示" not in summary
