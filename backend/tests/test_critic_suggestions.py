"""F11：Critic 建议去重 + 迭代上限单一出口。

审查重点：
  - 迭代上限只剩编排层一个权威出口（Critic 自己不再强制终止）；
  - 建议去重覆盖**大小写 / 首尾与内部空白 / 批内重复 / 与现有 plan 重复**；
  - 最多追加 2 条，保留原始查询文本；
  - 全部建议都重复时不追加、不无限循环，正常到达 Synthesizer；
  - 图与流式两条路径共用同一处逻辑。
"""
import pytest

from app.services.agents.types import SubQuery, CriticVerdict


SUGGESTIONS = ["q1", "Q1", "  q1  ", "new1", "new1", "new2", "new3"]


class TestMergeSuggestedQueries:
    def test_dedupes_case_whitespace_batch_and_plan(self):
        from app.graph import _merge_suggested_queries

        plan = [SubQuery("q1", "原始计划"), SubQuery("q2", "原始计划")]
        extra = _merge_suggested_queries(plan, SUGGESTIONS)

        assert [sq.query for sq in extra] == ["new1", "new2"]
        assert all(sq.rationale == "Critic 建议补充" for sq in extra)

    def test_preserves_original_query_text(self):
        from app.graph import _merge_suggested_queries

        extra = _merge_suggested_queries([], ["  New   Query  "])
        assert extra[0].query == "  New   Query  "     # 原始文本原样保留

    def test_filters_empty_and_non_string_suggestions(self):
        from app.graph import _merge_suggested_queries

        extra = _merge_suggested_queries([], ["", "   ", None, 123, "ok"])
        assert [sq.query for sq in extra] == ["ok"]

    def test_caps_at_two(self):
        from app.graph import _merge_suggested_queries

        extra = _merge_suggested_queries([], ["a", "b", "c", "d"])
        assert [sq.query for sq in extra] == ["a", "b"]

    def test_all_duplicates_returns_empty(self):
        from app.graph import _merge_suggested_queries

        plan = [SubQuery("q1", "")]
        assert _merge_suggested_queries(plan, ["Q1", "  q1  ", "q1"]) == []

    def test_normalize_key(self):
        from app.graph import _normalize_query_key

        assert _normalize_query_key("  A   b ") == "a b"
        assert _normalize_query_key("Q1") == _normalize_query_key(" q1 ")


class TestGraphLoopWithDuplicates:
    """图循环：建议全部重复 → 不追加、不无限循环、正常到 Synthesizer。"""

    @pytest.mark.asyncio
    async def test_all_duplicate_suggestions_do_not_extend_plan(self, monkeypatch):
        from app.graph import build_graph
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        async def fake_plan(question, history=None):
            return [SubQuery(query="q1", rationale="")]

        async def fake_retrieve(state, db):
            idx = state.get("current_query_index", 0)
            return {"current_query_index": idx + 1}

        async def fake_critique(state):
            return {
                "critic_verdict": CriticVerdict(
                    sufficient=False,
                    confidence=0.4,
                    suggested_queries=["q1", "Q1", "  q1  "],
                    reasoning="一直不充分",
                )
            }

        synthesized = {"n": 0}

        async def fake_synthesize(state):
            synthesized["n"] += 1
            return {"answer": "答案", "citations": [], "confidence_score": 0.4}

        monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
        monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
        monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
        monkeypatch.setattr(s.synthesizer_agent, "synthesize", fake_synthesize)

        graph = build_graph().compile()
        final = await graph.ainvoke(
            {"question": "测试问题"},
            config={"configurable": {"db": object()}},
        )

        assert synthesized["n"] == 1                       # 正常到达 Synthesizer
        assert final["answer"] == "答案"
        assert len(final["plan"]) == 1                     # 没有追加任何重复查询
        assert final["iterations"] == 1                    # 不会为了跑满上限硬造查询

    @pytest.mark.asyncio
    async def test_graph_appends_at_most_two_unique_suggestions(self, monkeypatch):
        from app.graph import build_graph
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        async def fake_plan(question, history=None):
            return [SubQuery(query="q1", rationale="")]

        async def fake_retrieve(state, db):
            idx = state.get("current_query_index", 0)
            return {"current_query_index": idx + 1}

        async def fake_critique(state):
            # 第一轮给 7 条（含大小写/空白/批内重复 + 3 条真正新增）；
            # 第二轮只给已经进 plan 的重复项 → 不应再追加。
            if state.get("iterations", 0) == 0:
                suggestions = SUGGESTIONS
            else:
                suggestions = ["q1", "Q1", "new1", "NEW2"]
            return {
                "critic_verdict": CriticVerdict(
                    sufficient=False,
                    confidence=0.4,
                    suggested_queries=suggestions,
                    reasoning="不充分",
                )
            }

        async def fake_synthesize(state):
            return {"answer": "答案", "citations": [], "confidence_score": 0.4}

        monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
        monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
        monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
        monkeypatch.setattr(s.synthesizer_agent, "synthesize", fake_synthesize)

        graph = build_graph().compile()
        final = await graph.ainvoke(
            {"question": "测试问题"},
            config={"configurable": {"db": object()}},
        )

        queries = [sq.query for sq in final["plan"]]
        # 第一轮最多追加 2 条（new3 被上限挡掉），第二轮全是重复 → 不追加
        assert queries == ["q1", "new1", "new2"]
        assert final["iterations"] == 2


class TestStreamPathSharesTheSameRules:
    @pytest.mark.asyncio
    async def test_stream_dedupes_and_caps_suggestions(self, monkeypatch):
        from app import graph as G
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        async def fake_plan(question, history=None):
            return [SubQuery(query="q1", rationale="")]

        async def fake_retrieve(state, db):
            idx = state.get("current_query_index", 0)
            return {
                "retrieved_chunks": state.get("retrieved_chunks", []),
                "current_query_index": idx + 1,
            }

        async def fake_critique(state):
            # 第一轮给 7 条（去重后仍有 3 条新增）；第二轮只给已进 plan 的重复项
            if state.get("iterations", 0) == 0:
                suggestions = SUGGESTIONS
            else:
                suggestions = ["q1", "Q1", "new1", "NEW2"]
            return {
                "critic_verdict": CriticVerdict(
                    sufficient=False,
                    confidence=0.4,
                    suggested_queries=suggestions,
                    reasoning="不充分",
                )
            }

        async def fake_stream(state):
            yield ("token", "答案[1]")
            yield ("result", {
                "answer": "答案[1]",
                "citations": [],
                "confidence_score": 0.5,
                "citation_valid": True,
            })

        monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
        monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
        monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
        monkeypatch.setattr(s.synthesizer_agent, "synthesize_stream", fake_stream)

        events = [
            evt
            async for evt in G.run_agentic_query_stream("测试问题", object())
        ]

        result = next(e for e in events if e["type"] == "result")
        # 第一轮追加 new1 / new2；第二轮同样的建议全部重复 → 不再追加
        assert result["trace"]["sub_queries"] == ["q1", "new1", "new2"]
        assert result["trace"]["iterations"] == 2
        assert result["answer"] == "答案[1]"
