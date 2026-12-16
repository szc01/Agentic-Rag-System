"""F12：top_k 在 Agentic 全链路生效。

修复前的断点（三条，逐条对上下面三个测试类）：
  1. ``retrieval.py`` 里 ``hybrid_search(..., top_k=5, ...)`` 是硬编码常量，
     REST / MCP 传来的 top_k 到不了检索层；
  2. ``graph.run_agentic_query`` / ``run_agentic_query_stream`` 没有 top_k 参数，
     ``GraphState`` 里也没有这个字段——即使想传也没有载体；
  3. ``search._do_search`` / ``_stream_search`` 的 agentic 分支只把 top_k 用于单轮
     检索，MCP 的 ``agentic_search`` 更是完全没有这个参数。

因此本文件既覆盖"值最终到了 hybrid_search"，也覆盖"每一跳都在传"。
"""
from types import SimpleNamespace

import pytest

from app.config import settings
from app.services.agents.types import CriticVerdict, SubQuery


class _SpyRetriever:
    """记录 hybrid_search 收到的 top_k。"""

    def __init__(self):
        self.top_k_calls: list[int] = []

    async def hybrid_search(self, query, query_embedding, db, top_k=5, access_scope=None, filters=None):
        self.top_k_calls.append(top_k)
        return []


# ── 1. RetrievalAgent：state["top_k"] → hybrid_search ────────────────


class TestRetrievalAgentHonoursTopK:
    @staticmethod
    def _agent(monkeypatch):
        from app.services.agents import retrieval as retrieval_mod

        monkeypatch.setattr(
            retrieval_mod,
            "embedding_service",
            SimpleNamespace(embed_query=lambda q: [0.1] * 8),
        )
        monkeypatch.setattr(settings, "auth_enabled", False)

        agent = retrieval_mod.RetrievalAgent()
        spy = _SpyRetriever()
        agent.set_retriever(spy)
        return agent, spy

    @pytest.mark.asyncio
    async def test_state_top_k_is_used(self, monkeypatch):
        agent, spy = self._agent(monkeypatch)
        state = {
            "plan": [SubQuery("子查询A")],
            "current_query_index": 0,
            "top_k": 2,
        }
        await agent.retrieve(state, object())
        assert spy.top_k_calls == [2]

    @pytest.mark.asyncio
    async def test_missing_top_k_defaults_to_five(self, monkeypatch):
        agent, spy = self._agent(monkeypatch)
        state = {"plan": [SubQuery("子查询A")], "current_query_index": 0}
        await agent.retrieve(state, object())
        assert spy.top_k_calls == [5]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested, expected", [(0, 1), (-3, 1), (99, 20), (20, 20)])
    async def test_out_of_range_top_k_is_clamped(self, monkeypatch, requested, expected):
        agent, spy = self._agent(monkeypatch)
        state = {
            "plan": [SubQuery("子查询A")],
            "current_query_index": 0,
            "top_k": requested,
        }
        await agent.retrieve(state, object())
        assert spy.top_k_calls == [expected]

    @pytest.mark.asyncio
    async def test_non_numeric_top_k_falls_back_to_default(self, monkeypatch):
        """直接拼 state 的内部调用可能塞进 "abc"：不能让 int() 抛错，回落默认值。"""
        agent, spy = self._agent(monkeypatch)
        state = {"plan": [SubQuery("子查询A")], "current_query_index": 0, "top_k": "abc"}
        await agent.retrieve(state, object())
        assert spy.top_k_calls == [5]


# ── 2. graph 层：同步 / 流式都写进 retrieval state ────────────────────


def _patch_agents(monkeypatch, seen_retrieve: list, seen_synth: list | None = None):
    from app.services.agents import critic as c
    from app.services.agents import planner as p
    from app.services.agents import retrieval as r
    from app.services.agents import synthesizer as s

    async def fake_plan(question, history=None):
        return [SubQuery("子查询1")]

    async def fake_retrieve(state, db):
        seen_retrieve.append(state.get("top_k"))
        return {
            "retrieved_chunks": [{
                "chunk_id": 1, "content": "片段", "document_title": "d",
                "metadata": {}, "scores": {"final": 0.9},
            }],
            "current_query_index": 1,
        }

    async def fake_critique(state):
        return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.8)}

    async def fake_synthesize(state):
        return {
            "answer": "答案",
            "citations": [],
            "confidence_score": 0.8,
            "citation_valid": True,
        }

    async def fake_synthesize_stream(state):
        if seen_synth is not None:
            seen_synth.append(state.get("top_k"))
        yield ("token", "答")
        yield ("result", {
            "answer": "答",
            "citations": [],
            "confidence_score": 0.8,
            "citation_valid": True,
        })

    monkeypatch.setattr(p.planner_agent, "plan", fake_plan)
    monkeypatch.setattr(r.retrieval_agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(c.critic_agent, "critique", fake_critique)
    monkeypatch.setattr(s.synthesizer_agent, "synthesize", fake_synthesize)
    monkeypatch.setattr(s.synthesizer_agent, "synthesize_stream", fake_synthesize_stream)


class TestGraphPropagatesTopK:
    @pytest.mark.asyncio
    async def test_run_agentic_query_writes_top_k_into_retrieval_state(self, monkeypatch):
        from app import graph as G

        seen: list = []
        _patch_agents(monkeypatch, seen)

        await G.run_agentic_query("问题", object(), top_k=3)
        assert seen == [3]

    @pytest.mark.asyncio
    async def test_run_agentic_query_default_is_five(self, monkeypatch):
        from app import graph as G

        seen: list = []
        _patch_agents(monkeypatch, seen)

        await G.run_agentic_query("问题", object())
        assert seen == [5]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested, expected", [(0, 1), (99, 20), ("abc", 5), (None, 5)])
    async def test_run_agentic_query_clamps_illegal_top_k(self, monkeypatch, requested, expected):
        from app import graph as G

        seen: list = []
        _patch_agents(monkeypatch, seen)

        await G.run_agentic_query("问题", object(), top_k=requested)
        assert seen == [expected]

    @pytest.mark.asyncio
    async def test_stream_writes_top_k_into_retrieval_state_and_final_state(self, monkeypatch):
        from app import graph as G

        seen_retrieve: list = []
        seen_synth: list = []
        _patch_agents(monkeypatch, seen_retrieve, seen_synth)

        events = []
        async for evt in G.run_agentic_query_stream("问题", object(), top_k=3):
            events.append(evt)

        assert seen_retrieve == [3], "流式每一轮的 retrieval state 都要带 top_k"
        assert seen_synth == [3], "final_state 也要带 top_k（Synthesizer 看到的是同一个值）"
        assert events[-1]["type"] == "result"

    @pytest.mark.asyncio
    async def test_stream_clamps_illegal_top_k(self, monkeypatch):
        from app import graph as G

        seen_retrieve: list = []
        _patch_agents(monkeypatch, seen_retrieve, [])

        async for _ in G.run_agentic_query_stream("问题", object(), top_k=99):
            pass
        assert seen_retrieve == [20]


# ── 3. 入口：REST（_do_search / /api/search/chat）与 SSE ─────────────


class TestRestAndSseEntrypoints:
    @pytest.mark.asyncio
    async def test_do_search_passes_top_k_to_agentic_query(self, monkeypatch):
        from app.api import search as search_mod

        captured = {}

        async def fake_run_agentic_query(
            q, db, history=None, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            captured["top_k"] = top_k
            return {"answer": "a", "citations": [], "confidence_score": 0.5, "trace": {}}

        monkeypatch.setattr(search_mod, "run_agentic_query", fake_run_agentic_query)

        await search_mod._do_search("问题", 2, True, object())
        assert captured["top_k"] == 2

    @pytest.mark.asyncio
    async def test_do_search_single_round_still_uses_top_k(self, monkeypatch):
        from app.api import search as search_mod

        captured = {}

        async def fake_single(q, top_k, db, access_scope=None, filters=None):
            captured["top_k"] = top_k
            return {"answer": "a", "citations": [], "confidence_score": 0.5, "trace": {}}

        monkeypatch.setattr(search_mod, "_single_round_search", fake_single)

        await search_mod._do_search("问题", 2, False, object())
        assert captured["top_k"] == 2

    def test_chat_endpoint_passes_request_top_k(self, monkeypatch):
        """/api/search/chat 的 request.top_k 必须原样进 _do_search（HTTP 层证据）。"""
        from fastapi.testclient import TestClient

        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.database import get_db

        captured = {}

        async def fake_run_agentic_query(
            q, db, history=None, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            captured["top_k"] = top_k
            return {
                "answer": "a", "citations": [], "confidence_score": 0.5,
                "citation_valid": True, "trace": {},
            }

        class _Session:
            def add(self, _obj):
                return None

            async def commit(self):
                return None

            async def rollback(self):
                return None

        async def override():
            yield _Session()

        monkeypatch.setattr(search_mod, "run_agentic_query", fake_run_agentic_query)
        fastapi_app.dependency_overrides[get_db] = override
        try:
            resp = TestClient(fastapi_app).post(
                "/api/search/chat",
                json={"question": "问题", "top_k": 2, "use_agentic": True},
            )
        finally:
            fastapi_app.dependency_overrides.pop(get_db, None)

        assert resp.status_code == 200, resp.text
        assert captured["top_k"] == 2

    @pytest.mark.asyncio
    async def test_stream_search_passes_top_k_to_stream_query(self, monkeypatch):
        from app.api import search as search_mod

        captured = {}

        async def fake_stream(question, db, history=None, thread_id=None,
                              access_scope=None, top_k=5, filters=None):
            captured["top_k"] = top_k
            yield {
                "type": "result",
                "answer": "a",
                "citations": [],
                "confidence_score": 0.5,
                "citation_valid": True,
                "trace": {},
            }

        class _Session:
            def add(self, _obj):
                return None

            async def commit(self):
                return None

            async def rollback(self):
                return None

        monkeypatch.setattr(search_mod, "run_agentic_query_stream", fake_stream)

        async for _event, _data in search_mod._stream_search(
            "问题", 3, True, _Session()
        ):
            pass
        assert captured["top_k"] == 3


# ── 4. MCP：top_k 参数、钳制与 schema ────────────────────────────────


class TestMcpAgenticTopK:
    @staticmethod
    def _patch(monkeypatch, captured: dict):
        import app.mcp_server as ms

        async def fake_run_agentic_query(
            question, db, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            captured["top_k"] = top_k
            return {"answer": "ok", "citations": [], "trace": {}, "confidence_score": 1.0}

        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)
        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _null_session())
        return ms

    async def test_mcp_agentic_search_passes_top_k(self, monkeypatch):
        from app.mcp_server import mcp

        captured: dict = {}
        self._patch(monkeypatch, captured)

        await mcp.call_tool("agentic_search", {"question": "q", "top_k": 3})
        assert captured["top_k"] == 3

    @pytest.mark.parametrize("requested, expected", [(0, 1), (-9, 1), (999, 20), (20, 20)])
    async def test_mcp_agentic_search_clamps_top_k(self, monkeypatch, requested, expected):
        from app.mcp_server import mcp

        captured: dict = {}
        self._patch(monkeypatch, captured)

        await mcp.call_tool("agentic_search", {"question": "q", "top_k": requested})
        assert captured["top_k"] == expected

    async def test_mcp_default_top_k_is_five(self, monkeypatch):
        from app.mcp_server import mcp

        captured: dict = {}
        self._patch(monkeypatch, captured)

        await mcp.call_tool("agentic_search", {"question": "q"})
        assert captured["top_k"] == 5

    async def test_mcp_schema_exposes_top_k_without_ctx(self):
        from app.mcp_server import mcp

        tools = await mcp.list_tools()
        tool = next(t for t in tools if t.name == "agentic_search")
        props = tool.input_schema.get("properties", {})
        assert "top_k" in props
        assert "ctx" not in props


class _null_session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def execute(self, _query):
        return SimpleNamespace(scalar_one_or_none=lambda: None)
