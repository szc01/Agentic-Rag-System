"""LangGraph checkpointer 会话持久化测试（内存 checkpointer，不依赖 Postgres 包 / DB）

F01 补充：checkpointer 的 thread key 必须是「租户 + 用户 + 原始 thread_id」。
跨用户复用同一 thread_id 时不是「需要额外检查」而是「无法寻址」。
"""
from contextlib import contextmanager
import logging
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.services.agents.types import SubQuery, CriticVerdict, Citation


@pytest.fixture(autouse=True)
def _reset_compiled_graph():
    """每个用例前后重置 graph 单例，避免内存 checkpointer 跨用例串扰。"""
    from app import graph as g
    g._compiled_graph = None
    yield
    g._compiled_graph = None


@contextmanager
def _stub_agents(seen: list[tuple[str, list | None]]):
    """统一的四个 Agent 桩：记录 planner 收到的 history，按 1 个子查询跑完一整轮。"""
    from app.services.agents import planner as p, retrieval as r
    from app.services.agents import critic as c, synthesizer as s

    async def fake_plan(question, history=None):
        seen.append((question, history))
        return [SubQuery(query="子查询1", rationale="")]

    async def fake_retrieve(state, db):
        return {
            "retrieved_chunks": state.get("retrieved_chunks", []),
            "current_query_index": state.get("current_query_index", 0) + 1,
        }

    async def fake_critique(state):
        return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

    async def fake_synthesize(state):
        return {"answer": "这是答案", "citations": [], "confidence_score": 0.9}

    with patch.object(p.planner_agent, "plan", side_effect=fake_plan), \
         patch.object(r.retrieval_agent, "retrieve", side_effect=fake_retrieve), \
         patch.object(c.critic_agent, "critique", side_effect=fake_critique), \
         patch.object(s.synthesizer_agent, "synthesize", side_effect=fake_synthesize):
        yield seen


# 同一租户下的两个用户 / 另一个租户的同 id 用户
SCOPE_OWNER_1 = {"tenant_id": "tenant-a", "owner_id": 1, "is_admin": False, "demo_mode": False}
SCOPE_OWNER_2 = {"tenant_id": "tenant-a", "owner_id": 2, "is_admin": False, "demo_mode": False}
SCOPE_OTHER_TENANT = {"tenant_id": "tenant-b", "owner_id": 1, "is_admin": False, "demo_mode": False}


def _contents(history: list[dict] | None) -> list[str]:
    return [m.get("content", "") for m in (history or [])]


class TestCheckpointer:
    @pytest.mark.asyncio
    async def test_multi_turn_restores_history_across_requests(self):
        """同一 thread_id 的第二轮不传 history 时，应从 checkpoint 恢复上一轮历史。"""
        from app import graph as G
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        seen_histories: list[tuple[str, list | None]] = []

        async def fake_plan(question, history=None):
            seen_histories.append((question, history))
            return [SubQuery(query="子查询1", rationale="")]

        async def fake_retrieve(state, db):
            idx = state.get("current_query_index", 0)
            return {
                "retrieved_chunks": state.get("retrieved_chunks", []) + [{
                    "chunk_id": idx + 1,
                    "content": "片段内容",
                    "document_title": "测试文档",
                    "metadata": {},
                    "scores": {"final": 0.9},
                }],
                "current_query_index": idx + 1,
            }

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

        async def fake_synthesize(state):
            return {
                "answer": "这是答案",
                "citations": [Citation(chunk_id=1, document_title="测试文档", content_snippet="片段内容")],
                "confidence_score": 0.9,
            }

        with patch.object(p.planner_agent, "plan", side_effect=fake_plan), \
             patch.object(r.retrieval_agent, "retrieve", side_effect=fake_retrieve), \
             patch.object(c.critic_agent, "critique", side_effect=fake_critique), \
             patch.object(s.synthesizer_agent, "synthesize", side_effect=fake_synthesize):
            thread_id = "checkpointer-test-session"
            db = object()
            # 第一轮（带 thread_id，无历史）
            await G._invoke_graph("第一问", db, thread_id=thread_id)
            # 第二轮（同 thread_id，不传历史）
            await G._invoke_graph("第二问", db, thread_id=thread_id)

        assert len(seen_histories) == 2
        q1, h1 = seen_histories[0]
        q2, h2 = seen_histories[1]
        assert q1 == "第一问"
        assert q2 == "第二问"
        # 第二轮传给 planner 的历史应包含第一轮的 user/assistant 消息
        assert h2 is not None
        assert any(m["role"] == "user" and m["content"] == "第一问" for m in h2)
        assert any(m["role"] == "assistant" and m["content"] == "这是答案" for m in h2)

    @pytest.mark.asyncio
    async def test_explicit_history_is_used_when_provided(self):
        """显式传入 history 时应优先使用，而不是从 checkpoint 覆盖。"""
        from app import graph as G
        from app.services.agents import planner as p, retrieval as r
        from app.services.agents import critic as c, synthesizer as s

        seen: list[list | None] = []

        async def fake_plan(question, history=None):
            seen.append(history)
            return [SubQuery(query="子查询1", rationale="")]

        async def fake_retrieve(state, db):
            return {"retrieved_chunks": [], "current_query_index": 1}

        async def fake_critique(state):
            return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.9)}

        async def fake_synthesize(state):
            return {"answer": "答", "citations": [], "confidence_score": 0.5}

        explicit = [{"role": "user", "content": "上一轮问题"}]
        with patch.object(p.planner_agent, "plan", side_effect=fake_plan), \
             patch.object(r.retrieval_agent, "retrieve", side_effect=fake_retrieve), \
             patch.object(c.critic_agent, "critique", side_effect=fake_critique), \
             patch.object(s.synthesizer_agent, "synthesize", side_effect=fake_synthesize):
            await G._invoke_graph("本轮问题", object(), history=explicit, thread_id="t-explicit")

        assert seen and seen[0] == explicit


class TestThreadNamespaceIsolation:
    """F01：checkpointer 的 thread key 必须包含租户 + 用户，跨主体复用同一 raw id 不可寻址。"""

    @pytest.mark.asyncio
    async def test_same_raw_thread_id_is_isolated_by_owner(self):
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            await G._invoke_graph("第一问", object(), thread_id="shared", access_scope=SCOPE_OWNER_1)
            await G._invoke_graph("第二问", object(), thread_id="shared", access_scope=SCOPE_OWNER_2)

        assert len(seen) == 2
        # 用户 2 复用同一 raw thread_id，绝不能读到用户 1 的历史
        assert "第一问" not in _contents(seen[1][1]), (
            "跨用户复用了 checkpointer 会话：" + repr(seen[1][1])
        )
        assert "这是答案" not in _contents(seen[1][1])

    @pytest.mark.asyncio
    async def test_same_raw_thread_id_is_isolated_by_tenant(self):
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            await G._invoke_graph("第一问", object(), thread_id="shared", access_scope=SCOPE_OWNER_1)
            await G._invoke_graph("第二问", object(), thread_id="shared", access_scope=SCOPE_OTHER_TENANT)

        assert "第一问" not in _contents(seen[1][1]), (
            "跨租户复用了 checkpointer 会话：" + repr(seen[1][1])
        )

    @pytest.mark.asyncio
    async def test_same_owner_still_restores_history(self):
        """同一租户同一用户：多轮恢复照旧生效（隔离不能把正常多轮一起掐掉）。"""
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            await G._invoke_graph("第一问", object(), thread_id="shared", access_scope=SCOPE_OWNER_1)
            await G._invoke_graph("第二问", object(), thread_id="shared", access_scope=SCOPE_OWNER_1)

        assert "第一问" in _contents(seen[1][1])
        assert "这是答案" in _contents(seen[1][1])


class TestCheckpointerConfig:
    """F08：只启用进程内 InMemorySaver，配置里不再有「Postgres 已启用」的误导项。"""

    def test_build_checkpointer_returns_in_memory(self):
        from langgraph.checkpoint.memory import InMemorySaver

        from app.graph import _build_checkpointer

        assert isinstance(_build_checkpointer(), InMemorySaver)

    def test_build_checkpointer_logs_process_limits(self, caplog):
        from app import graph as G

        with caplog.at_level(logging.INFO):
            G._build_checkpointer()

        assert "仅当前进程" in caplog.text
        assert "多 worker" in caplog.text

    def test_settings_no_longer_expose_postgres_uri(self):
        from app.config import settings

        assert not hasattr(settings, "checkpoint_postgres_uri")


class TestHistoryBounded:
    """F14：checkpointer / 显式 history 进入编排前都必须被裁剪。"""

    @pytest.mark.asyncio
    async def test_many_turns_keep_last_8_messages(self):
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            for i in range(6):
                await G._invoke_graph(
                    f"第{i}问", object(), thread_id="trim-session", access_scope=SCOPE_OWNER_1
                )

        assert all(h is not None and len(h) <= 8 for _, h in seen)
        last = seen[-1][1]
        assert "第0问" not in _contents(last)     # 最早一轮被丢弃
        assert "第4问" in _contents(last)         # 上一轮仍保留

    @pytest.mark.asyncio
    async def test_long_history_is_bounded(self):
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        history = [{"role": "user", "content": "x" * 3000} for _ in range(10)]
        with _stub_agents(seen):
            await G._invoke_graph(
                "本轮", object(), history=history, thread_id="long-session",
                access_scope=SCOPE_OWNER_1,
            )

        received = seen[0][1]
        assert len(received) <= 8
        assert all(len(m["content"]) <= 2000 for m in received)
        assert sum(len(m["content"]) for m in received) <= 8000


class TestGraphBoundaryValidatesThreadId:
    """F01 / R1-1：graph 是唯一写 checkpointer 的地方，必须自己校验原始 thread_id。

    入口（REST 422 / MCP ToolError）只是第一道闸；直接调用 run_agentic_query、
    _invoke_graph、run_agentic_query_stream 的路径（脚本、内部调用、未来的新入口）
    只能靠 graph 这层兜住。空串同样必须报错——把它当成"没传"会静默换一个新的
    会话 key，调用方以为接上了旧会话，实际每次都是全新对话。
    """

    @pytest.mark.asyncio
    async def test_invoke_graph_rejects_illegal_thread_id(self):
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            with pytest.raises(ValueError) as exc:
                await G._invoke_graph("q", object(), thread_id="a:b", access_scope=SCOPE_OWNER_1)
        assert "thread_id" in str(exc.value)
        assert seen == [], "非法 id 不应进入编排"

    @pytest.mark.asyncio
    async def test_invoke_graph_rejects_empty_thread_id_without_faking_a_session(self, monkeypatch):
        """空串是非法值，不能被 `or uuid4()` 吞成一个新会话。"""
        from app import graph as G

        touched: list[str] = []

        async def spy_load(thread_id):
            touched.append(f"load:{thread_id}")
            return []

        async def spy_save(thread_id, history, question, answer):
            touched.append(f"save:{thread_id}")

        monkeypatch.setattr(G, "_load_session_history", spy_load)
        monkeypatch.setattr(G, "_save_session_turn", spy_save)

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            with pytest.raises(ValueError) as exc:
                await G._invoke_graph("q", object(), thread_id="", access_scope=SCOPE_OWNER_1)

        assert "thread_id" in str(exc.value)
        assert touched == [], f"空 thread_id 不应读写任何会话：{touched}"
        assert seen == []

    @pytest.mark.asyncio
    async def test_stream_rejects_illegal_thread_id(self):
        from app import graph as G

        with pytest.raises(ValueError):
            async for _ in G.run_agentic_query_stream(
                "q", object(), thread_id="", access_scope=SCOPE_OWNER_1
            ):
                pass

    @pytest.mark.asyncio
    async def test_no_thread_id_still_creates_an_ephemeral_session(self):
        """没传（None）才是"自动生成一次性会话"，这条既有语义不能被上面的收紧改掉。"""
        from app import graph as G

        seen: list[tuple[str, list | None]] = []
        with _stub_agents(seen):
            await G._invoke_graph("q", object(), thread_id=None, access_scope=SCOPE_OWNER_1)
        assert len(seen) == 1


class TestThreadIdValidation:
    """F01：thread_id 只允许安全字符，`:` 是命名空间分隔符，必须禁止。"""

    @pytest.mark.parametrize(
        "bad",
        ["", "a:b", "tenant:u1:t", "x" * 129, "含中文", "with space", "semi;colon"],
    )
    def test_validate_thread_id_rejects_illegal_values(self, bad):
        from app.thread_ids import validate_thread_id

        with pytest.raises(ValueError) as exc:
            validate_thread_id(bad)
        assert "thread_id" in str(exc.value)

    @pytest.mark.parametrize("good", ["t-123", "abc_DEF.9", "x" * 128, "0"])
    def test_validate_thread_id_accepts_legal_values(self, good):
        from app.thread_ids import validate_thread_id

        assert validate_thread_id(good) is None

    def test_scoped_thread_id_is_anonymous_in_demo_mode(self):
        from app.access import AccessScope
        from app.thread_ids import scoped_thread_id

        assert scoped_thread_id("t", None) == "anonymous:t"
        assert scoped_thread_id("t", AccessScope()) == "anonymous:t"

    def test_scoped_thread_id_without_owner_is_anonymous(self):
        from app.thread_ids import scoped_thread_id

        assert scoped_thread_id(
            "t", {"tenant_id": "tenant-a", "owner_id": None, "is_admin": True, "demo_mode": False}
        ) == "anonymous:t"

    @pytest.mark.parametrize("bad", ["a:b", "", "with space", "x" * 129, "含中文"])
    def test_scoped_thread_id_rejects_illegal_values(self, bad):
        """拼接函数自身必须校验。

        graph 是唯一写 checkpointer 的地方，任何绕过入口（直接调 run_agentic_query /
        _invoke_graph）的路径都只能靠这里兜住；否则非法 id 会直接变成 thread key。
        """
        from app.thread_ids import scoped_thread_id

        with pytest.raises(ValueError):
            scoped_thread_id(bad, None)
        with pytest.raises(ValueError):
            scoped_thread_id(
                bad, {"tenant_id": "t", "owner_id": 1, "is_admin": False, "demo_mode": False}
            )

    def test_scoped_thread_id_uses_tenant_and_owner(self):
        from app.access import AccessScope
        from app.thread_ids import scoped_thread_id

        scope = AccessScope("tenant-a", owner_id=7, is_admin=False, demo_mode=False)
        assert scoped_thread_id("t-9", scope) == "tenant-a:u7:t-9"

    def test_tenant_segment_is_sanitized(self):
        from app.thread_ids import scoped_thread_id

        assert scoped_thread_id(
            "t", {"tenant_id": "acme:prod/eu", "owner_id": 3, "demo_mode": False}
        ) == "acme_prod_eu:u3:t"

    def test_search_request_rejects_illegal_thread_id(self):
        from app.schemas.query import SearchRequest

        with pytest.raises(ValidationError):
            SearchRequest(question="q", thread_id="tenant:user:1")

    def test_rest_chat_returns_422_for_illegal_thread_id(self):
        """REST 入口必须在校验层拦住，而不是把带 `:` 的 id 塞进 checkpointer。"""
        from fastapi.testclient import TestClient

        from app import app as fastapi_app

        client = TestClient(fastapi_app)
        resp = client.post(
            "/api/search/chat",
            json={"question": "q", "thread_id": "tenant:user:1"},
        )
        assert resp.status_code == 422, resp.text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
