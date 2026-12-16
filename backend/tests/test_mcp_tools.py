"""MCP 工具端到端测试：走 `mcp.call_tool()` 真实调用路径，打桩掉 LLM / DB / Embedding。

## 为什么要有这一层

`tests/test_mcp.py` 只断言「四个工具注册了、描述非空」，属于元数据检查——
工具**函数体**里的取数、格式化、截断、异常类型全都没被覆盖。而工具体正是外部
Agent 真正执行的部分，一旦格式化字符串写错或异常类型给错，注册测试依然全绿。

本文件用打桩把重依赖替换掉，从而在无 Postgres / 无 LLM / 无 embedding 模型的
前提下，把四个工具**完整跑通**并断言送到客户端的文本。

## 关键设计：入参校验必须抛 `ToolError` 而不是 `ValueError`

2026-09-22 走真实 stdio 链路实测发现的缺陷：MCP SDK 把工具异常分两类——

| 抛出的异常 | 客户端 `content` 收到 |
|---|---|
| `ToolError` / `ResourceError` | **异常原文**（预期内失败，模型能读到并自我修正） |
| 其它任何异常（含 `ValueError`） | 仅 `Error executing tool <name>`，**原文只留在服务端日志** |

原先四个工具的长度校验都写 `raise ValueError("query 过长（>2000 字符），请精简后重试")`，
本意是让调用方模型读到提示后自行缩短重试，实测客户端却只拿到
`Error executing tool hybrid_search` —— 提示完全没传出去，模型拿到死胡同错误。

依据：`mcp/server/mcpserver/tools/base.py` 的 except 分支（`ToolError` 保消息、
`except Exception` 丢消息）与 `exceptions.py` 中 `ToolError` 的 docstring。
下面 `TestWireLevelValidationMessage` 用真子进程守住这条链路。
"""
import json
import sys

import pytest
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

import app.mcp_server as ms
from app.mcp_server import mcp
from tests.fakes import FakeResult, make_user
from tests.stdio_session import StdioSession


# ── 打桩替身 ──────────────────────────────────────────────


class _FakeSession:
    """AsyncSession 替身：按 SQL 文本区分 documents / chunks 计数，其余查询返回预设行。"""

    def __init__(self, doc_count=7, chunk_count=13):
        self.doc_count = doc_count
        self.chunk_count = chunk_count

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def execute(self, query):
        sql = str(query).lower()
        if "documents" in sql:
            return _ScalarResult(self.doc_count)
        if "chunks" in sql:
            return _ScalarResult(self.chunk_count)
        return FakeResult()


class _ScalarResult:
    def __init__(self, value):
        self._value = value

    def scalar_one(self):
        return self._value

    def scalar_one_or_none(self):
        return self._value

    def scalar(self):
        return self._value


def _patch_session(monkeypatch, **kwargs):
    """把 app.mcp_server 里的 AsyncSessionLocal 换成返回替身的工厂。"""
    monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _FakeSession(**kwargs))


class _FakeChunk:
    """检索结果替身（HybridRetriever.RetrievalResult 的鸭子类型）。"""

    def __init__(self, i, score, content, title, section=""):
        self.chunk_id = i
        self.content = content
        self.document_id = i
        self.document_title = title
        self.metadata = {"section": section} if section else {}
        self.final_score = score


class _FakeEmbedding:
    def __init__(self):
        self.calls = []

    def embed_query(self, query):
        self.calls.append(query)
        return [0.1] * 8


class _FakeRetriever:
    """记录调用参数，返回预设结果，便于断言 top_k 截断与格式化。"""

    def __init__(self, results=None):
        self.results = results if results is not None else []
        self.calls = []

    async def hybrid_search(
        self, query, query_embedding, db, top_k=5, access_scope=None, filters=None
    ):
        self.calls.append({"query": query, "top_k": top_k, "embedding_len": len(query_embedding)})
        return self.results


def _text(result) -> str:
    """CallToolResult → 客户端实际读到的文本（多条 content 拼接）。"""
    return "\n".join(c.text for c in result.content)


# ── 四个工具的正常路径 ────────────────────────────────────


class TestToolHappyPaths:
    async def test_knowledge_base_stats_reports_doc_and_chunk_counts(self, monkeypatch):
        _patch_session(monkeypatch, doc_count=7, chunk_count=13)
        result = await mcp.call_tool("knowledge_base_stats", {})
        assert result.is_error is False
        assert _text(result) == "文档数: 7\n分片数: 13"

    async def test_hybrid_search_formats_hits_with_title_section_and_score(self, monkeypatch):
        fake_embedding = _FakeEmbedding()
        fake_retriever = _FakeRetriever([
            _FakeChunk(1, 0.91234, "第一段证据内容", "年度报告", "1.2 营收"),
            _FakeChunk(2, 0.5, "第二段证据内容", "技术白皮书"),
        ])
        monkeypatch.setattr("app.services.embedding.embedding_service", fake_embedding)
        monkeypatch.setattr("app.services.retriever.retriever", fake_retriever)
        _patch_session(monkeypatch)

        result = await mcp.call_tool("hybrid_search", {"query": "营收情况", "top_k": 3})

        assert result.is_error is False
        text = _text(result)
        assert "[1] 《年度报告》 - 1.2 营收  (score=0.9123)" in text
        assert "第一段证据内容" in text
        # 无 section 时不应出现多余的 " - "
        assert "[2] 《技术白皮书》  (score=0.5000)" in text
        assert fake_retriever.calls == [
            {"query": "营收情况", "top_k": 3, "embedding_len": 8}
        ]

    @pytest.mark.parametrize(
        "requested, expected",
        [(999, 20), (0, 1), (-5, 1), (20, 20), (1, 1)],
    )
    async def test_hybrid_search_clamps_top_k(self, monkeypatch, requested, expected):
        fake_retriever = _FakeRetriever()
        monkeypatch.setattr("app.services.embedding.embedding_service", _FakeEmbedding())
        monkeypatch.setattr("app.services.retriever.retriever", fake_retriever)
        _patch_session(monkeypatch)

        await mcp.call_tool("hybrid_search", {"query": "q", "top_k": requested})
        assert fake_retriever.calls[0]["top_k"] == expected

    async def test_hybrid_search_without_hits_returns_placeholder(self, monkeypatch):
        fake_retriever = _FakeRetriever([])
        monkeypatch.setattr("app.services.embedding.embedding_service", _FakeEmbedding())
        monkeypatch.setattr("app.services.retriever.retriever", fake_retriever)
        _patch_session(monkeypatch)

        result = await mcp.call_tool("hybrid_search", {"query": "没有命中的问题"})
        assert _text(result) == "（未检索到相关内容）"

    async def test_agentic_search_includes_confidence_trace_and_citations(self, monkeypatch):
        captured = {}

        async def fake_run_agentic_query(
            question, db, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            captured.update(
                question=question, thread_id=thread_id,
                access_scope=access_scope, top_k=top_k,
            )
            return {
                "answer": "营收同比增长 12%。[1]",
                "citations": [
                    {"document_title": "年度报告", "section": "1.2 营收"},
                    {"document_title": "技术白皮书"},
                ],
                "trace": {"iterations": 2, "chunks_retrieved": 5},
                "confidence_score": 0.87,
            }

        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)
        _patch_session(monkeypatch)

        result = await mcp.call_tool(
            "agentic_search", {"question": "营收如何", "thread_id": "t-123", "top_k": 3}
        )

        assert result.is_error is False
        text = _text(result)
        assert "营收同比增长 12%。[1]" in text
        assert "（置信度 0.87，迭代 2 轮，检索 5 个分片）" in text
        assert "[1] 《年度报告》 - 1.2 营收" in text
        assert "[2] 《技术白皮书》" in text
        # F01：MCP 只做校验与透传，会话命名空间统一在 graph 层拼接
        assert captured["question"] == "营收如何"
        assert captured["thread_id"] == "t-123"
        assert captured["access_scope"] is not None, "access_scope 必须在调用 graph 前解析出来"
        # F12：top_k 必须透传到 graph
        assert captured["top_k"] == 3

    async def test_agentic_search_without_citations_omits_citation_block(self, monkeypatch):
        async def fake_run_agentic_query(
            question, db, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            return {"answer": "抱歉，知识库中没有相关信息。", "citations": [],
                    "trace": {}, "confidence_score": 0.0}

        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)
        _patch_session(monkeypatch)

        result = await mcp.call_tool("agentic_search", {"question": "无关问题"})
        text = _text(result)
        assert "引用来源：" not in text
        assert "（置信度 0.00，迭代 0 轮，检索 0 个分片）" in text

    async def test_generate_report_returns_markdown_body(self, monkeypatch):
        captured = {}

        async def fake_run_agentic_report(topic, depth, db, access_scope=None, filters=None):
            captured.update(topic=topic, depth=depth)
            return {"answer": "# 调研报告\n\n## 摘要\n..."}

        monkeypatch.setattr("app.graph.run_agentic_report", fake_run_agentic_report)
        _patch_session(monkeypatch)

        result = await mcp.call_tool("generate_report", {"topic": "大模型评测", "depth": 4})
        assert _text(result).startswith("# 调研报告")
        assert captured == {"topic": "大模型评测", "depth": 4}

    @pytest.mark.parametrize("requested, expected", [(0, 1), (9, 5), (5, 5), (2, 2)])
    async def test_generate_report_clamps_depth(self, monkeypatch, requested, expected):
        captured = {}

        async def fake_run_agentic_report(topic, depth, db, access_scope=None, filters=None):
            captured["depth"] = depth
            return {"answer": "x"}

        monkeypatch.setattr("app.graph.run_agentic_report", fake_run_agentic_report)
        _patch_session(monkeypatch)

        await mcp.call_tool("generate_report", {"topic": "t", "depth": requested})
        assert captured["depth"] == expected


# ── 入参校验：必须是 ToolError（消息要能到模型手里）──────


class TestInputValidationIsAnticipatedFailure:
    """校验失败必须是 `ToolError` 子类、但**不是** `UnexpectedToolError`。

    区分这两者不是咬文嚼字：只有 `ToolError` 的原文会进 `content`。
    若有人把 `ToolError` 改回 `ValueError`，这里会立刻红。
    """

    @pytest.mark.parametrize(
        "tool, args, expected_fragment",
        [
            ("hybrid_search", {"query": "x" * 3000}, "query 过长"),
            ("generate_report", {"topic": "t" * 600}, "topic 过长"),
            ("agentic_search", {"question": "q", "thread_id": "t" * 200}, "thread_id 过长"),
            ("agentic_search", {"question": "q" * 3000}, "question 过长"),
        ],
    )
    async def test_overlong_arguments_raise_tool_error_with_message(
        self, tool, args, expected_fragment
    ):
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool(tool, args)

        assert not isinstance(excinfo.value, UnexpectedToolError), (
            "被当成 crash 了：消息不会传给客户端，模型无法自我修正"
        )
        assert expected_fragment in str(excinfo.value)

    async def test_unknown_tool_is_a_tool_error(self):
        with pytest.raises(ToolError):
            await mcp.call_tool("definitely_not_a_tool", {})

    async def test_length_limits_match_documented_values(self):
        """上限值本身也要被测到（改小会让正常用例误伤，改大等于放开注入面）。"""
        from app.thread_ids import MAX_THREAD_ID_CHARS

        assert ms._MAX_QUERY_CHARS == 2000
        assert ms._MAX_TOPIC_CHARS == 500
        assert MAX_THREAD_ID_CHARS == 128

    async def test_query_at_exact_limit_is_accepted(self, monkeypatch):
        """边界：恰好等于上限应当放行（长度判断是 > 而非 >=）。"""
        fake_retriever = _FakeRetriever()
        monkeypatch.setattr("app.services.embedding.embedding_service", _FakeEmbedding())
        monkeypatch.setattr("app.services.retriever.retriever", fake_retriever)
        _patch_session(monkeypatch)

        result = await mcp.call_tool(
            "hybrid_search", {"query": "x" * ms._MAX_QUERY_CHARS}
        )
        assert result.is_error is False


# ── ctx 注入与 thread_id 归属隔离 ─────────────────────────


class _StubRequest:
    def __init__(self, headers):
        self.headers = headers


class _StubRequestContext:
    """构造真实 `Context` 用的请求上下文替身（Context.headers 会读 .request.headers）。"""

    def __init__(self, headers):
        self.request = _StubRequest(headers)


class _StubCtx:
    """`_caller_user` 的最小鸭子类型：它只用到 ctx.headers 这一个能力。"""

    def __init__(self, headers):
        self.headers = headers


class _RaisingHeadersContext:
    """模拟 stdio 传输：SDK 在无请求上下文时让 ctx.headers 抛 ValueError。"""

    @property
    def headers(self):
        raise ValueError("Context is not available outside of a request")


class TestContextParameterNotExposed:
    """ctx 是 SDK 的注入参数，绝不能出现在工具的输入参数表里。

    否则客户端会看到一个它无法也不该填的 ctx 字段，模型还可能试图去编造它。
    SDK 的 `find_context_parameter` 需要能识别注解（含 `Context | None` 的
    Union 形式）——本用例守住这一点，注解写错会立刻红。
    """

    async def test_agentic_search_schema_excludes_ctx(self):
        tools = await mcp.list_tools()
        tool = next(t for t in tools if t.name == "agentic_search")
        props = set(tool.input_schema.get("properties", {}))
        assert "ctx" not in props, f"ctx 泄漏进参数表：{sorted(props)}"
        # F12：top_k 是新增的可选参数，ctx 仍绝不能出现在 schema 里
        # F29：filters 是新增的可选元数据过滤参数
        assert props == {"question", "thread_id", "top_k", "filters"}

    async def test_other_tools_have_no_ctx_leak(self):
        tools = await mcp.list_tools()
        for tool in tools:
            assert "ctx" not in tool.input_schema.get("properties", {}), tool.name


class TestCallerIdentityResolution:
    """`_caller_user` / `_caller_scope` 的退化路径：宁可为 None / 抛 ToolError，也不放行到别人数据。

    F01 之后会话命名空间下沉到 graph 层，MCP 不再自己拼前缀；但「谁在调用」这条
    安全链路必须原样保留 —— 它是 access_scope 的唯一来源，数据隔离全靠它。
    """

    async def test_no_context_is_none(self):
        assert await ms._caller_user(None, None) is None

    async def test_missing_headers_is_none(self):
        assert await ms._caller_user(_StubCtx({}), None) is None

    async def test_stdio_transport_is_none(self):
        """stdio 下 ctx.headers 抛 ValueError，必须被吞掉而不是让工具崩成 500。"""
        assert await ms._caller_user(_RaisingHeadersContext(), None) is None

    async def test_non_bearer_authorization_is_none(self):
        ctx = _StubCtx({"authorization": "Basic YWJjOmRlZg=="})
        assert await ms._caller_user(ctx, None) is None

    async def test_valid_token_resolves_user(self, monkeypatch):
        async def fake_user_from_token(token, db):
            assert token == "good-token"
            return make_user(username="alice", user_id=1)

        monkeypatch.setattr(ms, "user_from_token", fake_user_from_token)
        user = await ms._caller_user(_StubCtx({"authorization": "Bearer good-token"}), None)
        assert user is not None
        assert user.username == "alice"

    async def test_rejected_token_falls_back_to_none(self, monkeypatch):
        from fastapi import HTTPException

        async def fake_user_from_token(token, db):
            raise HTTPException(status_code=401, detail="用户不存在或已停用")

        monkeypatch.setattr(ms, "user_from_token", fake_user_from_token)
        assert await ms._caller_user(_StubCtx({"authorization": "Bearer revoked"}), None) is None

    async def test_header_lookup_is_case_insensitive(self, monkeypatch):
        """不同传输给的大小写不一致（Starlette 小写 / 某些客户端首字母大写）。"""

        async def fake_user_from_token(token, db):
            return make_user(username="bob", user_id=2)

        monkeypatch.setattr(ms, "user_from_token", fake_user_from_token)
        user = await ms._caller_user(_StubCtx({"Authorization": "Bearer t"}), None)
        assert user is not None
        assert user.username == "bob"

    async def test_auth_disabled_scope_is_demo_admin(self, monkeypatch):
        monkeypatch.setattr(ms.settings, "auth_enabled", False)
        scope = await ms._caller_scope(None, None)
        assert scope.demo_mode is True
        assert scope.tenant_id == "default"

    async def test_auth_enabled_without_identity_is_tool_error(self, monkeypatch):
        """auth 开 + 认不出调用方：必须拒（fail-closed），不能退化成默认租户管理员。"""
        monkeypatch.setattr(ms.settings, "auth_enabled", True)
        with pytest.raises(ToolError):
            await ms._caller_scope(None, None)

    @pytest.mark.parametrize(
        "role, expected_admin",
        [("analyst", False), ("admin", True), ("superadmin", True)],
    )
    async def test_scope_admin_flag_covers_both_admin_roles(
        self, monkeypatch, role, expected_admin
    ):
        """F02：租户管理员与平台超管都能读本租户全量数据（超管不因此绕过租户隔离）。"""
        monkeypatch.setattr(ms.settings, "auth_enabled", True)

        async def fake_user_from_token(token, db):
            return make_user(username="u", role=role, user_id=1, tenant_id="tenant-a")

        monkeypatch.setattr(ms, "user_from_token", fake_user_from_token)
        scope = await ms._caller_scope(_StubCtx({"authorization": "Bearer t"}), None)
        assert scope.is_admin is expected_admin
        assert scope.tenant_id == "tenant-a"


class _UserResult:
    def __init__(self, user):
        self._user = user

    def scalar_one_or_none(self):
        return self._user

    def scalar_one(self):
        return self._user

    def scalar(self):
        return 0


class _UserSession:
    """给 user_from_token 用的会话替身：查库恒返回预设用户。"""

    def __init__(self, user):
        self.user = user

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def execute(self, _query):
        return _UserResult(self.user)

    async def close(self):
        return None


class TestThreadIdPassthrough:
    """F01：MCP 不再自己拼归属前缀，只做格式校验，把**原始** thread_id 交给 graph。

    「不同用户落到不同 checkpointer key」由 graph 级用例证明
    （tests/test_checkpointer.py::TestThreadNamespaceIsolation）；这里守住两件事：
    MCP 传下去的是原始 id（前缀只在一处拼接），且解析出的 owner 确实随调用方变化。

    走**真实 HTTP + 真实挂载点**（/mcp/），因为要验证的正是
    「HTTP 请求头 → Context.headers → access_scope」这条只有 HTTP 传输才存在的链路。
    """

    @staticmethod
    def _parse_sse_json(text: str) -> dict:
        """从 `event: message\\ndata: {...}` 里取出 JSON-RPC 消息。"""
        for line in text.splitlines():
            if line.startswith("data:"):
                return json.loads(line[5:].strip())
        return json.loads(text)

    @staticmethod
    def _call_agentic_search(client, token: str, thread_id: str) -> dict:
        init = client.post("/mcp/", json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "pytest", "version": "0"}},
        }, headers={"Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}"})
        assert init.status_code == 200, init.text
        session_id = init.headers["mcp-session-id"]

        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "mcp-session-id": session_id,
            "Authorization": f"Bearer {token}",
        }
        client.post("/mcp/", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                    headers=headers)
        resp = client.post("/mcp/", json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "agentic_search",
                       "arguments": {"question": "营收如何", "thread_id": thread_id}},
        }, headers=headers)
        assert resp.status_code == 200, resp.text
        return TestThreadIdPassthrough._parse_sse_json(resp.text)

    def test_raw_thread_id_and_caller_scope_reach_the_graph(
        self, monkeypatch, fresh_app
    ):
        from fastapi.testclient import TestClient

        from app.security import create_access_token

        seen: list[dict] = []

        async def fake_run_agentic_query(
            question, db, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            seen.append({
                "thread_id": thread_id,
                "owner_id": getattr(access_scope, "owner_id", None),
                "tenant_id": getattr(access_scope, "tenant_id", None),
            })
            return {"answer": "ok", "citations": [], "trace": {}, "confidence_score": 1.0}

        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)

        with TestClient(fresh_app, base_url="http://127.0.0.1:8000") as client:
            # 进 lifespan 之后再开鉴权：fresh_app 的 lifespan 在 auth 开启时会做
            # 启动护栏 + 种子管理员（要连真库），那不是本用例要验证的东西。
            monkeypatch.setattr(ms.settings, "auth_enabled", True)

            # alice 用 thread_id="shared" 提问
            monkeypatch.setattr(ms, "AsyncSessionLocal",
                                lambda: _UserSession(make_user(username="alice", user_id=1)))
            token_a = create_access_token("alice", "analyst", token_version=0)
            result_a = self._call_agentic_search(client, token_a, "shared")
            assert result_a["result"]["isError"] is False

            # bob 用同一个 thread_id="shared" 提问
            monkeypatch.setattr(ms, "AsyncSessionLocal",
                                lambda: _UserSession(make_user(username="bob", user_id=2)))
            token_b = create_access_token("bob", "analyst", token_version=0)
            result_b = self._call_agentic_search(client, token_b, "shared")
            assert result_b["result"]["isError"] is False

        assert [c["thread_id"] for c in seen] == ["shared", "shared"], (
            "MCP 必须传原始 thread_id（前缀由 graph 统一拼接），实际：" + repr(seen)
        )
        assert [c["owner_id"] for c in seen] == [1, 2], (
            "调用方身份必须解析成不同 owner_id，实际：" + repr(seen)
        )

    async def test_raw_thread_id_passed_through_with_resolved_scope(self, monkeypatch):
        """进程内路径：用 stub ctx 让主体解析到具体用户，验证透传 + scope 归属。"""

        async def fake_user_from_token(token, db):
            return make_user(username="carol", user_id=9, tenant_id="tenant-c")

        captured = {}

        async def fake_run_agentic_query(
            question, db, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            captured["thread_id"] = thread_id
            captured["scope"] = access_scope
            return {"answer": "ok", "citations": [], "trace": {}, "confidence_score": 1.0}

        monkeypatch.setattr(ms, "user_from_token", fake_user_from_token)
        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)
        monkeypatch.setattr(ms.settings, "auth_enabled", True)
        _patch_session(monkeypatch)

        real_ctx = Context(
            mcp_server=mcp,
            request_context=_StubRequestContext({"authorization": "Bearer carol-token"}),
        )
        await mcp.call_tool(
            "agentic_search", {"question": "q", "thread_id": "t-9"}, context=real_ctx
        )
        assert captured["thread_id"] == "t-9"
        assert captured["scope"].owner_id == 9
        assert captured["scope"].tenant_id == "tenant-c"

    async def test_omitting_thread_id_stays_stateless(self, monkeypatch):
        """不传 thread_id 时不应凭空造出一个会话 key（保持单轮无状态语义）。"""
        captured = {}

        async def fake_run_agentic_query(
            question, db, thread_id=None, access_scope=None, top_k=5, filters=None
        ):
            captured["thread_id"] = thread_id
            return {"answer": "ok", "citations": [], "trace": {}, "confidence_score": 1.0}

        monkeypatch.setattr("app.graph.run_agentic_query", fake_run_agentic_query)
        _patch_session(monkeypatch)

        await mcp.call_tool("agentic_search", {"question": "q"})
        assert captured["thread_id"] is None

    @pytest.mark.parametrize("bad", ["a:b", "tenant:u1:t", "with space", "x" * 129])
    async def test_illegal_thread_id_is_rejected_as_tool_error(self, bad):
        """F01：非法 thread_id（含命名空间分隔符 `:`）必须被拒，且消息能到模型手里。"""
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool("agentic_search", {"question": "q", "thread_id": bad})
        assert "thread_id" in str(excinfo.value)


class TestMCPTransportSecurity:
    """DNS rebinding 白名单：必须显式接管，否则部署到真实域名后 /mcp 全线 421。

    `streamable_http_app` 只在 `transport_security is None` 且 host 是本机时自动开启
    防护，内置白名单写死 `["127.0.0.1:*", "localhost:*", "[::1]:*"]`。本类守住三件事：
      1. 白名单来自配置（MCP_ALLOWED_HOSTS），不是 SDK 硬编码；
      2. 非白名单 Host 确实被 421 挡住（防护真的生效）；
      3. 白名单模式带 `:*`，所以「无端口的本机 Host」也会被拒 —— 这是个容易踩的坑，
         用例把它固定下来，以免有人误以为 Host: localhost 就能用。
    """

    def test_settings_defaults_cover_localhost_with_port(self):
        sec = ms.get_transport_security()
        assert sec.enable_dns_rebinding_protection is True
        assert "127.0.0.1:*" in sec.allowed_hosts
        assert "localhost:*" in sec.allowed_hosts
        assert "[::1]:*" in sec.allowed_hosts

    def test_allowlist_comes_from_config(self, monkeypatch):
        monkeypatch.setattr(ms.settings, "mcp_allowed_hosts", "rag.example.com, 10.0.0.5:*")
        monkeypatch.setattr(ms.settings, "mcp_allowed_origins", "https://rag.example.com")
        sec = ms.get_transport_security()
        assert sec.allowed_hosts == ["rag.example.com", "10.0.0.5:*"]
        assert sec.allowed_origins == ["https://rag.example.com"]

    def test_blank_entries_are_dropped(self, monkeypatch):
        monkeypatch.setattr(ms.settings, "mcp_allowed_hosts", " a , ,b,  ")
        assert ms.get_transport_security().allowed_hosts == ["a", "b"]

    @pytest.mark.parametrize(
        "base_url, expected_status",
        [
            ("http://127.0.0.1:8000", None),      # 白名单命中：不是 421
            ("http://localhost:8000", None),      # 白名单命中
            ("http://evil.example.com", 421),     # 非白名单 Host 被拒
            ("http://127.0.0.1", 421),            # 坑：模式带 :*，无端口也拒
        ],
    )
    def test_host_allowlist_is_enforced(self, fresh_app, base_url, expected_status):
        from fastapi.testclient import TestClient

        with TestClient(fresh_app, base_url=base_url) as client:
            resp = client.post("/mcp/", json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "clientInfo": {"name": "pytest", "version": "0"}},
            }, headers={"Accept": "application/json, text/event-stream",
                        "Content-Type": "application/json"})

        if expected_status is None:
            assert resp.status_code != 421, f"{base_url} 不应被 DNS rebinding 防护拒绝"
        else:
            assert resp.status_code == expected_status, (
                f"{base_url} 期望 {expected_status}，实际 {resp.status_code}"
            )


# ── 真子进程：守住「消息确实送达客户端」这条线 ─────────────


class TestWireLevelValidationMessage:
    """纯进程内断言无法覆盖 SDK 的异常→content 映射，必须走真实 stdio。

    这条用例就是 2026-09-22 那个缺陷的永久守门人：当时工具写 `ValueError`，
    进程内 `except ValueError` 的断言会通过，但客户端实际只收到
    `Error executing tool hybrid_search`。
    """

    def _call_over_stdio(self, name: str, arguments: dict) -> dict:
        """真实 stdio 下一次 tools/call，返回 id=2 的响应。

        逐条交互（initialize 拿到响应后再发 initialized + tools/call），
        而非一次性灌 stdin —— 后者有 EOF 取消竞态，详见 tests/stdio_session.py。
        """
        with StdioSession([sys.executable, "-m", "app.mcp_server"]) as session:
            session.send({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "clientInfo": {"name": "pytest-wire-guard", "version": "0"}},
            })
            session.wait_for_id(1)
            session.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            session.send({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            })
            msg = session.wait_for_id(2)

        assert session.proc.returncode == 0, session.stderr_text
        return msg

    @pytest.mark.subprocess
    def test_overlong_query_message_reaches_the_client(self):
        msg = self._call_over_stdio("hybrid_search", {"query": "x" * 3000})
        result = msg["result"]
        assert result["isError"] is True, "超长输入应返回 isError 结果而不是协议错误"
        text = "".join(c.get("text", "") for c in result["content"])
        assert "query 过长" in text, (
            f"校验提示没送达客户端（模型会拿到死胡同错误），实际 content={text!r}"
        )
        assert "请精简后重试" in text

    @pytest.mark.subprocess
    def test_overlong_topic_message_reaches_the_client(self):
        msg = self._call_over_stdio("generate_report", {"topic": "t" * 600})
        text = "".join(c.get("text", "") for c in msg["result"]["content"])
        assert "topic 过长" in text
