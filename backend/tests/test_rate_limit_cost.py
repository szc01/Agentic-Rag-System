"""F32：通用限流器、每用户配额、单次成本上限与入库重试抖动的回归测试。

全部用内存 fake / 假 LLM 打桩，不依赖真实 Redis / PostgreSQL / 模型；
Redis 相关用例通过注入 fake 客户端验证跨实例共享与失败降级。
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import settings


# ── 测试替身 ──────────────────────────────────────────────


class FakeRedis:
    """最小 Redis ZSET 替身，供两个限流器实例共享同一份数据。"""

    def __init__(self):
        self.zsets: dict[str, dict[str, float]] = {}

    def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        z = self.zsets.get(key)
        if not z:
            return 0
        removed = [m for m, s in z.items() if min_score <= s <= max_score]
        for m in removed:
            del z[m]
        return len(removed)

    def zcard(self, key: str) -> int:
        return len(self.zsets.get(key, {}))

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        z = self.zsets.setdefault(key, {})
        for member, score in mapping.items():
            z[member] = score
        return len(mapping)

    def expire(self, key: str, seconds: int) -> bool:
        return True

    def delete(self, *keys: str) -> int:
        count = 0
        for key in keys:
            if key in self.zsets:
                del self.zsets[key]
                count += 1
        return count

    def zrange(self, key: str, start: int, end: int, withscores: bool = False):
        z = self.zsets.get(key, {})
        ordered = sorted(z.items(), key=lambda item: item[1])
        sliced = ordered[start:] if end == -1 else ordered[start : end + 1]
        if withscores:
            return [(m, s) for m, s in sliced]
        return [m for m, _ in sliced]

    def scan_iter(self, match: str = "*"):
        import fnmatch

        for key in list(self.zsets):
            if fnmatch.fnmatch(key, match):
                yield key


class FailingRedis:
    """所有读写都失败，用于验证回退内存且只告警一次。"""

    def __init__(self):
        self.calls = 0

    def _boom(self, *_args, **_kwargs):
        self.calls += 1
        raise ConnectionError("redis down")

    zremrangebyscore = _boom
    zcard = _boom
    zadd = _boom
    expire = _boom
    delete = _boom
    zrange = _boom
    scan_iter = _boom


class _Clock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


class _StubCtx:
    def __init__(self, headers=None):
        self.headers = headers or {}


class _StdioCtx:
    @property
    def headers(self):
        raise ValueError("Context is not available outside of a request")


class _FakeLLM:
    """返回带大 usage_metadata 的响应，用于成本预算测试。"""

    def __init__(self, prompt_tokens: int = 1_000_000, completion_tokens: int = 0):
        self.calls = 0
        self.response = SimpleNamespace(
            content="ok",
            usage_metadata={
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
            },
        )

    async def ainvoke(self, _messages):
        self.calls += 1
        return self.response

    async def astream(self, _messages):
        self.calls += 1
        yield self.response


class _UsageRecordingLLM(_FakeLLM):
    """记录每次真正进入底层 LLM 时是否存在 usage 上下文及当时累计成本。"""

    def __init__(self, prompt_tokens: int = 1_000_000, completion_tokens: int = 0):
        super().__init__(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        self.usage_ctx_present: list[bool] = []
        self.cost_seen: list[float] = []

    async def ainvoke(self, _messages):
        from app.usage import _current_usage, current_usage_cost_cny

        self.usage_ctx_present.append(_current_usage.get() is not None)
        self.cost_seen.append(current_usage_cost_cny())
        self.calls += 1
        return self.response


def _search_result() -> dict:
    return {
        "answer": "a",
        "citations": [],
        "confidence_score": 0.5,
        "citation_valid": True,
        "trace": {},
        "latency_ms": 1,
        "query_log_id": 1,
        "usage": {},
    }


# ── 1. 通用限流器（内存 / Redis 共享 / 失败降级）──────────────


class TestGenericRateLimiter:
    def test_memory_sliding_window_and_retry_after(self):
        from app.rate_limit import SlidingWindowLimiter

        clock = _Clock(100.0)
        limiter = SlidingWindowLimiter(
            max_events=2, window_s=10.0, max_keys=10, time_source=clock
        )
        assert limiter.hit("k").allowed is True
        assert limiter.hit("k").allowed is True
        blocked = limiter.hit("k")
        assert blocked.allowed is False
        assert 0 < blocked.retry_after <= 10.0
        assert limiter.is_blocked("k") is True
        assert 0 < limiter.retry_after("k") <= 10.0
        clock.now += 10.1
        assert limiter.is_blocked("k") is False
        assert limiter.hit("k").allowed is True

    def test_memory_store_is_bounded(self):
        from app.rate_limit import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(max_failures=5, window_s=60.0, max_keys=5)
        for i in range(200):
            limiter.record_failure(f"ip:1.2.3.4:user{i}")
        assert len(limiter) <= 5

    def test_fake_redis_shared_across_limiter_instances(self):
        from app.rate_limit import SlidingWindowLimiter

        fake = FakeRedis()
        clock = _Clock(500.0)
        l1 = SlidingWindowLimiter(
            max_events=2, window_s=30.0, max_keys=10,
            redis_client=fake, key_prefix="rl:test:", time_source=clock,
        )
        l2 = SlidingWindowLimiter(
            max_events=2, window_s=30.0, max_keys=10,
            redis_client=fake, key_prefix="rl:test:", time_source=clock,
        )
        key = "tenant:t1:user:1"
        assert l1.hit(key).allowed is True
        assert l1.hit(key).allowed is True
        assert l2.hit(key).allowed is False  # 跨实例共享计数
        assert l1.hit(key).allowed is False
        assert "rl:test:tenant:t1:user:1" in fake.zsets
        l2.clear(key)
        assert l1.hit(key).allowed is True  # clear 也共享
        clock.now += 31.0
        assert l2.hit(key).allowed is True  # 窗口过期后恢复

    def test_redis_failure_falls_back_to_memory_and_warns_once(self, caplog):
        from app.rate_limit import SlidingWindowLimiter

        failing = FailingRedis()
        limiter = SlidingWindowLimiter(
            max_events=1, window_s=60.0, max_keys=10,
            redis_client=failing, key_prefix="rl:fallback:", time_source=_Clock(),
        )
        with caplog.at_level("WARNING"):
            allowed = limiter.hit("ip:1.2.3.4")
            blocked = limiter.hit("ip:1.2.3.4")
            blocked_again = limiter.hit("ip:1.2.3.4")
        assert allowed.allowed is True
        assert blocked.allowed is False
        assert blocked_again.allowed is False
        assert failing.calls == 1  # 首次失败后进入冷却，不再反复重连/读写
        warnings = [r for r in caplog.records if "限流器 Redis 不可用" in r.getMessage()]
        assert len(warnings) == 1

    def test_identity_keys_cover_user_ip_anonymous_and_stdio(self):
        from app.access import AccessScope
        from app.rate_limit import mcp_rate_limit_key, rest_rate_limit_key

        scope = AccessScope("tenant-a", 7, False, False)
        assert rest_rate_limit_key(None, scope) == "tenant:tenant-a:user:7"
        other = AccessScope("tenant-a", 8, False, False)
        assert rest_rate_limit_key(None, scope) != rest_rate_limit_key(None, other)
        req = SimpleNamespace(client=SimpleNamespace(host="203.0.113.9"))
        assert rest_rate_limit_key(req, AccessScope()) == "ip:203.0.113.9"
        assert rest_rate_limit_key(None, AccessScope()) == "anonymous"
        assert mcp_rate_limit_key(None, scope) == "tenant:tenant-a:user:7"
        assert mcp_rate_limit_key(None, AccessScope()) == "mcp:stdio"
        assert mcp_rate_limit_key(_StdioCtx(), AccessScope()) == "mcp:stdio"
        forwarded = _StubCtx({"x-forwarded-for": "198.51.100.2, 10.0.0.1"})
        assert mcp_rate_limit_key(forwarded, AccessScope()) == "mcp:ip:198.51.100.2"
        assert mcp_rate_limit_key(_StubCtx({}), AccessScope()) == "mcp:anonymous"
        assert "mcp:stdio" != "mcp:ip:198.51.100.2"


# ── 2. 登录失败限流：429 + Retry-After ───────────────────────


class TestLoginRateLimitRetryAfter:
    def test_login_429_includes_retry_after_header(self, fake_db):
        from app import app as fastapi_app

        fake_db(None)
        client = TestClient(fastapi_app)
        body = {"username": "bruteforcer", "password": "wrong"}
        for _ in range(settings.login_max_failures):
            assert client.post("/api/auth/login", json=body).status_code == 401
        resp = client.post("/api/auth/login", json=body)
        assert resp.status_code == 429
        assert "登录失败次数过多" in resp.json()["detail"]
        retry_after = int(resp.headers["retry-after"])
        assert 1 <= retry_after <= int(settings.login_window_seconds) + 1

    def test_login_limiters_are_generic_limiter_instances(self):
        from app.api.auth import _IP_FAILURES, _LOGIN_FAILURES, SlidingWindowLimiter

        assert isinstance(_LOGIN_FAILURES, SlidingWindowLimiter)
        assert isinstance(_IP_FAILURES, SlidingWindowLimiter)


# ── 3. REST 限流 / SSE 429 / 每用户 LLM 配额 ─────────────────


class TestRestRateLimitsAndQuota:
    @staticmethod
    def _patch_search(monkeypatch, search_mod):
        calls = []

        async def fake_search_and_log(
            q, top_k, use_agentic, db, history=None, thread_id=None,
            access_scope=None, filters=None,
        ):
            calls.append(q)
            return _search_result()

        monkeypatch.setattr(search_mod, "_search_and_log", fake_search_and_log)
        return calls

    def test_get_search_rate_limit_returns_429_with_retry_after_before_work(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod

        fake_db(None)
        calls = self._patch_search(monkeypatch, search_mod)
        monkeypatch.setattr(settings, "search_rate_limit_max_requests", 1)
        client = TestClient(fastapi_app)
        params = {"q": "营收", "use_agentic": "false"}
        assert client.get("/api/search", params=params).status_code == 200
        resp = client.get("/api/search", params=params)
        assert resp.status_code == 429
        assert "搜索请求过于频繁" in resp.json()["detail"]
        assert int(resp.headers["retry-after"]) >= 1
        assert len(calls) == 1  # 超限请求未进入检索

    def test_post_chat_rate_limit_returns_429_with_retry_after(self, monkeypatch, fake_db):
        from app import app as fastapi_app
        from app.api import search as search_mod

        fake_db(None)
        calls = self._patch_search(monkeypatch, search_mod)
        monkeypatch.setattr(settings, "search_chat_rate_limit_max_requests", 1)
        client = TestClient(fastapi_app)
        body = {"question": "你好", "use_agentic": False}
        assert client.post("/api/search/chat", json=body).status_code == 200
        resp = client.post("/api/search/chat", json=body)
        assert resp.status_code == 429
        assert "对话请求过于频繁" in resp.json()["detail"]
        assert int(resp.headers["retry-after"]) >= 1
        assert len(calls) == 1

    def test_sse_rate_limit_returns_http_429_not_stream_error(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod

        fake_db(None)
        stream_calls = []

        async def fake_stream(*args, **kwargs):
            stream_calls.append(kwargs)
            yield ("token", json.dumps("hi", ensure_ascii=False))
            yield ("done", json.dumps({"answer": "hi"}, ensure_ascii=False))

        monkeypatch.setattr(search_mod, "_stream_search", fake_stream)
        monkeypatch.setattr(settings, "search_stream_rate_limit_max_requests", 1)
        client = TestClient(fastapi_app)
        body = {"question": "你好", "use_agentic": False}
        first = client.post("/api/search/chat/stream", json=body)
        assert first.status_code == 200
        second = client.post("/api/search/chat/stream", json=body)
        assert second.status_code == 429
        assert second.headers["content-type"].startswith("application/json")
        assert "流式对话请求过于频繁" in second.json()["detail"]
        assert int(second.headers["retry-after"]) >= 1
        assert len(stream_calls) == 1  # 未先建立流

    def test_llm_quota_is_per_user_and_resets_after_window(self, monkeypatch, fake_db):
        import app.rate_limit as rl
        from app import app as fastapi_app
        from app.access import AccessScope, get_access_scope
        from app.api import search as search_mod

        fake_db(None)
        self._patch_search(monkeypatch, search_mod)
        clock = _Clock(1000.0)
        monkeypatch.setattr(rl, "_now", clock)
        monkeypatch.setattr(settings, "search_chat_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)
        monkeypatch.setattr(settings, "llm_request_quota_window_seconds", 60.0)

        current = {"scope": AccessScope("t1", 1, False, False)}

        async def override_scope():
            return current["scope"]

        fastapi_app.dependency_overrides[get_access_scope] = override_scope
        try:
            client = TestClient(fastapi_app)
            body = {"question": "q", "use_agentic": True}
            assert client.post("/api/search/chat", json=body).status_code == 200
            blocked = client.post("/api/search/chat", json=body)
            assert blocked.status_code == 429
            assert "LLM 请求配额已用尽" in blocked.json()["detail"]
            assert int(blocked.headers["retry-after"]) >= 1

            # 另一用户不受影响
            current["scope"] = AccessScope("t1", 2, False, False)
            assert client.post("/api/search/chat", json=body).status_code == 200

            # 窗口重置后原用户恢复
            current["scope"] = AccessScope("t1", 1, False, False)
            clock.now += 61.0
            assert client.post("/api/search/chat", json=body).status_code == 200
        finally:
            fastapi_app.dependency_overrides.pop(get_access_scope, None)

    def test_cost_limit_in_rest_search_returns_429(self, monkeypatch, fake_db):
        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.services.llm import LLMCostLimitError

        fake_db(None)

        async def raise_cost(*args, **kwargs):
            raise LLMCostLimitError(
                "LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0
            )

        monkeypatch.setattr(search_mod, "_search_and_log", raise_cost)
        client = TestClient(fastapi_app)
        resp = client.get(
            "/api/search",
            params={"q": "成本", "use_agentic": "true"},
        )
        assert resp.status_code == 429
        assert "成本预算超限" in resp.json()["detail"]
        assert int(resp.headers["retry-after"]) >= 1

    async def test_rest_search_cost_limit_writes_error_query_log(self, monkeypatch):
        from app.api import search as search_mod
        from app.services.llm import LLMCostLimitError

        captured = {}

        class _Session:
            def add(self, log):
                captured["log"] = log
                log.id = 1

            async def commit(self):
                return None

            async def rollback(self):
                return None

        async def fake_do_search(*args, **kwargs):
            raise LLMCostLimitError(
                "LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0
            )

        monkeypatch.setattr(search_mod, "_do_search", fake_do_search)
        with pytest.raises(LLMCostLimitError):
            await search_mod._search_and_log("成本测试", 5, True, _Session())
        log = captured["log"]
        assert log.status == "error"
        assert "LLMCostLimitError" in log.error
        assert "成本预算超限" in log.error

    def test_sse_cost_limit_emits_error_event_not_fake_answer(self, monkeypatch):
        from app.api import search as search_mod
        from app.services.llm import LLMCostLimitError

        class _Session:
            def add(self, _obj):
                return None

            async def commit(self):
                return None

            async def rollback(self):
                return None

        async def fake_graph(*args, **kwargs):
            raise LLMCostLimitError(
                "LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0
            )
            yield  # pragma: no cover

        monkeypatch.setattr(search_mod, "run_agentic_query_stream", fake_graph)
        monkeypatch.setattr(search_mod, "guard_user_input", lambda q: SimpleNamespace(text=q))

        import asyncio

        async def collect():
            events = []
            async for event, data in search_mod._stream_search(
                "成本", 5, True, _Session(), access_scope=SimpleNamespace(tenant_id="default", owner_id=None)
            ):
                events.append((event, json.loads(data)))
            return events

        events = asyncio.run(collect())
        names = [name for name, _ in events]
        assert "error" in names
        error_payload = dict(events)["error"]
        assert "LLMCostLimitError" in error_payload["message"]
        assert "成本预算超限" in error_payload["message"]
        assert "token" not in names  # 不得用伪造答案冒充成功
        assert names[-1] == "done"


# ── 4. 报告生成限流 / 配额 / 后台成本失败 ────────────────────


class TestReportLimitsAndCostFailure:
    @staticmethod
    def _override_db(fastapi_app):
        from app.database import get_db

        state = {"added": [], "commits": 0}

        class _Session:
            def add(self, obj):
                state["added"].append(obj)
                obj.id = len(state["added"])

            async def commit(self):
                state["commits"] += 1

            async def refresh(self, obj):
                if getattr(obj, "id", None) is None:
                    obj.id = len(state["added"])

            async def rollback(self):
                return None

        async def override():
            yield _Session()

        fastapi_app.dependency_overrides[get_db] = override
        return get_db, state

    def test_report_generate_rate_limit_returns_429_before_creating_report(
        self, monkeypatch
    ):
        from app import app as fastapi_app
        from app.api import report as report_mod

        dep, state = self._override_db(fastapi_app)

        async def noop_task(*args, **kwargs):
            return None

        monkeypatch.setattr(report_mod, "_generate_report_task", noop_task)
        monkeypatch.setattr(settings, "report_generate_rate_limit_max_requests", 1)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 100)
        try:
            client = TestClient(fastapi_app)
            body = {"topic": "测试主题"}
            first = client.post("/api/reports/generate", json=body)
            assert first.status_code == 200, first.text
            second = client.post("/api/reports/generate", json=body)
            assert second.status_code == 429
            assert "报告生成请求过于频繁" in second.json()["detail"]
            assert int(second.headers["retry-after"]) >= 1
            assert len(state["added"]) == 1
        finally:
            fastapi_app.dependency_overrides.pop(dep, None)

    def test_report_generate_consumes_llm_quota(self, monkeypatch):
        from app import app as fastapi_app
        from app.api import report as report_mod

        dep, state = self._override_db(fastapi_app)

        async def noop_task(*args, **kwargs):
            return None

        monkeypatch.setattr(report_mod, "_generate_report_task", noop_task)
        monkeypatch.setattr(settings, "report_generate_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)
        try:
            client = TestClient(fastapi_app)
            body = {"topic": "测试主题"}
            assert client.post("/api/reports/generate", json=body).status_code == 200
            resp = client.post("/api/reports/generate", json=body)
            assert resp.status_code == 429
            assert "LLM 请求配额已用尽（报告生成）" in resp.json()["detail"]
            assert len(state["added"]) == 1
        finally:
            fastapi_app.dependency_overrides.pop(dep, None)

    async def test_background_report_cost_limit_sets_failed_and_error_identifiable(
        self, monkeypatch
    ):
        from app.api import report as report_mod
        from app.models.report import Report
        from app.services.llm import LLMCostLimitError

        report = Report(
            id=9, topic="成本", depth=2, status="generating",
            tenant_id="default", owner_id=None,
        )
        commits = {"n": 0}

        class _Session:
            async def get(self, _model, _key):
                return report

            async def commit(self):
                commits["n"] += 1

            async def rollback(self):
                return None

        class _Factory:
            async def __aenter__(self):
                return _Session()

            async def __aexit__(self, *args):
                return False

        async def raise_cost(*args, **kwargs):
            raise LLMCostLimitError(
                "LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0
            )

        monkeypatch.setattr(report_mod, "AsyncSessionLocal", lambda: _Factory())
        monkeypatch.setattr("app.graph.run_agentic_report", raise_cost)
        await report_mod._generate_report_task(report.id, {"tenant_id": "default"}, None)
        assert report.status == "failed"
        assert "LLMCostLimitError" in report.error
        assert "成本预算超限" in report.error
        assert report.content in (None, "")
        assert commits["n"] >= 1


# ── 5. MCP 限流 / 配额 / ToolError / 成本上限 ────────────────


class _McpSession:
    def __init__(self, doc_count=1, chunk_count=2):
        self.doc_count = doc_count
        self.chunk_count = chunk_count

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, query):
        sql = str(query).lower()
        value = self.chunk_count if "chunks" in sql else self.doc_count
        return SimpleNamespace(scalar_one=lambda: value, scalar_one_or_none=lambda: value)


class TestMcpLimitsAndCost:
    async def test_mcp_tool_rate_limit_raises_tool_error_with_wait_message(
        self, monkeypatch
    ):
        from mcp.server.mcpserver.exceptions import ToolError

        import app.mcp_server as ms
        from app.mcp_server import mcp

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 1)
        first = await mcp.call_tool("knowledge_base_stats", {})
        assert first.is_error is False
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool("knowledge_base_stats", {})
        assert "频繁" in str(excinfo.value)
        assert "秒后重试" in str(excinfo.value)

    async def test_mcp_agentic_search_rate_limit_and_quota_raise_tool_error(
        self, monkeypatch
    ):
        from mcp.server.mcpserver.exceptions import ToolError

        import app.graph as graph_mod
        import app.mcp_server as ms
        from app.mcp_server import mcp

        calls = []

        async def fake_agentic_query(*args, **kwargs):
            calls.append(kwargs)
            return {
                "answer": "ans",
                "citations": [],
                "confidence_score": 0.8,
                "trace": {"iterations": 1, "chunks_retrieved": 1},
            }

        monkeypatch.setattr(graph_mod, "run_agentic_query", fake_agentic_query)
        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 1)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 100)
        result = await mcp.call_tool("agentic_search", {"question": "q"})
        assert result.is_error is False
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool("agentic_search", {"question": "q"})
        assert "MCP 工具 agentic_search 调用过于频繁" in str(excinfo.value)
        assert len(calls) == 1

    async def test_mcp_agentic_search_llm_quota_isolated_per_scope(self, monkeypatch):
        import app.graph as graph_mod
        import app.mcp_server as ms
        from app.mcp_server import mcp

        async def fake_agentic_query(*args, **kwargs):
            return {
                "answer": "ans",
                "citations": [],
                "confidence_score": 0.8,
                "trace": {"iterations": 1, "chunks_retrieved": 1},
            }

        identity = {"owner": 1}

        async def fake_scope(ctx, db):
            from app.access import AccessScope
            return AccessScope("t1", identity["owner"], False, False)

        monkeypatch.setattr(graph_mod, "run_agentic_query", fake_agentic_query)
        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(ms, "_caller_scope", fake_scope)
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)
        await mcp.call_tool("agentic_search", {"question": "q"})
        with pytest.raises(Exception) as excinfo:
            await mcp.call_tool("agentic_search", {"question": "q"})
        assert "LLM 请求配额已用尽" in str(excinfo.value)
        identity["owner"] = 2
        result = await mcp.call_tool("agentic_search", {"question": "q"})
        assert result.is_error is False

    async def test_mcp_cost_limit_raises_tool_error(self, monkeypatch):
        from mcp.server.mcpserver.exceptions import ToolError

        import app.graph as graph_mod
        import app.mcp_server as ms
        from app.mcp_server import mcp
        from app.services.llm import LLMCostLimitError

        async def raise_cost(*args, **kwargs):
            raise LLMCostLimitError(
                "LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0
            )

        monkeypatch.setattr(graph_mod, "run_agentic_query", raise_cost)
        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 100)
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool("agentic_search", {"question": "q"})
        assert "成本预算超限" in str(excinfo.value)


# ── 5b. R10-1：MCP / REST 单轮检索的 LLM 配额与成本预算覆盖 ────────────


class TestR10LlmQuotaCoverage:
    """R10-1 回归：查询增强（rewrite/HyDE）会调 LLM，凡是可能触发 LLM 的检索入口
    都必须处于 track_usage() 内并消费每用户 LLM 配额；纯检索（增强关闭）不消费。
    """

    @staticmethod
    def _patch_rest_search(monkeypatch, search_mod):
        calls = []

        async def fake_search_and_log(
            q, top_k, use_agentic, db, history=None, thread_id=None,
            access_scope=None, filters=None,
        ):
            calls.append(q)
            return _search_result()

        monkeypatch.setattr(search_mod, "_search_and_log", fake_search_and_log)
        return calls

    @staticmethod
    def _patch_rest_stream(monkeypatch, search_mod):
        calls = []

        async def fake_stream(*args, **kwargs):
            calls.append(kwargs)
            yield ("token", json.dumps("hi", ensure_ascii=False))
            yield ("done", json.dumps({"answer": "hi"}, ensure_ascii=False))

        monkeypatch.setattr(search_mod, "_stream_search", fake_stream)
        return calls

    @staticmethod
    async def _fake_scope(_ctx, _db):
        from app.access import AccessScope

        return AccessScope("t1", 1, False, False)

    async def test_mcp_hybrid_search_cost_limit_blocks_second_llm_call(
        self, monkeypatch
    ):
        from mcp.server.mcpserver.exceptions import ToolError

        import app.mcp_server as ms
        from app.mcp_server import mcp
        from app.services import query_enhance as qe
        from app.services.embedding import embedding_service
        from app.services.retriever import retriever

        async def no_index(_db):
            return None

        async def no_vector(*_args, **_kwargs):
            return []

        async def no_hydrate(*_args, **_kwargs):
            return []

        fake_llm = _UsageRecordingLLM(prompt_tokens=1_000_000)
        monkeypatch.setattr(qe.query_enhancer, "llm", fake_llm)
        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(ms, "_caller_scope", self._fake_scope)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", True)
        monkeypatch.setattr(retriever, "hyde_enabled", True)
        monkeypatch.setattr(retriever, "ensure_index", no_index)
        monkeypatch.setattr(retriever, "_bm25_search", lambda *_a, **_k: [])
        monkeypatch.setattr(retriever, "_vector_search", no_vector)
        monkeypatch.setattr(retriever, "_hydrate_results", no_hydrate)
        monkeypatch.setattr(embedding_service, "embed_query", lambda _q: [0.1])
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 100)
        monkeypatch.setattr(settings, "llm_cost_limit_enabled", True)
        monkeypatch.setattr(settings, "llm_max_request_cost_cny", 0.5)
        monkeypatch.setattr(settings, "llm_input_price_cny_per_million", 1.0)
        monkeypatch.setattr(settings, "llm_output_price_cny_per_million", 1.0)

        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool("hybrid_search", {"query": "成本"})
        assert "成本预算超限" in str(excinfo.value)
        assert fake_llm.calls == 1
        assert fake_llm.usage_ctx_present == [True]

    async def test_mcp_hybrid_search_enhancement_consumes_llm_quota(
        self, monkeypatch
    ):
        from mcp.server.mcpserver.exceptions import ToolError

        import app.mcp_server as ms
        from app.mcp_server import mcp
        from app.services.embedding import embedding_service
        from app.services.retriever import retriever
        from app.usage import _current_usage

        calls = []
        ctx_present = []

        async def fake_hybrid(*_args, **kwargs):
            ctx_present.append(_current_usage.get() is not None)
            calls.append(kwargs)
            return []

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(ms, "_caller_scope", self._fake_scope)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", True)
        monkeypatch.setattr(retriever, "hyde_enabled", False)
        monkeypatch.setattr(retriever, "hybrid_search", fake_hybrid)
        monkeypatch.setattr(embedding_service, "embed_query", lambda _q: [0.1])
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        first = await mcp.call_tool("hybrid_search", {"query": "q"})
        assert first.is_error is False
        with pytest.raises(ToolError) as excinfo:
            await mcp.call_tool("hybrid_search", {"query": "q"})
        assert "LLM 请求配额已用尽" in str(excinfo.value)
        assert len(calls) == 1
        assert ctx_present == [True]

    async def test_mcp_hybrid_search_pure_retrieval_skips_llm_quota(
        self, monkeypatch
    ):
        import app.mcp_server as ms
        from app.mcp_server import mcp
        from app.services.embedding import embedding_service
        from app.services.retriever import retriever
        from app.usage import _current_usage

        calls = []
        ctx_present = []

        async def fake_hybrid(*_args, **kwargs):
            ctx_present.append(_current_usage.get() is not None)
            calls.append(kwargs)
            return []

        monkeypatch.setattr(ms, "AsyncSessionLocal", lambda: _McpSession())
        monkeypatch.setattr(ms, "_caller_scope", self._fake_scope)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", False)
        monkeypatch.setattr(retriever, "hyde_enabled", False)
        monkeypatch.setattr(retriever, "hybrid_search", fake_hybrid)
        monkeypatch.setattr(embedding_service, "embed_query", lambda _q: [0.1])
        monkeypatch.setattr(settings, "mcp_tool_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        first = await mcp.call_tool("hybrid_search", {"query": "q"})
        second = await mcp.call_tool("hybrid_search", {"query": "q"})
        assert first.is_error is False
        assert second.is_error is False
        assert len(calls) == 2
        assert ctx_present == [True, True]

    def test_rest_get_single_round_enhancement_consumes_llm_quota(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.services.retriever import retriever

        fake_db(None)
        calls = self._patch_rest_search(monkeypatch, search_mod)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", True)
        monkeypatch.setattr(retriever, "hyde_enabled", False)
        monkeypatch.setattr(settings, "search_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        client = TestClient(fastapi_app)
        params = {"q": "q", "use_agentic": "false"}
        assert client.get("/api/search", params=params).status_code == 200
        blocked = client.get("/api/search", params=params)
        assert blocked.status_code == 429
        assert "LLM 请求配额已用尽" in blocked.json()["detail"]
        assert int(blocked.headers["retry-after"]) >= 1
        assert len(calls) == 1

    def test_rest_chat_single_round_enhancement_consumes_llm_quota(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.services.retriever import retriever

        fake_db(None)
        calls = self._patch_rest_search(monkeypatch, search_mod)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", False)
        monkeypatch.setattr(retriever, "hyde_enabled", True)
        monkeypatch.setattr(settings, "search_chat_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        client = TestClient(fastapi_app)
        body = {"question": "q", "use_agentic": False}
        assert client.post("/api/search/chat", json=body).status_code == 200
        blocked = client.post("/api/search/chat", json=body)
        assert blocked.status_code == 429
        assert "LLM 请求配额已用尽" in blocked.json()["detail"]
        assert len(calls) == 1

    def test_rest_sse_single_round_enhancement_consumes_llm_quota(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.services.retriever import retriever

        fake_db(None)
        stream_calls = self._patch_rest_stream(monkeypatch, search_mod)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", True)
        monkeypatch.setattr(retriever, "hyde_enabled", False)
        monkeypatch.setattr(settings, "search_stream_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        client = TestClient(fastapi_app)
        body = {"question": "q", "use_agentic": False}
        first = client.post("/api/search/chat/stream", json=body)
        assert first.status_code == 200
        second = client.post("/api/search/chat/stream", json=body)
        assert second.status_code == 429
        assert second.headers["content-type"].startswith("application/json")
        assert "LLM 请求配额已用尽" in second.json()["detail"]
        assert len(stream_calls) == 1

    def test_rest_get_single_round_without_enhancement_skips_llm_quota(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.services.retriever import retriever

        fake_db(None)
        calls = self._patch_rest_search(monkeypatch, search_mod)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", False)
        monkeypatch.setattr(retriever, "hyde_enabled", False)
        monkeypatch.setattr(settings, "search_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        client = TestClient(fastapi_app)
        params = {"q": "q", "use_agentic": "false"}
        assert client.get("/api/search", params=params).status_code == 200
        assert client.get("/api/search", params=params).status_code == 200
        assert len(calls) == 2

    def test_rest_sse_single_round_without_enhancement_skips_llm_quota(
        self, monkeypatch, fake_db
    ):
        from app import app as fastapi_app
        from app.api import search as search_mod
        from app.services.retriever import retriever

        fake_db(None)
        stream_calls = self._patch_rest_stream(monkeypatch, search_mod)
        monkeypatch.setattr(retriever, "query_rewrite_enabled", False)
        monkeypatch.setattr(retriever, "hyde_enabled", False)
        monkeypatch.setattr(settings, "search_stream_rate_limit_max_requests", 100)
        monkeypatch.setattr(settings, "llm_request_quota_max_requests", 1)

        client = TestClient(fastapi_app)
        body = {"question": "q", "use_agentic": False}
        assert client.post("/api/search/chat/stream", json=body).status_code == 200
        assert client.post("/api/search/chat/stream", json=body).status_code == 200
        assert len(stream_calls) == 2


# ── 6. 单次请求成本上限：LLM 层与 Agent 降级不吞────────────────


class TestCostLimit:
    async def test_guarded_ainvoke_blocks_next_call_after_budget_exceeded(
        self, monkeypatch
    ):
        from app.services.llm import LLMCostLimitError, guarded_ainvoke, llm_circuit_breaker
        from app.usage import record_llm_usage, track_usage

        monkeypatch.setattr(settings, "llm_input_price_cny_per_million", 1.0)
        monkeypatch.setattr(settings, "llm_output_price_cny_per_million", 1.0)
        monkeypatch.setattr(settings, "llm_cost_limit_enabled", True)
        monkeypatch.setattr(settings, "llm_max_request_cost_cny", 0.5)
        fake = _FakeLLM(prompt_tokens=1_000_000)
        with track_usage() as usage:
            first = await guarded_ainvoke(fake, [], role="planner")
            record_llm_usage(first, settings.llm_model)
            assert usage.estimated_cost_cny >= 0.5
            with pytest.raises(LLMCostLimitError) as excinfo:
                await guarded_ainvoke(fake, [], role="critic")
            assert "成本预算超限" in str(excinfo.value)
            assert fake.calls == 1  # 达到上限后没有发生下一次 LLM 调用
            assert llm_circuit_breaker.consecutive_failures == 0

    async def test_guarded_astream_blocks_next_stream_before_underlying_call(
        self, monkeypatch
    ):
        from app.services.llm import LLMCostLimitError, guarded_ainvoke, guarded_astream
        from app.usage import record_llm_usage, track_usage

        monkeypatch.setattr(settings, "llm_input_price_cny_per_million", 1.0)
        monkeypatch.setattr(settings, "llm_output_price_cny_per_million", 1.0)
        monkeypatch.setattr(settings, "llm_cost_limit_enabled", True)
        monkeypatch.setattr(settings, "llm_max_request_cost_cny", 0.5)
        fake = _FakeLLM(prompt_tokens=1_000_000)
        with track_usage():
            first = await guarded_ainvoke(fake, [], role="planner")
            record_llm_usage(first, settings.llm_model)
            stream = guarded_astream(fake, [], role="synthesizer")
            with pytest.raises(LLMCostLimitError):
                await stream.__anext__()
            assert fake.calls == 1

    async def test_agents_reraise_cost_limit_instead_of_degrading(self, monkeypatch):
        from app.services.agents import critic as critic_mod
        from app.services.agents import planner as planner_mod
        from app.services.agents import synthesizer as synth_mod
        from app.services.llm import LLMCostLimitError

        err = LLMCostLimitError("LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0)

        async def boom(*args, **kwargs):
            raise err

        monkeypatch.setattr(planner_mod, "guarded_ainvoke", boom)
        with pytest.raises(LLMCostLimitError):
            await planner_mod.planner_agent.plan("q")

        monkeypatch.setattr(critic_mod, "guarded_ainvoke", boom)
        with pytest.raises(LLMCostLimitError):
            await critic_mod.critic_agent.critique(
                {"question": "q", "retrieved_chunks": [], "iterations": 0}
            )

        chunk = {"content": "证据内容", "document_title": "doc", "metadata": {}, "scores": {"final": 1.0}}
        state = {"question": "q", "retrieved_chunks": [chunk], "history": []}
        monkeypatch.setattr(synth_mod, "guarded_ainvoke", boom)
        agent = synth_mod.synthesizer_agent
        with pytest.raises(LLMCostLimitError):
            await agent.synthesize(state)
        with pytest.raises(LLMCostLimitError):
            await agent.synthesize_report(state)

        async def boom_stream(*args, **kwargs):
            raise err
            yield  # pragma: no cover

        monkeypatch.setattr(synth_mod, "guarded_astream", boom_stream)
        with pytest.raises(LLMCostLimitError):
            async for _ in agent.synthesize_stream(state):
                pass

    async def test_query_enhancer_reraise_cost_limit(self, monkeypatch):
        from app.services import query_enhance as qe
        from app.services.llm import LLMCostLimitError

        err = LLMCostLimitError("LLM 单次请求成本预算超限（测试）", spent_cny=2.0, limit_cny=1.0)

        async def boom(*args, **kwargs):
            raise err

        monkeypatch.setattr(qe, "guarded_ainvoke", boom)
        enhancer = qe.QueryEnhancer(llm=object())
        with pytest.raises(LLMCostLimitError):
            await enhancer.rewrite("q")
        with pytest.raises(LLMCostLimitError):
            await enhancer.hyde("q")


# ── 7. 入库重试抖动 ──────────────────────────────────────────


def _make_retry_job():
    from app.models.document import Document
    from app.models.ingestion_job import IngestionJob

    job = IngestionJob(document_id=1, status="queued", attempts=0, max_attempts=2)
    job.id = 10
    doc = Document(filename="a.txt", file_path="a.txt", file_type="txt")
    doc.id = 1
    return job, doc


def _patch_retry_session(monkeypatch, job, doc):
    from app.services import ingestion_jobs

    class FakeSession:
        async def get(self, model, key):
            from app.models.ingestion_job import IngestionJob

            return job if model is IngestionJob else doc

        async def commit(self):
            return None

        async def rollback(self):
            return None

    class FakeContext:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(ingestion_jobs, "AsyncSessionLocal", lambda: FakeContext())
    return ingestion_jobs


class TestIngestionRetryJitter:
    async def test_delay_uses_bounded_jitter_and_monkeypatched_random(self, monkeypatch):
        from app.services import ingestion_jobs

        job, doc = _make_retry_job()
        _patch_retry_session(monkeypatch, job, doc)
        sleeps = []

        async def fake_sleep(delay):
            sleeps.append(delay)

        uniform_calls = []

        def fake_uniform(low, high):
            uniform_calls.append((low, high))
            return 1.25

        monkeypatch.setattr(ingestion_jobs, "asyncio", SimpleNamespace(sleep=fake_sleep))
        monkeypatch.setattr(ingestion_jobs.random, "uniform", fake_uniform)
        monkeypatch.setattr(ingestion_jobs.settings, "ingestion_retry_base_seconds", 2.0)
        monkeypatch.setattr(ingestion_jobs.settings, "ingestion_retry_jitter_ratio", 0.2)
        attempts = {"n": 0}

        async def ingest(_db, _doc_id):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("temporary model failure")
            return doc

        monkeypatch.setattr(ingestion_jobs.ingestion_service, "ingest_document", ingest)
        await ingestion_jobs.run_ingestion_job(job.id)
        assert uniform_calls == [pytest.approx((0.8, 1.2))]
        assert sleeps == [pytest.approx(2.0 * 1.25)]
        assert attempts["n"] == 2
        assert job.attempts == 2
        assert job.status == "succeeded"

    async def test_jitter_ratio_is_clamped_and_zero_disables_jitter(self, monkeypatch):
        from app.services import ingestion_jobs

        job, doc = _make_retry_job()
        _patch_retry_session(monkeypatch, job, doc)
        sleeps = []
        uniform_calls = []

        async def fake_sleep(delay):
            sleeps.append(delay)

        def fake_uniform(low, high):
            uniform_calls.append((low, high))
            return 0.5

        monkeypatch.setattr(ingestion_jobs, "asyncio", SimpleNamespace(sleep=fake_sleep))
        monkeypatch.setattr(ingestion_jobs.random, "uniform", fake_uniform)
        monkeypatch.setattr(ingestion_jobs.settings, "ingestion_retry_base_seconds", 3.0)
        monkeypatch.setattr(ingestion_jobs.settings, "ingestion_retry_jitter_ratio", 5.0)
        attempts = {"n": 0}

        async def ingest(_db, _doc_id):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient")
            return doc

        monkeypatch.setattr(ingestion_jobs.ingestion_service, "ingest_document", ingest)
        await ingestion_jobs.run_ingestion_job(job.id)
        assert uniform_calls == [pytest.approx((0.0, 2.0))]
        assert sleeps == [pytest.approx(3.0 * 0.5)]

        # ratio=0 时恢复固定指数退避，不调用随机源
        job2, doc2 = _make_retry_job()
        _patch_retry_session(monkeypatch, job2, doc2)
        sleeps.clear()
        uniform_calls.clear()
        attempts["n"] = 0
        monkeypatch.setattr(ingestion_jobs.settings, "ingestion_retry_base_seconds", 1.5)
        monkeypatch.setattr(ingestion_jobs.settings, "ingestion_retry_jitter_ratio", 0.0)
        await ingestion_jobs.run_ingestion_job(job2.id)
        assert uniform_calls == []
        assert sleeps == [pytest.approx(1.5)]
        assert job2.status == "succeeded"
