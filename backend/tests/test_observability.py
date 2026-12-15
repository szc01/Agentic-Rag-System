"""F31：request_id 贯穿 + Agent/检索/LLM/入库指标 + 告警静态回归。

所有用例不需要真实 PostgreSQL / Redis / 模型：
  - 请求上下文用 FastAPI TestClient 与纯 ASGI 探针；
  - BM25 快照用内存假 session；
  - Reranker / LLM / Agent 全部 monkeypatch 掉真实调用；
  - 告警只做 YAML 解析与指标名断言。
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.responses import StreamingResponse

from app.logging_config import JsonFormatter, RequestIdFilter, TextFormatter
from app.middleware import RequestTimingMiddleware
from app.request_context import get_request_id, reset_request_id, set_request_id
from app.services.agents.types import CriticVerdict, SubQuery
from app.services.bm25_persistence import collect_fallback_metrics, load_snapshot
from app.services.llm import (
    CircuitBreaker,
    LLMCircuitOpenError,
    guarded_ainvoke,
    guarded_astream,
)
from app.services.retriever import HybridRetriever, RetrievalResult


# ── Prometheus 读取工具（用增量断言，避免受其他用例累计值影响）────

def _value(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def _hist_count(name: str, labels: dict) -> float:
    return _value(name + "_count", labels)


@pytest.fixture(autouse=True)
def _clear_request_context():
    """防止某个失败用例把 contextvar 留给后续用例。"""
    set_request_id(None)
    yield
    set_request_id(None)


# ── 1. request_id：filter / formatter / middleware / 并发 / SSE ─────

def _record(message: str = "hello") -> logging.LogRecord:
    return logging.LogRecord("test", logging.INFO, __file__, 1, message, (), None)


def test_request_id_filter_fills_context_and_keeps_explicit_extra():
    token = set_request_id("rid-ctx")
    try:
        record = _record()
        assert RequestIdFilter().filter(record) is True
        assert record.request_id == "rid-ctx"
        payload = json.loads(JsonFormatter().format(record))
        assert payload["request_id"] == "rid-ctx"
        assert "request_id=rid-ctx" in TextFormatter().format(record)

        explicit = _record()
        explicit.request_id = "rid-explicit"
        RequestIdFilter().filter(explicit)
        assert explicit.request_id == "rid-explicit"
    finally:
        reset_request_id(token)


def test_no_request_context_omits_request_id_consistently():
    record = _record()
    RequestIdFilter().filter(record)
    assert getattr(record, "request_id", None) is None
    assert "request_id" not in json.loads(JsonFormatter().format(record))
    assert "request_id=" not in TextFormatter().format(record)


def _build_request_app(sse_ids: list | None = None) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestTimingMiddleware)
    deep_logger = logging.getLogger("app.services.deep")

    @app.get("/ctx")
    async def ctx():
        return {"request_id": get_request_id()}

    @app.get("/log")
    async def log_route():
        deep_logger.info("deep retrieval log")
        return {"ok": True}

    @app.get("/stream")
    async def stream():
        async def gen():
            if sse_ids is not None:
                sse_ids.append(get_request_id())
            yield b"data: first\n\n"
            await asyncio.sleep(0.01)
            if sse_ids is not None:
                sse_ids.append(get_request_id())
            yield b"data: last\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def test_middleware_sets_header_and_resets_context_after_request():
    client = TestClient(_build_request_app())
    response = client.get("/ctx")
    request_id = response.headers["x-request-id"]
    assert response.json()["request_id"] == request_id
    assert get_request_id() is None, "请求结束后 contextvar 必须复位"


def test_deep_log_gets_same_request_id_as_response_header():
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(JsonFormatter())
    root.handlers = [handler]
    root.setLevel(logging.INFO)
    try:
        response = TestClient(_build_request_app()).get("/log")
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)

    payloads = [json.loads(line) for line in buffer.getvalue().splitlines() if line]
    deep = [p for p in payloads if p["logger"] == "app.services.deep"]
    assert deep, f"没有捕获到深层日志: {payloads}"
    assert deep[-1]["request_id"] == response.headers["x-request-id"]


def test_sse_keeps_same_request_id_across_chunks():
    ids: list[str | None] = []
    response = TestClient(_build_request_app(ids)).get("/stream")
    assert response.status_code == 200
    assert len(ids) == 2
    assert ids[0] == ids[1] == response.headers["x-request-id"]


@pytest.mark.asyncio
async def test_concurrent_requests_have_isolated_request_ids():
    seen: list[str | None] = []

    async def app(scope, receive, send):
        seen.append(get_request_id())
        await asyncio.sleep(0.01 if scope["path"] == "/a" else 0)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    wrapped = RequestTimingMiddleware(app)

    async def call(path: str):
        sent: list[dict] = []
        scope = {"type": "http", "method": "GET", "path": path, "headers": [], "state": {}}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        await wrapped(scope, receive, send)
        headers = dict(sent[0]["headers"])
        return headers[b"x-request-id"].decode()

    ids = await asyncio.gather(call("/a"), call("/b"))
    assert len(set(ids)) == 2
    assert set(seen) == set(ids)
    assert get_request_id() is None


# ── 2. Reranker 指标 ─────────────────────────────────────────────

def _candidates(n: int = 5) -> list[RetrievalResult]:
    return [
        RetrievalResult(chunk_id=i, content=f"c{i}", final_score=1.0 - i * 0.01)
        for i in range(n)
    ]


class TestRerankMetrics:
    @pytest.mark.asyncio
    async def test_ok_path_counts_ok(self):
        r = HybridRetriever(reranker_enabled=True, rerank_timeout=1.0)
        candidates = _candidates()
        before = _value("rag_rerank_requests_total", {"result": "ok"})
        with patch.object(r, "_rerank_results", AsyncMock(return_value=candidates)):
            await r._safe_rerank("q", candidates, k=2)
        assert _value("rag_rerank_requests_total", {"result": "ok"}) - before == 1

    @pytest.mark.asyncio
    async def test_timeout_fallback_counts_both_metrics(self):
        r = HybridRetriever(
            reranker_enabled=True, rerank_timeout=0.01, rerank_fallback_on_timeout=True
        )
        before_req = _value("rag_rerank_requests_total", {"result": "fallback"})
        before_reason = _value("rag_reranker_fallbacks_total", {"reason": "timeout"})

        async def slow(_query, _candidates):
            await asyncio.sleep(0.1)
            return []

        with patch.object(r, "_rerank_results", slow):
            await r._safe_rerank("q", _candidates(), k=2)
        assert _value("rag_rerank_requests_total", {"result": "fallback"}) - before_req == 1
        assert _value("rag_reranker_fallbacks_total", {"reason": "timeout"}) - before_reason == 1

    @pytest.mark.asyncio
    async def test_error_fallback_counts_error_reason(self):
        r = HybridRetriever(
            reranker_enabled=True, rerank_timeout=1.0, rerank_fallback_on_timeout=True
        )
        before_req = _value("rag_rerank_requests_total", {"result": "fallback"})
        before_reason = _value("rag_reranker_fallbacks_total", {"reason": "error"})
        with patch.object(r, "_rerank_results", AsyncMock(side_effect=RuntimeError("boom"))):
            await r._safe_rerank("q", _candidates(), k=2)
        assert _value("rag_rerank_requests_total", {"result": "fallback"}) - before_req == 1
        assert _value("rag_reranker_fallbacks_total", {"reason": "error"}) - before_reason == 1

    @pytest.mark.asyncio
    async def test_error_without_fallback_counts_error_not_fallback(self):
        r = HybridRetriever(
            reranker_enabled=True, rerank_timeout=1.0, rerank_fallback_on_timeout=False
        )
        before_req = _value("rag_rerank_requests_total", {"result": "error"})
        before_fb = _value("rag_reranker_fallbacks_total", {"reason": "error"})
        with patch.object(r, "_rerank_results", AsyncMock(side_effect=RuntimeError("boom"))):
            with pytest.raises(RuntimeError):
                await r._safe_rerank("q", _candidates(), k=2)
        assert _value("rag_rerank_requests_total", {"result": "error"}) - before_req == 1
        assert _value("rag_reranker_fallbacks_total", {"reason": "error"}) == before_fb

    @pytest.mark.asyncio
    async def test_disabled_reranker_never_calls_safe_rerank_or_counts(self):
        r = HybridRetriever(reranker_enabled=False)
        r.ensure_index = AsyncMock()
        r._vector_search = AsyncMock(return_value=[])
        r._hydrate_results = AsyncMock(return_value=[])
        r._safe_rerank = AsyncMock()
        before = sum(
            _value("rag_rerank_requests_total", {"result": x})
            for x in ("ok", "fallback", "error")
        )
        await r.hybrid_search(
            "q", [0.1], object(), mode="vector", enhance="none", rerank_override=False
        )
        r._safe_rerank.assert_not_awaited()
        after = sum(
            _value("rag_rerank_requests_total", {"result": x})
            for x in ("ok", "fallback", "error")
        )
        assert after == before


# ── 3. BM25 snapshot fallback 指标 ───────────────────────────────

class _ScalarResult:
    def __init__(self, *, row=None, value=None):
        self._row = row
        self._value = value

    def scalar_one_or_none(self):
        return self._row

    def scalar_one(self):
        return self._value


class _SnapshotDB:
    def __init__(self, *, row=None, count=0, raise_first=False):
        self.row = row
        self.count = count
        self.raise_first = raise_first
        self.calls = 0

    async def execute(self, _stmt):
        self.calls += 1
        if self.calls == 1:
            if self.raise_first:
                raise RuntimeError("simulated PG outage")
            return _ScalarResult(row=self.row)
        return _ScalarResult(value=self.count)


def _row(version: int = 3, state: dict | None = None, chunk_count: int = 0):
    return SimpleNamespace(
        state=state
        if state is not None
        else {"version": version, "postings": {}, "chunk_freqs": {},
              "doc_lengths": {}, "doc_freq": {}, "chunk_ids": [], "total_tokens": 0},
        chunk_count=chunk_count,
    )


class TestBm25FallbackMetrics:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reason,db",
        [
            ("missing", _SnapshotDB(row=None)),
            ("version_mismatch", _SnapshotDB(row=_row(version=2))),
            ("count_mismatch", _SnapshotDB(row=_row(version=3), count=99)),
            ("parse_error", _SnapshotDB(row=_row(version=3, state={"version": 3, "postings": "bad"}))),
            ("load_error", _SnapshotDB(raise_first=True)),
        ],
    )
    async def test_ensure_index_scope_counts_each_reason(self, reason, db):
        before = _value("rag_bm25_snapshot_fallbacks_total", {"reason": reason})
        with collect_fallback_metrics():
            assert await load_snapshot(db) is None
        assert _value("rag_bm25_snapshot_fallbacks_total", {"reason": reason}) - before == 1

    @pytest.mark.asyncio
    async def test_read_only_load_does_not_count(self):
        reason = "missing"
        before = _value("rag_bm25_snapshot_fallbacks_total", {"reason": reason})
        assert await load_snapshot(_SnapshotDB(row=None)) is None
        assert _value("rag_bm25_snapshot_fallbacks_total", {"reason": reason}) == before

    @pytest.mark.asyncio
    async def test_bm25_status_read_does_not_count(self):
        from app.api import admin as admin_mod

        before = _value("rag_bm25_snapshot_fallbacks_total", {"reason": "missing"})

        class _StatusDB:
            def __init__(self):
                self.calls = 0

            async def execute(self, _stmt):
                self.calls += 1
                if self.calls <= 2:
                    return _ScalarResult(row=None)
                return _ScalarResult(value=0)

        await admin_mod.bm25_status(db=_StatusDB())
        assert _value("rag_bm25_snapshot_fallbacks_total", {"reason": "missing"}) == before


# ── 4. Critic 迭代 / Agent 阶段耗时 / LLM 指标 ────────────────────

@pytest.mark.asyncio
async def test_stage_duration_four_stages(monkeypatch):
    from app import graph as G

    async def plan(*_args, **_kwargs):
        return []

    async def retrieve(_state, _db):
        return {"current_query_index": 1}

    async def critique(_state):
        return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.8)}

    async def synthesize(_state):
        return {}

    monkeypatch.setattr(G.planner_agent, "plan", plan)
    monkeypatch.setattr(G.retrieval_agent, "retrieve", retrieve)
    monkeypatch.setattr(G.critic_agent, "critique", critique)
    monkeypatch.setattr(G.synthesizer_agent, "synthesize", synthesize)

    cases = [
        ("planning", lambda: G.planner_node({"question": "q"})),
        ("retrieval", lambda: G.retrieval_node({"current_query_index": 0}, {"configurable": {"db": object()}})),
        ("critic", lambda: G.critic_node({"iterations": 0, "plan": []})),
        ("synthesis", lambda: G.synthesizer_node({"question": "q"})),
    ]
    for stage, call in cases:
        before = _hist_count("rag_stage_duration_seconds", {"stage": stage})
        await call()
        assert _hist_count("rag_stage_duration_seconds", {"stage": stage}) - before == 1


@pytest.mark.asyncio
async def test_critic_iterations_sync_and_stream(monkeypatch):
    from app import graph as G

    before = _hist_count("rag_critic_iterations", {})

    class _FakeGraph:
        async def ainvoke(self, *_args, **_kwargs):
            return {"iterations": 2, "answer": "a", "citations": []}

    monkeypatch.setattr(G, "get_compiled_graph", lambda: _FakeGraph())
    monkeypatch.setattr(G, "_save_session_turn", AsyncMock())
    await G._invoke_graph("q", object(), history=[])
    assert _hist_count("rag_critic_iterations", {}) - before == 1

    async def plan(*_args, **_kwargs):
        return [SubQuery("q")]

    async def retrieve(state, _db):
        return {
            "retrieved_chunks": [],
            "current_query_index": state["current_query_index"] + 1,
        }

    async def critique(_state):
        return {"critic_verdict": CriticVerdict(sufficient=True, confidence=0.8)}

    async def synth_stream(_state):
        yield ("result", {
            "answer": "a", "citations": [], "confidence_score": 0.8,
            "citation_valid": False,
        })

    monkeypatch.setattr(G.planner_agent, "plan", plan)
    monkeypatch.setattr(G.retrieval_agent, "retrieve", retrieve)
    monkeypatch.setattr(G.critic_agent, "critique", critique)
    monkeypatch.setattr(G.synthesizer_agent, "synthesize_stream", synth_stream)

    before_stream = _hist_count("rag_critic_iterations", {})
    events = [e async for e in G.run_agentic_query_stream("q", object())]
    assert events[-1]["type"] == "result"
    assert _hist_count("rag_critic_iterations", {}) - before_stream == 1


@pytest.mark.asyncio
async def test_llm_request_metrics_success_failure_circuit_and_cancel():
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=100)
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="ok"))

    before = _value("rag_llm_requests_total", {"role": "planner", "result": "success"})
    await guarded_ainvoke(llm, [], role="planner", breaker=breaker)
    assert _value("rag_llm_requests_total", {"role": "planner", "result": "success"}) - before == 1

    failure_before = _value("rag_llm_requests_total", {"role": "critic", "result": "failure"})
    llm.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        await guarded_ainvoke(llm, [], role="critic", breaker=breaker)
    assert _value("rag_llm_requests_total", {"role": "critic", "result": "failure"}) - failure_before == 1

    circuit = CircuitBreaker(failure_threshold=1, cooldown_seconds=100)
    circuit.record_failure()
    open_before = _value("rag_llm_requests_total", {"role": "planner", "result": "circuit_open"})
    with pytest.raises(LLMCircuitOpenError):
        await guarded_ainvoke(llm, [], role="planner", breaker=circuit)
    assert _value("rag_llm_requests_total", {"role": "planner", "result": "circuit_open"}) - open_before == 1

    cancelled_before = _value("rag_llm_requests_total", {"role": "synthesizer", "result": "failure"})
    llm.ainvoke = AsyncMock(side_effect=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await guarded_ainvoke(llm, [], role="synthesizer", breaker=CircuitBreaker())
    assert _value("rag_llm_requests_total", {"role": "synthesizer", "result": "failure"}) == cancelled_before


@pytest.mark.asyncio
async def test_llm_stream_success_counts_once():
    async def gen():
        yield MagicMock(content="x")

    llm = MagicMock()
    llm.astream = lambda _messages: gen()
    before = _value("rag_llm_requests_total", {"role": "synthesizer", "result": "success"})
    chunks = [c async for c in guarded_astream(llm, [], role="synthesizer")]
    assert len(chunks) == 1
    assert _value("rag_llm_requests_total", {"role": "synthesizer", "result": "success"}) - before == 1


# ── 5. 入库积压 gauge ───────────────────────────────────────────

@pytest.fixture(autouse=True)
def _reset_pending_gauge():
    from app.metrics import INGESTION_JOBS_PENDING

    for status in ("queued", "running"):
        INGESTION_JOBS_PENDING.labels(status=status).set(0)
    yield
    for status in ("queued", "running"):
        INGESTION_JOBS_PENDING.labels(status=status).set(0)


def _pending(status: str) -> float:
    return _value("rag_ingestion_jobs_pending", {"status": status})


def _ingestion_session(job, doc):
    class _Session:
        async def get(self, model, _pk):
            from app.models.document import Document
            from app.models.ingestion_job import IngestionJob

            if model is IngestionJob:
                return job
            if model is Document:
                return doc
            return None

        async def commit(self):
            return None

        async def rollback(self):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

    return _Session()


class TestIngestionGauge:
    @pytest.mark.asyncio
    async def test_enqueue_and_status_transitions(self):
        from app.services import ingestion_jobs as ij

        class _DB:
            async def commit(self):
                return None

            async def refresh(self, _job):
                return None

            def add(self, _job):
                return None

        job = await ij.enqueue_ingestion_job(_DB(), document_id=1)
        assert _pending("queued") == 1

        ij._transition_job(job, "running")
        assert _pending("queued") == 0 and _pending("running") == 1
        ij._transition_job(job, "succeeded")
        assert _pending("running") == 0
        assert _pending("queued") == 0

    @pytest.mark.asyncio
    async def test_refresh_calibrates_from_database_counts(self):
        from app.services.ingestion_jobs import refresh_ingestion_job_metrics

        class _Rows:
            def all(self):
                return [("queued", 2), ("running", 1), ("succeeded", 9)]

        class _DB:
            async def execute(self, _stmt):
                return _Rows()

        await refresh_ingestion_job_metrics(_DB())
        assert _pending("queued") == 2
        assert _pending("running") == 1

    @pytest.mark.asyncio
    async def test_run_success_clears_running_gauge(self, monkeypatch):
        from app.services import ingestion_jobs as ij

        job = SimpleNamespace(
            id=1, document_id=10, status="queued", attempts=0, max_attempts=2, error=None
        )
        doc = SimpleNamespace(id=10, status="parsing")
        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: _ingestion_session(job, doc))
        monkeypatch.setattr(ij.ingestion_service, "ingest_document", AsyncMock())
        # 模拟该 job 已经过 enqueue 入队（gauge queued=1），run 负责 queued→running→终态。
        from app.metrics import INGESTION_JOBS_PENDING

        INGESTION_JOBS_PENDING.labels(status="queued").set(1)
        await ij.run_ingestion_job(1)
        assert job.status == "succeeded"
        assert _pending("queued") == 0 and _pending("running") == 0

    @pytest.mark.asyncio
    async def test_run_terminal_failure_clears_gauge(self, monkeypatch):
        from app.services import ingestion_jobs as ij
        from app.metrics import INGESTION_JOBS_PENDING

        job = SimpleNamespace(
            id=2, document_id=11, status="queued", attempts=0, max_attempts=1, error=None
        )
        doc = SimpleNamespace(id=11, status="parsing")
        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: _ingestion_session(job, doc))
        monkeypatch.setattr(
            ij.ingestion_service, "ingest_document", AsyncMock(side_effect=RuntimeError("boom"))
        )
        INGESTION_JOBS_PENDING.labels(status="queued").set(1)
        await ij.run_ingestion_job(2)
        assert job.status == "failed"
        assert _pending("queued") == 0 and _pending("running") == 0

    @pytest.mark.asyncio
    async def test_run_retry_then_success_clears_gauge(self, monkeypatch):
        from app.services import ingestion_jobs as ij
        from app.metrics import INGESTION_JOBS_PENDING

        job = SimpleNamespace(
            id=3, document_id=12, status="queued", attempts=0, max_attempts=2, error=None
        )
        doc = SimpleNamespace(id=12, status="parsing")
        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: _ingestion_session(job, doc))
        monkeypatch.setattr(
            ij.ingestion_service,
            "ingest_document",
            AsyncMock(side_effect=[RuntimeError("first"), None]),
        )
        monkeypatch.setattr(ij.asyncio, "sleep", AsyncMock())
        INGESTION_JOBS_PENDING.labels(status="queued").set(1)
        await ij.run_ingestion_job(3)
        assert job.status == "succeeded"
        assert _pending("queued") == 0 and _pending("running") == 0


# ── 6. 告警 YAML ───────────────────────────────────────────────

def test_alerts_yaml_contains_four_new_rules():
    import yaml
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "monitoring" / "alerts.yml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = data["groups"][0]["rules"]
    names = [rule["alert"] for rule in rules]
    assert names[:4] == [
        "ApiHighErrorRate", "ApiP95LatencyHigh", "IngestionFailures", "LlmCostSpike",
    ], "既有告警不能被删除或降级"
    for expected in (
        "RerankerFallbackRateHigh",
        "LlmFallbackRateHigh",
        "Bm25SnapshotFallback",
        "IngestionQueueBacklog",
    ):
        assert expected in names
    text = path.read_text(encoding="utf-8")
    for metric in (
        "rag_rerank_requests_total",
        "rag_llm_fallbacks_total",
        "rag_llm_requests_total",
        "rag_bm25_snapshot_fallbacks_total",
        "rag_ingestion_jobs_pending",
    ):
        assert metric in text
