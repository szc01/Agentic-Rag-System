"""Prometheus metrics for API, retrieval, ingestion and LLM cost."""
from __future__ import annotations

from typing import Any

Counter: Any
Histogram: Any
Gauge: Any

try:
    from prometheus_client import Counter as _PromCounter, Gauge as _PromGauge, Histogram as _PromHistogram

    Counter = _PromCounter
    Histogram = _PromHistogram
    Gauge = _PromGauge
except ImportError:  # Local dev before `pip install -r requirements.txt`
    class _Metric:
        def labels(self, *args, **kwargs):
            return self

        def inc(self, *args, **kwargs):
            return None

        def dec(self, *args, **kwargs):
            return None

        def set(self, *args, **kwargs):
            return None

        def observe(self, *args, **kwargs):
            return None

    def _fallback_counter(*args, **kwargs):
        return _Metric()

    def _fallback_histogram(*args, **kwargs):
        return _Metric()

    def _fallback_gauge(*args, **kwargs):
        return _Metric()

    Counter = _fallback_counter
    Histogram = _fallback_histogram
    Gauge = _fallback_gauge

HTTP_REQUESTS = Counter(
    "rag_http_requests_total",
    "HTTP requests by route/status",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request duration",
    ["method", "route"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
RETRIEVAL_REQUESTS = Counter(
    "rag_retrieval_requests_total",
    "Retrieval calls by mode/result",
    ["mode", "result"],
)
INGESTION_JOBS = Counter(
    "rag_ingestion_jobs_total",
    "Ingestion job outcomes",
    ["status"],
)
LLM_TOKENS = Counter(
    "rag_llm_tokens_total",
    "LLM tokens by request path",
    ["token_type", "path"],
)
LLM_COST_CNY = Counter(
    "rag_llm_estimated_cost_cny_total",
    "Estimated LLM cost in CNY",
    ["path"],
)
# F09：LLM 降级计数。label 必须低基数：
#   role   ∈ planner / critic / synthesizer / enhancer
#   reason ∈ circuit_open / timeout / error
LLM_FALLBACKS = Counter(
    "rag_llm_fallbacks_total",
    "LLM fallback (degraded) events by role/reason",
    ["role", "reason"],
)

# ── F31：可观测性补全 ─────────────────────────────────────────
# Reranker：ok=正常返回；fallback=超时/异常后降级；error=未降级直接抛错。
RERANK_REQUESTS = Counter(
    "rag_rerank_requests_total",
    "Reranker calls by result",
    ["result"],
)
RERANKER_FALLBACKS = Counter(
    "rag_reranker_fallbacks_total",
    "Reranker fallback events by reason",
    ["reason"],
)
# BM25 快照 fallback：只在 ensure_index 实际全量重建时计数。
BM25_SNAPSHOT_FALLBACKS = Counter(
    "rag_bm25_snapshot_fallbacks_total",
    "BM25 snapshot fallbacks that triggered a full rebuild",
    ["reason"],
)
# Critic 最终迭代轮数：每次 Agentic 查询/报告结束 observe 一次。
CRITIC_ITERATIONS = Histogram(
    "rag_critic_iterations",
    "Final critic iteration count per Agentic query",
    buckets=(1, 2, 3, 4, 5),
)
# Agent 阶段耗时：planning / retrieval / critic / synthesis。
STAGE_DURATION = Histogram(
    "rag_stage_duration_seconds",
    "Agent stage duration",
    ["stage"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
# LLM 调用结果：role 仅四个固定角色；result 为 success/failure/circuit_open。
LLM_REQUESTS = Counter(
    "rag_llm_requests_total",
    "LLM calls by role and result",
    ["role", "result"],
)
# 入库积压：只保留 queued/running 两个状态，终态由 Counter 记录。
INGESTION_JOBS_PENDING = Gauge(
    "rag_ingestion_jobs_pending",
    "Pending ingestion jobs by status",
    ["status"],
)
