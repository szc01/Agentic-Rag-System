"""Prometheus metrics for API, retrieval, ingestion and LLM cost."""
from __future__ import annotations

try:
    from prometheus_client import Counter, Histogram
except ImportError:  # Local dev before `pip install -r requirements.txt`
    class _Metric:
        def labels(self, *args, **kwargs):
            return self

        def inc(self, *args, **kwargs):
            return None

        def observe(self, *args, **kwargs):
            return None

    def Counter(*args, **kwargs):
        return _Metric()

    def Histogram(*args, **kwargs):
        return _Metric()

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
