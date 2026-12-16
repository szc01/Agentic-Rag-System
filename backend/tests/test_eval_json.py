"""F26：评测脚本的 JSON 组装纯函数（不触发 DB / 模型）。"""
from scripts.eval_end_to_end import build_json_report as build_e2e_json
from scripts.eval_retrieval import build_report


def _metrics(hit1: float, mrr: float, ndcg: float) -> dict:
    return {
        "hit_rate": {1: hit1, 3: 0.8, 5: 0.9},
        "mrr": mrr,
        "ndcg_at_5": ndcg,
    }


def _eval_results() -> dict:
    row = {"category": "基线直配", "query": "q", "keyword": "kw", "results": []}
    return {
        "bm25": {"n": 1, "metrics": _metrics(0.70, 0.73, 0.74), "rows": [row]},
        "vector": {"n": 1, "metrics": _metrics(0.72, 0.77, 0.79), "rows": [row]},
        "hybrid": {"n": 1, "metrics": _metrics(0.69, 0.76, 0.79), "rows": [row]},
        "full": {"n": 1, "metrics": _metrics(0.7455, 0.7889, 0.8026), "rows": [row]},
    }


class TestRetrievalReport:
    def test_json_shape_and_string_hit_rate_keys(self):
        report = build_report(_eval_results(), {"documents": 22, "chunks": 402})
        payload = report["json"]

        assert payload["suite"] == "retrieval"
        assert payload["n"] == 1
        assert payload["knowledge_base"] == {"documents": 22, "chunks": 402}
        assert set(payload["metrics"]) == {"bm25", "vector", "hybrid", "full"}
        assert payload["metrics"]["full"]["hit_rate"]["1"] == 0.7455
        assert payload["metrics"]["full"]["mrr"] == 0.7889
        assert payload["metrics"]["full"]["ndcg_at_5"] == 0.8026
        assert "enhance" not in payload

    def test_enhance_metrics_included_when_present(self):
        report = build_report(
            _eval_results(),
            {"documents": 22, "chunks": 402},
            enhance_results={
                "enh_none": {"n": 1, "metrics": _metrics(0.74, 0.78, 0.80), "rows": [{"category": "基线直配", "query": "q", "keyword": "kw", "results": []}]},
                "enh_rewrite": {"n": 1, "metrics": _metrics(0.8, 0.83, 0.84), "rows": [{"category": "基线直配", "query": "q", "keyword": "kw", "results": []}]},
                "enh_hyde": {"n": 1, "metrics": _metrics(0.75, 0.79, 0.80), "rows": [{"category": "基线直配", "query": "q", "keyword": "kw", "results": []}]},
            },
        )
        assert report["json"]["enhance"]["enh_rewrite"]["hit_rate"]["1"] == 0.8

    def test_markdown_is_unchanged_builder_output(self):
        report = build_report(_eval_results(), {"documents": 22, "chunks": 402})
        assert report["markdown"].startswith("# 检索评测：四组消融对比")
        assert "## 汇总指标（消融）" in report["markdown"]

    def test_empty_results_are_safe(self):
        report = build_report({}, {"documents": 0, "chunks": 0})
        assert report["json"]["n"] == 0
        assert report["json"]["metrics"] == {}


class TestEndToEndReport:
    def test_summary_contains_required_fields(self):
        result = {
            "n": 66,
            "reranker_enabled": False,
            "rerank_top_k": 30,
            "rerank_timeout": 1.5,
            "answer_correctness": 1.0,
            "retrieval_hit_rate": 1.0,
            "citation_precision": 0.3343,
            "citation_recall": 1.0,
            "citation_valid_rate": 1.0,
            "latency_p50_ms": 5351.0,
            "latency_p95_ms": 14879.0,
            "latency_mean_ms": 6603.0,
            "avg_prompt_tokens": 4865.7,
            "avg_completion_tokens": 859.1,
            "avg_cost_cny": 0.016604,
            "total_cost_cny": 1.095862,
        }
        payload = build_e2e_json(result)

        assert payload["suite"] == "end_to_end"
        summary = payload["summary"]
        assert summary["n"] == 66
        assert summary["reranker_enabled"] is False
        assert summary["answer_correctness"] == 1.0
        assert summary["citation_valid_rate"] == 1.0
        assert summary["latency_p95_ms"] == 14879.0
        assert summary["avg_cost_cny"] == 0.016604
