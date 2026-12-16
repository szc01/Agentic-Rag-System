"""F26：评测质量门禁（fail-closed）与 CLI 退出码。"""
import json
import math

import pytest

from scripts.eval_gate import GateError, compare, load_report, main


def _retrieval(hit1=0.7455, mrr=0.7889, ndcg=0.8026, suite="retrieval") -> dict:
    return {
        "suite": suite,
        "n": 110,
        "metrics": {
            "full": {
                "hit_rate": {"1": hit1, "3": 0.8273, "5": 0.8455},
                "mrr": mrr,
                "ndcg_at_5": ndcg,
            }
        },
    }


def _e2e(correctness=1.0, valid=1.0, suite="end_to_end") -> dict:
    return {
        "suite": suite,
        "summary": {
            "n": 66,
            "answer_correctness": correctness,
            "citation_valid_rate": valid,
            "latency_p95_ms": 14879.0,
            "avg_cost_cny": 0.016604,
        },
    }


class TestCompare:
    def test_equal_reports_pass(self):
        report = compare(_retrieval(), _retrieval(), _e2e(), _e2e())
        assert report["passed"] is True
        assert len(report["checks"]) == 5

    def test_drop_beyond_threshold_fails(self):
        report = compare(_retrieval(), _retrieval(hit1=0.72), _e2e(), _e2e())
        assert report["passed"] is False
        failed = [c for c in report["checks"] if not c["passed"]]
        assert [c["metric"] for c in failed] == ["hit_rate@1"]

    def test_drop_equal_to_tolerance_passes(self):
        report = compare(
            _retrieval(hit1=0.75), _retrieval(hit1=0.73), _e2e(), _e2e(), max_drop=0.02
        )
        assert report["passed"] is True

    def test_improvement_passes(self):
        report = compare(_retrieval(), _retrieval(hit1=0.80, mrr=0.82), _e2e(), _e2e())
        assert report["passed"] is True

    def test_e2e_correctness_drop_fails(self):
        report = compare(_retrieval(), _retrieval(), _e2e(), _e2e(correctness=0.9))
        assert report["passed"] is False
        assert any(c["metric"] == "answer_correctness" and not c["passed"]
                   for c in report["checks"])

    def test_missing_metric_fails_closed(self):
        broken = _retrieval()
        del broken["metrics"]["full"]["mrr"]
        with pytest.raises(GateError, match="mrr"):
            compare(broken, _retrieval(), _e2e(), _e2e())

    def test_nan_metric_fails_closed(self):
        with pytest.raises(GateError, match="有限"):
            compare(_retrieval(mrr=math.nan), _retrieval(), _e2e(), _e2e())

    def test_suite_mismatch_fails_closed(self):
        with pytest.raises(GateError, match="suite"):
            compare(_retrieval(suite="other"), _retrieval(), _e2e(), _e2e())

    def test_negative_max_drop_rejected(self):
        with pytest.raises(GateError, match="max_drop"):
            compare(_retrieval(), _retrieval(), _e2e(), _e2e(), max_drop=-0.1)


class TestLoadAndCli:
    def test_invalid_json_fails(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(GateError, match="JSON"):
            load_report(path)

    def test_missing_file_fails(self, tmp_path):
        with pytest.raises(GateError, match="无法读取"):
            load_report(tmp_path / "missing.json")

    def _write(self, tmp_path):
        paths = {}
        for name, payload in (
            ("baseline_retrieval.json", _retrieval()),
            ("current_retrieval.json", _retrieval()),
            ("baseline_e2e.json", _e2e()),
            ("current_e2e.json", _e2e()),
        ):
            path = tmp_path / name
            path.write_text(json.dumps(payload), encoding="utf-8")
            paths[name] = path
        return paths

    def test_cli_exit_zero_on_pass(self, tmp_path):
        p = self._write(tmp_path)
        code = main([
            "--baseline-retrieval", str(p["baseline_retrieval.json"]),
            "--current-retrieval", str(p["current_retrieval.json"]),
            "--baseline-e2e", str(p["baseline_e2e.json"]),
            "--current-e2e", str(p["current_e2e.json"]),
        ])
        assert code == 0

    def test_cli_exit_one_on_fail(self, tmp_path):
        p = self._write(tmp_path)
        p["current_retrieval.json"].write_text(json.dumps(_retrieval(hit1=0.70)), encoding="utf-8")
        code = main([
            "--baseline-retrieval", str(p["baseline_retrieval.json"]),
            "--current-retrieval", str(p["current_retrieval.json"]),
            "--baseline-e2e", str(p["baseline_e2e.json"]),
            "--current-e2e", str(p["current_e2e.json"]),
        ])
        assert code == 1

    def test_cli_exit_one_on_missing_file(self, tmp_path):
        code = main([
            "--baseline-retrieval", str(tmp_path / "missing.json"),
            "--current-retrieval", str(tmp_path / "missing.json"),
            "--baseline-e2e", str(tmp_path / "missing.json"),
            "--current-e2e", str(tmp_path / "missing.json"),
        ])
        assert code == 1
