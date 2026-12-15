"""F26：用户反馈聚合 / 坏例导出（纯函数 + 可注入假 session）。"""
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from scripts.eval_feedback import (
    aggregate_feedback,
    bad_case_records,
    load_feedback,
    render_markdown,
    write_jsonl,
)


def _row(
    row_id=1,
    feedback="helpful",
    agentic=False,
    confidence=0.5,
    question="问题",
    created_at=None,
):
    return SimpleNamespace(
        id=row_id,
        user_feedback=feedback,
        use_agentic=agentic,
        confidence_score=confidence,
        question=question,
        created_at=created_at or datetime(2026, 12, 1, 12, 0, 0),
        tenant_id="tenant-a",
        owner_id=7,
        answer="不应导出的答案",
    )


class TestAggregate:
    def test_empty_rows(self):
        summary = aggregate_feedback([])
        assert summary["total"] == 0
        assert summary["helpful_rate"] == 0.0
        assert summary["recent_not_helpful"] == []
        assert all(item["total"] == 0 for item in summary["by_confidence"])

    def test_counts_and_rate(self):
        summary = aggregate_feedback([
            _row(1, "helpful"),
            _row(2, "helpful"),
            _row(3, "not_helpful"),
            _row(4, ""),          # 未反馈，忽略
            _row(5, "unknown"),   # 非法值，忽略
        ])
        assert summary["total"] == 3
        assert summary["helpful"] == 2
        assert summary["not_helpful"] == 1
        assert summary["helpful_rate"] == pytest.approx(2 / 3)

    def test_confidence_bucket_boundaries(self):
        summary = aggregate_feedback([
            _row(1, "helpful", confidence=0.299),
            _row(2, "helpful", confidence=0.3),
            _row(3, "helpful", confidence=0.599),
            _row(4, "helpful", confidence=0.6),
            _row(5, "helpful", confidence=0.799),
            _row(6, "helpful", confidence=0.8),
        ])
        counts = {item["bucket"]: item["total"] for item in summary["by_confidence"]}
        assert counts == {"<0.3": 1, "0.3-0.6": 2, "0.6-0.8": 2, ">=0.8": 1}

    def test_confidence_out_of_range_is_clamped(self):
        summary = aggregate_feedback([
            _row(1, "helpful", confidence=-0.2),
            _row(2, "helpful", confidence=1.5),
            _row(3, "helpful", confidence=float("nan")),
            _row(4, "helpful", confidence="not-a-number"),
        ])
        counts = {item["bucket"]: item["total"] for item in summary["by_confidence"]}
        # 负数钳到 0；超上限钳到 1；NaN / 非数值仍回退 0
        assert counts == {"<0.3": 3, "0.3-0.6": 0, "0.6-0.8": 0, ">=0.8": 1}

    def test_agentic_grouping(self):
        summary = aggregate_feedback([
            _row(1, "helpful", agentic=True),
            _row(2, "not_helpful", agentic=True),
            _row(3, "helpful", agentic=False),
        ])
        assert summary["by_agentic"]["agentic"]["total"] == 2
        assert summary["by_agentic"]["agentic"]["helpful_rate"] == 0.5
        assert summary["by_agentic"]["single_pass"]["total"] == 1
        assert summary["by_agentic"]["single_pass"]["helpful_rate"] == 1.0

    def test_recent_not_helpful_sorted_desc(self):
        summary = aggregate_feedback([
            _row(1, "not_helpful", created_at=datetime(2026, 12, 1, 9)),
            _row(2, "not_helpful", created_at=datetime(2026, 12, 3, 9)),
            _row(3, "helpful", created_at=datetime(2026, 12, 2, 9)),
        ])
        assert [item["id"] for item in summary["recent_not_helpful"]] == [2, 1]

    def test_markdown_empty_state(self):
        markdown = render_markdown(aggregate_feedback([]), days=30)
        assert "暂无 not_helpful 反馈" in markdown
        assert "helpful rate：**0.00%**" in markdown


class TestBadCaseExport:
    def test_only_not_helpful_and_no_sensitive_fields(self):
        rows = [
            _row(1, "not_helpful", question="坏例一"),
            _row(2, "helpful", question="好例"),
            _row(3, "", question="未反馈"),
        ]
        records = bad_case_records(rows)
        assert len(records) == 1
        assert records[0]["query_log_id"] == 1
        assert records[0]["question"] == "坏例一"
        assert set(records[0]) == {
            "query_log_id", "question", "confidence", "use_agentic", "created_at",
        }
        for forbidden in ("tenant_id", "owner_id", "answer"):
            assert forbidden not in records[0]

    def test_jsonl_serialization_safe(self, tmp_path):
        records = bad_case_records([_row(1, "not_helpful", question="含\"引号\"与 emoji 😀")])
        path = write_jsonl(records, tmp_path / "bad.jsonl")
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        payload = json.loads(lines[0])
        assert payload["question"] == "含\"引号\"与 emoji 😀"
        assert isinstance(payload["created_at"], str)


class _Scalars:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return _Scalars(self._rows)


class _Session:
    def __init__(self, rows):
        self.rows = rows
        self.stmt = None

    async def execute(self, stmt):
        self.stmt = stmt
        return _Result(self.rows)


class TestLoadFeedback:
    @pytest.mark.asyncio
    async def test_days_has_lower_and_upper_bounds_and_tenant_filter(self):
        rows = [_row(1, "helpful"), _row(2, "not_helpful")]
        session = _Session(rows)

        got = await load_feedback(
            session, tenant_id="tenant-a", days=7, now=datetime(2026, 12, 15, 0, 0, 0)
        )

        assert got == rows
        sql = str(session.stmt.compile(compile_kwargs={"literal_binds": True}))
        assert "query_logs.tenant_id = 'tenant-a'" in sql
        assert "query_logs.created_at >=" in sql
        assert "query_logs.created_at <=" in sql
        assert "2026-12-08" in sql
        assert "2026-12-15" in sql

    @pytest.mark.asyncio
    async def test_non_positive_days_rejected(self):
        with pytest.raises(ValueError):
            await load_feedback(_Session([]), days=0)
