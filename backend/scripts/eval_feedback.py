"""用户反馈汇总与坏例导出（F26）。

数据源：`query_logs.user_feedback`（`helpful` / `not_helpful`，空串表示未反馈）。
输出：
- `backend/output/feedback_report.md`：helpful rate、按执行路径分组、按置信度分桶、
  最近 not_helpful 列表；
- 可选 `--export-bad-cases`：JSONL，每行一个 not_helpful 坏例，只含
  `query_log_id/question/confidence/use_agentic/created_at`，不含 tenant/owner 等敏感字段。

聚合函数是纯函数，测试不需要数据库；查询入口 `load_feedback()` 接受任意带
`execute()` 的会话，便于注入假 session。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

OUTPUT_PATH = BACKEND_DIR / "output" / "feedback_report.md"
DEFAULT_BAD_CASES_PATH = BACKEND_DIR / "output" / "bad_cases.jsonl"

# (标签, 下界含, 上界不含)
CONFIDENCE_BUCKETS = (
    ("<0.3", 0.0, 0.3),
    ("0.3-0.6", 0.3, 0.6),
    ("0.6-0.8", 0.6, 0.8),
    (">=0.8", 0.8, float("inf")),
)


def _value(row: Any, name: str, default=None):
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _feedback(row: Any) -> str:
    raw = _value(row, "user_feedback", "")
    return str(raw or "").strip().lower()


def _confidence(row: Any) -> float:
    raw = _value(row, "confidence_score", 0.0)
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if number != number or number in (float("inf"), float("-inf")):
        return 0.0
    # 置信度理论上在 [0, 1]；历史/异常数据可能越界，钳制后再分桶，
    # 否则负数会掉进 CONFIDENCE_BUCKETS[-1]（>=0.8）的兜底分支。
    return min(1.0, max(0.0, number))


def _bucket_label(confidence: float) -> str:
    for label, low, high in CONFIDENCE_BUCKETS:
        if low <= confidence < high:
            return label
    return CONFIDENCE_BUCKETS[-1][0]


def _created_at(row: Any) -> datetime | None:
    raw = _value(row, "created_at", None)
    return raw if isinstance(raw, datetime) else None


def _created_at_text(row: Any) -> str | None:
    value = _created_at(row)
    return value.isoformat(sep=" ", timespec="seconds") if value else None


def aggregate_feedback(rows: Iterable[Any], recent_limit: int = 20) -> dict:
    """聚合反馈记录，返回可直接渲染/序列化的汇总 dict。"""
    helpful = 0
    not_helpful = 0
    by_agentic: dict[str, dict[str, int]] = {
        "agentic": {"helpful": 0, "not_helpful": 0},
        "single_pass": {"helpful": 0, "not_helpful": 0},
    }
    buckets = {
        label: {"helpful": 0, "not_helpful": 0} for label, _low, _high in CONFIDENCE_BUCKETS
    }
    recent: list[dict] = []

    for row in rows:
        feedback = _feedback(row)
        if feedback not in ("helpful", "not_helpful"):
            continue

        if feedback == "helpful":
            helpful += 1
        else:
            not_helpful += 1

        path_key = "agentic" if bool(_value(row, "use_agentic", False)) else "single_pass"
        by_agentic[path_key][feedback] += 1

        confidence = _confidence(row)
        buckets[_bucket_label(confidence)][feedback] += 1

        if feedback == "not_helpful":
            recent.append({
                "id": _value(row, "id", None),
                "question": _value(row, "question", "") or "",
                "confidence": confidence,
                "use_agentic": bool(_value(row, "use_agentic", False)),
                "created_at": _created_at_text(row),
            })

    total = helpful + not_helpful
    recent.sort(key=lambda item: item["created_at"] or "", reverse=True)

    def _rate(part: int, whole: int) -> float:
        return part / whole if whole else 0.0

    return {
        "total": total,
        "helpful": helpful,
        "not_helpful": not_helpful,
        "helpful_rate": _rate(helpful, total),
        "by_agentic": {
            key: {**counts, "total": counts["helpful"] + counts["not_helpful"],
                  "helpful_rate": _rate(counts["helpful"],
                                        counts["helpful"] + counts["not_helpful"])}
            for key, counts in by_agentic.items()
        },
        "by_confidence": [
            {
                "bucket": label,
                **buckets[label],
                "total": buckets[label]["helpful"] + buckets[label]["not_helpful"],
                "helpful_rate": _rate(buckets[label]["helpful"],
                                      buckets[label]["helpful"] + buckets[label]["not_helpful"]),
            }
            for label, _low, _high in CONFIDENCE_BUCKETS
        ],
        "recent_not_helpful": recent[: max(0, int(recent_limit))],
    }


def render_markdown(summary: dict, days: int | None = None, tenant_id: str | None = None) -> str:
    """把 aggregate_feedback() 的结果渲染成 Markdown。"""
    scope = []
    if days is not None:
        scope.append(f"最近 {days} 天")
    if tenant_id:
        scope.append(f"租户 `{tenant_id}`")
    title = "用户反馈报告" + (f"（{'，'.join(scope)}）" if scope else "")

    lines = [f"# {title}", ""]
    lines.append(f"- 反馈总数：**{summary['total']}**")
    lines.append(f"- helpful：{summary['helpful']} / not_helpful：{summary['not_helpful']}")
    lines.append(f"- helpful rate：**{summary['helpful_rate']:.2%}**")

    lines.extend([
        "",
        "## 按执行路径",
        "",
        "| 路径 | helpful | not_helpful | helpful rate |",
        "|---|---|---|---|",
    ])
    for key, label in (("agentic", "Agentic 多步"), ("single_pass", "单轮检索")):
        item = summary["by_agentic"][key]
        lines.append(
            f"| {label} | {item['helpful']} | {item['not_helpful']} | {item['helpful_rate']:.2%} |"
        )

    lines.extend([
        "",
        "## 按置信度分桶",
        "",
        "| 置信度 | helpful | not_helpful | helpful rate |",
        "|---|---|---|---|",
    ])
    for item in summary["by_confidence"]:
        lines.append(
            f"| {item['bucket']} | {item['helpful']} | {item['not_helpful']} "
            f"| {item['helpful_rate']:.2%} |"
        )

    lines.extend(["", "## 最近 not_helpful", ""])
    if not summary["recent_not_helpful"]:
        lines.append("暂无 not_helpful 反馈。")
    else:
        lines.extend([
            "| 时间 | 问题 | 置信度 | 路径 |",
            "|---|---|---|---|",
        ])
        for item in summary["recent_not_helpful"]:
            question = " ".join(str(item["question"]).split())
            if len(question) > 120:
                question = question[:117] + "..."
            path = "Agentic" if item["use_agentic"] else "单轮"
            lines.append(
                f"| {item['created_at'] or '-'} | {question} | {item['confidence']:.3f} | {path} |"
            )

    return "\n".join(lines) + "\n"


def bad_case_records(rows: Iterable[Any]) -> list[dict]:
    """只导出 not_helpful，且不包含 tenant_id / owner_id / answer 等字段。"""
    records = []
    for row in rows:
        if _feedback(row) != "not_helpful":
            continue
        records.append({
            "query_log_id": _value(row, "id", None),
            "question": _value(row, "question", "") or "",
            "confidence": _confidence(row),
            "use_agentic": bool(_value(row, "use_agentic", False)),
            "created_at": _created_at_text(row),
        })
    records.sort(key=lambda item: item["created_at"] or "", reverse=True)
    return records


def write_jsonl(records: Iterable[dict], path: str | Path) -> Path:
    """写 UTF-8 JSONL（每条一行，`ensure_ascii=False`）。"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output


async def load_feedback(db, *, tenant_id: str | None = None, days: int | None = None,
                        now: datetime | None = None) -> list:
    """从 QueryLog 读取已反馈记录；`days` 同时限定下界与上界。"""
    from sqlalchemy import select
    from app.models.query_log import QueryLog
    from app.utils.time import utc_now_naive

    stmt = select(QueryLog).where(QueryLog.user_feedback.in_(("helpful", "not_helpful")))
    if tenant_id:
        stmt = stmt.where(QueryLog.tenant_id == tenant_id)
    if days is not None:
        if days <= 0:
            raise ValueError("days 必须为正整数")
        end = now or utc_now_naive()
        start = end - timedelta(days=days)
        stmt = stmt.where(QueryLog.created_at >= start, QueryLog.created_at <= end)
    stmt = stmt.order_by(QueryLog.created_at.desc())

    result = await db.execute(stmt)
    return list(result.scalars().all())


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用户反馈汇总 / 坏例导出")
    parser.add_argument("--days", type=int, default=30,
                        help="统计最近 N 天（含上下界），默认 30")
    parser.add_argument("--tenant-id", default=None, help="只统计指定租户")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--export-bad-cases", nargs="?", const=str(DEFAULT_BAD_CASES_PATH), default=None,
        help=f"导出 not_helpful JSONL；不带路径时写 {DEFAULT_BAD_CASES_PATH}",
    )
    return parser.parse_args(argv)


async def main_async(args: argparse.Namespace) -> int:
    if args.days <= 0:
        print("[feedback] --days 必须为正整数", file=sys.stderr)
        return 2

    from app.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        rows = await load_feedback(db, tenant_id=args.tenant_id, days=args.days)

    summary = aggregate_feedback(rows)
    markdown = render_markdown(summary, days=args.days, tenant_id=args.tenant_id)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"结果已写入 {args.output}")

    if args.export_bad_cases:
        path = write_jsonl(bad_case_records(rows), args.export_bad_cases)
        print(f"坏例已导出：{path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(main_async(_parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
