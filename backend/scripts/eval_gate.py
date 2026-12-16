"""评测质量门禁（F26）：比较 baseline / current JSON，质量指标下降超阈值即失败。

设计原则：
- **fail-closed**：文件缺失、JSON 非法、suite 不匹配、指标缺失或 NaN/Inf，一律
  返回退出码 1，不允许「读不到就当通过」。
- 只对质量指标设门限：检索 full 配置的 hit_rate@1 / MRR / nDCG@5，端到端
  answer_correctness / citation_valid_rate；延迟与成本只打印信息，不参与判定。
- 纯函数 + 薄 CLI，测试不需要 DB / 模型。

用法（在 backend 目录执行）：
    python scripts/eval_gate.py \
        --baseline-retrieval output/baseline_retrieval.json \
        --current-retrieval output/eval_result.json \
        --baseline-e2e output/baseline_end_to_end.json \
        --current-e2e output/end_to_end_result.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_MAX_DROP = 0.02

RETRIEVAL_METRICS = (
    ("hit_rate@1", ("metrics", "full", "hit_rate", "1")),
    ("mrr", ("metrics", "full", "mrr")),
    ("ndcg_at_5", ("metrics", "full", "ndcg_at_5")),
)

E2E_METRICS = (
    ("answer_correctness", ("summary", "answer_correctness")),
    ("citation_valid_rate", ("summary", "citation_valid_rate")),
)

E2E_INFO_METRICS = (
    ("latency_p95_ms", ("summary", "latency_p95_ms")),
    ("avg_cost_cny", ("summary", "avg_cost_cny")),
)


class GateError(RuntimeError):
    """门禁输入不完整/非法（fail-closed）。"""


def load_report(path: str | Path) -> dict:
    """读取 JSON 报告；任何读取/解析失败都抛 GateError。"""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GateError(f"无法读取 {file_path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GateError(f"{file_path} 不是合法 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise GateError(f"{file_path} 顶层必须是对象")
    return data


def _dig(data: dict, path: tuple[str, ...]) -> float:
    current = data
    for key in path:
        if not isinstance(current, dict) or key not in current:
            raise GateError(f"缺少指标 {'.'.join(path)}")
        current = current[key]
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        raise GateError(f"指标 {'.'.join(path)} 不是数值: {current!r}")
    number = float(current)
    if not math.isfinite(number):
        raise GateError(f"指标 {'.'.join(path)} 不是有限数值: {current!r}")
    return number


def _check_suite(report: dict, expected: str, label: str) -> None:
    if report.get("suite") != expected:
        raise GateError(f"{label} 的 suite 应为 {expected!r}，实际 {report.get('suite')!r}")


def _compare_metrics(
    baseline: dict,
    current: dict,
    metrics: tuple[tuple[str, tuple[str, ...]], ...],
    suite: str,
    max_drop: float,
) -> list[dict]:
    checks = []
    for name, path in metrics:
        before = _dig(baseline, path)
        after = _dig(current, path)
        drop = before - after
        checks.append({
            "suite": suite,
            "metric": name,
            "baseline": before,
            "current": after,
            "drop": drop,
            "passed": drop <= max_drop + 1e-12,
        })
    return checks


def compare(
    baseline_retrieval: dict,
    current_retrieval: dict,
    baseline_e2e: dict,
    current_e2e: dict,
    max_drop: float = DEFAULT_MAX_DROP,
) -> dict:
    """比较两份检索报告 + 两份端到端报告，返回判定结果。

    Raises:
        GateError: 输入结构不合法、缺指标、suite 不匹配或 max_drop 非法。
    """
    try:
        threshold = float(max_drop)
    except (TypeError, ValueError) as exc:
        raise GateError(f"max_drop 不是数值: {max_drop!r}") from exc
    if not math.isfinite(threshold) or threshold < 0:
        raise GateError(f"max_drop 必须是非负有限数: {max_drop!r}")

    _check_suite(baseline_retrieval, "retrieval", "baseline_retrieval")
    _check_suite(current_retrieval, "retrieval", "current_retrieval")
    _check_suite(baseline_e2e, "end_to_end", "baseline_e2e")
    _check_suite(current_e2e, "end_to_end", "current_e2e")

    checks = _compare_metrics(
        baseline_retrieval, current_retrieval, RETRIEVAL_METRICS, "retrieval", threshold
    )
    checks.extend(
        _compare_metrics(
            baseline_e2e, current_e2e, E2E_METRICS, "end_to_end", threshold
        )
    )

    info = {}
    for name, path in E2E_INFO_METRICS:
        try:
            info[name] = _dig(current_e2e, path)
        except GateError:
            info[name] = None

    return {
        "passed": all(item["passed"] for item in checks),
        "max_drop": threshold,
        "checks": checks,
        "info": info,
    }


def _format_check(item: dict) -> str:
    status = "PASS" if item["passed"] else "FAIL"
    return (
        f"[{status}] {item['suite']}/{item['metric']}: "
        f"{item['baseline']:.4f} -> {item['current']:.4f} "
        f"(drop {item['drop']:+.4f})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测质量门禁（fail-closed）")
    parser.add_argument("--baseline-retrieval", type=Path, required=True)
    parser.add_argument("--current-retrieval", type=Path, required=True)
    parser.add_argument("--baseline-e2e", type=Path, required=True)
    parser.add_argument("--current-e2e", type=Path, required=True)
    parser.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP,
                        help=f"允许的绝对下降，默认 {DEFAULT_MAX_DROP}")
    args = parser.parse_args(argv)

    try:
        report = compare(
            load_report(args.baseline_retrieval),
            load_report(args.current_retrieval),
            load_report(args.baseline_e2e),
            load_report(args.current_e2e),
            max_drop=args.max_drop,
        )
    except GateError as exc:
        print(f"[eval-gate] FAIL: {exc}", file=sys.stderr)
        return 1

    for item in report["checks"]:
        print(_format_check(item))
    for name, value in report["info"].items():
        print(f"[INFO] {name}: {value}")
    print(f"[eval-gate] {'PASS' if report['passed'] else 'FAIL'} "
          f"(max_drop={report['max_drop']})")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
