"""End-to-end QA evaluation: correctness, citation quality, latency and cost.

Prerequisite: run ``scripts/eval_retrieval.py`` once so the synthetic knowledge
base exists in PostgreSQL.  The script intentionally does not fabricate results
when an API key or database is unavailable.

Example:
    python scripts/eval_end_to_end.py --limit 66
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from app.access import AccessScope  # noqa: E402
from app.config import settings  # noqa: E402
from app.database import AsyncSessionLocal, ensure_schema  # noqa: E402
from app.graph import _invoke_graph  # noqa: E402
from app.models.document import Document  # noqa: E402
from app.usage import track_usage  # noqa: E402
from scripts.eval_data import E2E_EVAL_ITEMS  # noqa: E402

OUTPUT_PATH = BACKEND_DIR / "output" / "end_to_end_result.md"


def _judge() -> ChatOpenAI:
    api_key = settings.judge_api_key or settings.openai_api_key
    if not api_key or "placeholder" in api_key or "your-key" in api_key:
        raise SystemExit("未配置 JUDGE_API_KEY / OPENAI_API_KEY，拒绝生成虚假评测结果")
    return ChatOpenAI(
        model=settings.judge_model,
        base_url=settings.judge_base_url,
        api_key=api_key,
        temperature=0.0,
        max_tokens=256,
    )


async def _judge_correct(llm: ChatOpenAI, question: str, reference: str, answer: str) -> int:
    response = await llm.ainvoke([
        SystemMessage(content=(
            "你是严格的 RAG 答案评审。只判断回答是否与参考答案语义一致且没有关键错误。"
            "输出 JSON：{\"correct\": 0 或 1}。"
        )),
        HumanMessage(content=(
            f"问题：{question}\n参考答案：{reference}\n待评回答：{answer}\n只输出 JSON。"
        )),
    ])
    match = re.search(r"\{[\s\S]*\}", response.content or "")
    if not match:
        return 0
    try:
        return 1 if int(json.loads(match.group(0)).get("correct", 0)) else 0
    except (ValueError, TypeError, json.JSONDecodeError):
        return 0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p / 100
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - pos) + ordered[high] * (pos - low)


def score_citations(citations, retrieved_chunks: list[dict], expected: str) -> tuple[int, int]:
    """Return (supported_citations, total_citations)."""
    chunk_map = {item.get("chunk_id"): item for item in retrieved_chunks}
    supported = 0
    for citation in citations:
        chunk = chunk_map.get(citation.chunk_id)
        if chunk and expected.lower() in (chunk.get("content") or "").lower():
            supported += 1
    return supported, len(citations)


async def run_eval(limit: int) -> dict:
    judge = _judge()
    scope = AccessScope()
    samples = E2E_EVAL_ITEMS[:limit]
    rows = []

    # Existing local databases predate tenant/owner columns.  Make the script
    # self-healing instead of forcing the operator to remember Alembic.
    await ensure_schema()

    async with AsyncSessionLocal() as db:
        doc_count = (
            await db.execute(select(func.count(Document.id)).where(*scope.conditions(Document)))
        ).scalar_one()
        if doc_count == 0:
            raise SystemExit("知识库为空，请先执行 scripts/eval_retrieval.py 构建评测语料")

        for index, item in enumerate(samples, 1):
            with track_usage() as usage:
                final_state, latency_ms = await _invoke_graph(
                    item["query"],
                    db,
                    access_scope=scope.to_dict(),
                )
            answer = final_state.get("answer", "")
            citations = final_state.get("citations", [])
            chunks = final_state.get("retrieved_chunks", [])
            expected = item["expected_evidence"]
            retrieval_hit = any(
                expected.lower() in (chunk.get("content") or "").lower()
                for chunk in chunks
            )
            supported, cited = score_citations(citations, chunks, expected)
            correct = await _judge_correct(
                judge,
                item["query"],
                item["reference_answer"],
                answer,
            )
            rows.append({
                **item,
                "answer": answer,
                "correct": correct,
                "retrieval_hit": int(retrieval_hit),
                "citation_precision": supported / cited if cited else 0.0,
                "citation_recall": 1.0 if supported else 0.0,
                "citation_valid": final_state.get("citation_valid", False),
                "latency_ms": latency_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cost_cny": usage.estimated_cost_cny,
            })
            print(
                f"[{index}/{len(samples)}] correct={correct} "
                f"hit={int(retrieval_hit)} citations={cited} {latency_ms}ms"
            )

    n = len(rows)
    latencies = [row["latency_ms"] for row in rows]
    return {
        "rows": rows,
        "n": n,
        "reranker_enabled": settings.reranker_enabled,
        "rerank_top_k": settings.rerank_top_k,
        "rerank_timeout": settings.rerank_timeout,
        "answer_correctness": statistics.mean(row["correct"] for row in rows),
        "retrieval_hit_rate": statistics.mean(row["retrieval_hit"] for row in rows),
        "citation_precision": statistics.mean(row["citation_precision"] for row in rows),
        "citation_recall": statistics.mean(row["citation_recall"] for row in rows),
        "citation_valid_rate": statistics.mean(bool(row["citation_valid"]) for row in rows),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "latency_mean_ms": statistics.mean(latencies),
        "avg_prompt_tokens": statistics.mean(row["prompt_tokens"] for row in rows),
        "avg_completion_tokens": statistics.mean(row["completion_tokens"] for row in rows),
        "avg_cost_cny": statistics.mean(row["cost_cny"] for row in rows),
        "total_cost_cny": sum(row["cost_cny"] for row in rows),
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# 端到端问答评测",
        "",
        f"- 样本数：{result['n']} 条（22 个事实 × 直配/同义/否定）",
        "- 链路：Agentic 编排 + 混合检索 + 引用强校验",
        f"- Reranker：enabled={result['reranker_enabled']}，"
        f"top_k={result['rerank_top_k']}，timeout={result['rerank_timeout']}s",
        "- 正确率：LLM Judge 对照标准答案；引用指标按期望证据人工标注计算",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| answer_correctness | {result['answer_correctness']:.2%} |",
        f"| retrieval_hit_rate | {result['retrieval_hit_rate']:.2%} |",
        f"| citation_precision | {result['citation_precision']:.2%} |",
        f"| citation_recall | {result['citation_recall']:.2%} |",
        f"| citation_valid_rate | {result['citation_valid_rate']:.2%} |",
        f"| latency_mean | {result['latency_mean_ms']:.0f} ms |",
        f"| latency_p50 | {result['latency_p50_ms']:.0f} ms |",
        f"| latency_p95 | {result['latency_p95_ms']:.0f} ms |",
        f"| avg_prompt_tokens | {result['avg_prompt_tokens']:.1f} |",
        f"| avg_completion_tokens | {result['avg_completion_tokens']:.1f} |",
        f"| avg_cost_cny | {result['avg_cost_cny']:.6f} |",
        f"| total_cost_cny | {result['total_cost_cny']:.6f} |",
        "",
        "> 成本按 `LLM_INPUT_PRICE_CNY_PER_MILLION` / "
        "`LLM_OUTPUT_PRICE_CNY_PER_MILLION` 计算，只包含系统 LLM 调用，不含 Judge。",
        "",
    ]
    return "\n".join(lines)


def build_json_report(result: dict) -> dict:
    """端到端评测的 JSON 结构（纯函数，供 eval_gate.py 读取）。

    只保留汇总指标，不写逐条问答内容，避免把用户问题/答案落到额外文件。
    """
    return {
        "suite": "end_to_end",
        "summary": {
            "n": int(result["n"]),
            "reranker_enabled": bool(result["reranker_enabled"]),
            "rerank_top_k": int(result["rerank_top_k"]),
            "rerank_timeout": float(result["rerank_timeout"]),
            "answer_correctness": float(result["answer_correctness"]),
            "retrieval_hit_rate": float(result["retrieval_hit_rate"]),
            "citation_precision": float(result["citation_precision"]),
            "citation_recall": float(result["citation_recall"]),
            "citation_valid_rate": float(result["citation_valid_rate"]),
            "latency_p50_ms": float(result["latency_p50_ms"]),
            "latency_p95_ms": float(result["latency_p95_ms"]),
            "latency_mean_ms": float(result["latency_mean_ms"]),
            "avg_prompt_tokens": float(result["avg_prompt_tokens"]),
            "avg_completion_tokens": float(result["avg_completion_tokens"]),
            "avg_cost_cny": float(result["avg_cost_cny"]),
            "total_cost_cny": float(result["total_cost_cny"]),
        },
    }


async def main_async(limit: int, dataset_only: bool, output: Path, json_output: Path) -> int:
    if not E2E_EVAL_ITEMS:
        raise SystemExit("端到端评测集为空")
    if dataset_only:
        print(f"end-to-end samples={len(E2E_EVAL_ITEMS)}")
        print(json.dumps(E2E_EVAL_ITEMS[:2], ensure_ascii=False, indent=2))
        return 0

    result = await run_eval(limit)
    markdown = render_markdown(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(
        json.dumps(build_json_report(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(markdown)
    print(f"结果已写入 {output} / {json_output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=len(E2E_EVAL_ITEMS))
    parser.add_argument("--dataset-only", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--json-output", type=Path, default=OUTPUT_PATH.with_suffix(".json"))
    args = parser.parse_args()
    return asyncio.run(
        main_async(args.limit, args.dataset_only, args.output, args.json_output)
    )


if __name__ == "__main__":
    sys.exit(main())
