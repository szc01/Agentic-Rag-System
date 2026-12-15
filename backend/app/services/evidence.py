"""F21：证据充足性判定（统一门限）。

背景：修复前无论检索相关度多低，只要 ``hybrid_search`` 返回了 chunks，
``Synthesizer`` 就会调用 LLM 生成答案；``Critic.confidence_threshold`` 从未
参与判断。而 ``final_score`` 是 RRF 归一化分（top 结果天然接近 1.0），
不能当绝对相关度阈值。

判定优先级（只依赖实际存在的分数信号，不改变 retrieval 的合并/排序语义）：

1. 无 chunks → 证据不足（与开关无关：零结果必须拒答且不调 LLM）；
2. 任一条 ``rerank > 0`` → 用 ``max(rerank)`` 对比 ``evidence_min_rerank_score``
   （精排真的跑过时才用这个信号；超时降级会把 rerank 置 0）；
3. 否则存在 ``vector`` 信号 → 用 ``max(vector)`` 对比 ``evidence_min_vector_score``；
4. 否则（只有 ``final`` / ``bm25`` 的内部或评测数据）→ 跳过分数门限，
   只保留「零结果」门限，避免把既有测试/离线评测的构造数据误杀；
5. ``evidence_gate_enabled=False`` → 跳过分数门限，但零 chunks 仍判为不足。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from app.config import settings

logger = logging.getLogger(__name__)

# 判定结果里的原因标签（日志与测试用，不进响应体）
REASON_NO_CHUNKS = "no_chunks"
REASON_LOW_RERANK = "low_rerank"
REASON_LOW_VECTOR = "low_vector"
REASON_NO_ABSOLUTE_SCORE = "no_absolute_score"
REASON_GATE_DISABLED = "gate_disabled"
REASON_PASSED = "passed"


@dataclass(frozen=True)
class EvidenceDecision:
    """一次证据判定结果。``score`` 为触发判定时使用的 max 分数。"""

    sufficient: bool
    reason: str
    score_kind: Optional[str] = None
    score: Optional[float] = None
    threshold: Optional[float] = None


def _as_float(value: Any) -> Optional[float]:
    """把分数转成有限 float；None/布尔/非数值/NaN/Inf 一律 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _signals(item: Any) -> tuple[Optional[float], Optional[float]]:
    """读取一条结果的 (rerank, vector) 信号；缺失返回 None。

    支持两种输入：
      - 检索层 chunk dict：``{"scores": {"rerank": .., "vector": ..}}``
        （只有显式存在 ``vector`` 键才算「有 vector 信号」）；
      - ``RetrievalResult`` 或鸭子类型对象：``rerank_score`` / ``vector_score``。
    """
    scores = item.get("scores") if isinstance(item, dict) else None
    if isinstance(scores, dict):
        rerank = _as_float(scores.get("rerank"))
        vector = _as_float(scores.get("vector")) if "vector" in scores else None
        return rerank, vector

    rerank = _as_float(getattr(item, "rerank_score", None))
    vector = _as_float(getattr(item, "vector_score", None))
    return rerank, vector


def evaluate_evidence(
    chunks: Sequence[Any],
    *,
    enabled: Optional[bool] = None,
    min_rerank_score: Optional[float] = None,
    min_vector_score: Optional[float] = None,
) -> EvidenceDecision:
    """判断检索结果是否足以支撑回答（详见模块 docstring 的优先级）。

    ``enabled`` / 两个阈值默认在调用时读取 ``settings``（测试可 monkeypatch）；
    显式传参优先，便于单测边界。
    """
    enabled = settings.evidence_gate_enabled if enabled is None else enabled
    min_rerank_score = (
        settings.evidence_min_rerank_score
        if min_rerank_score is None
        else min_rerank_score
    )
    min_vector_score = (
        settings.evidence_min_vector_score
        if min_vector_score is None
        else min_vector_score
    )

    # 1. 零结果：与开关无关，永远判为不足
    if not chunks:
        return EvidenceDecision(False, REASON_NO_CHUNKS)

    # 5. 开关关闭：只留零结果门限
    if not enabled:
        return EvidenceDecision(True, REASON_GATE_DISABLED)

    reranks: list[float] = []
    vectors: list[float] = []
    for item in chunks:
        rerank, vector = _signals(item)
        if rerank is not None:
            reranks.append(rerank)
        if vector is not None:
            vectors.append(vector)

    # 2. rerank 优先（任一条 > 0 才视为精排真的跑过）
    positive_reranks = [s for s in reranks if s > 0]
    if positive_reranks:
        best = max(positive_reranks)
        decision = EvidenceDecision(
            best >= min_rerank_score,
            REASON_PASSED if best >= min_rerank_score else REASON_LOW_RERANK,
            score_kind="rerank",
            score=best,
            threshold=min_rerank_score,
        )
        if not decision.sufficient:
            logger.info(
                "证据不足（rerank %.4f < %.4f），跳过 LLM 直接拒答",
                best,
                min_rerank_score,
            )
        return decision

    # 3. vector 次之（显式存在 vector 信号才用）
    if vectors:
        best = max(vectors)
        decision = EvidenceDecision(
            best >= min_vector_score,
            REASON_PASSED if best >= min_vector_score else REASON_LOW_VECTOR,
            score_kind="vector",
            score=best,
            threshold=min_vector_score,
        )
        if not decision.sufficient:
            logger.info(
                "证据不足（vector %.4f < %.4f），跳过 LLM 直接拒答",
                best,
                min_vector_score,
            )
        return decision

    # 4. 只有 final/bm25：不做分数判断（内部/评测数据的构造口径）
    return EvidenceDecision(True, REASON_NO_ABSOLUTE_SCORE)


def has_sufficient_evidence(
    chunks: Sequence[Any],
    *,
    enabled: Optional[bool] = None,
    min_rerank_score: Optional[float] = None,
    min_vector_score: Optional[float] = None,
) -> bool:
    """``evaluate_evidence(...).sufficient`` 的布尔便捷入口。"""
    return evaluate_evidence(
        chunks,
        enabled=enabled,
        min_rerank_score=min_rerank_score,
        min_vector_score=min_vector_score,
    ).sufficient
