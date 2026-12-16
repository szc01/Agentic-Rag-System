"""检索结果多样性选择（F25）。

检索链路的问题：同一文档的多个片段经常占满 top-k，用户看到的是「一篇文档的
五个片段」，而不是「五篇文档的关键信息」。这里把三件事收敛到一个纯函数：

1. 按 chunk_id 去重（保留 final_score 更高的那条）；
2. 单文档配额：贪心选择时跳过已达上限的文档；
3. MMR：``λ * 相关性 - (1-λ) * 与已选集合的最大余弦相似度``。

设计约束：
- 纯函数、不依赖数据库/配置对象，便于单测；配置由调用方读取后传入。
- 配额选不满 k 时按原顺序回填，保证返回条数 = min(k, 唯一候选数)，
  单文档语料不会被配额压成 1-2 条。
- 向量缺失/零向量/维度不一致时相似度按 0 处理（等价于按相关性排序），不抛错。
- ``mmr_enabled=False`` 且 ``max_per_document<=0`` 时只做去重，顺序与旧路径一致。
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

_EPSILON = 1e-12


def _score(item: Any) -> float:
    value = getattr(item, "final_score", 0.0)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _vector(item: Any) -> Optional[list[float]]:
    value = getattr(item, "embedding", None)
    if not isinstance(value, (list, tuple)) or not value:
        return None
    out: list[float] = []
    for raw in value:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        number = float(raw)
        if not math.isfinite(number):
            return None
        out.append(number)
    return out


def _cosine(a: list[float], b: list[float]) -> Optional[float]:
    if len(a) != len(b):
        return None
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= _EPSILON or norm_b <= _EPSILON:
        return None
    return dot / math.sqrt(norm_a * norm_b)


def _max_similarity(candidate: Any, selected: Sequence[Any]) -> float:
    cand_vec = _vector(candidate)
    if cand_vec is None:
        return 0.0
    best = 0.0
    found = False
    for item in selected:
        vec = _vector(item)
        if vec is None:
            continue
        sim = _cosine(cand_vec, vec)
        if sim is None:
            continue
        found = True
        if sim > best:
            best = sim
    return best if found else 0.0


def select_diverse_results(
    candidates: Sequence[Any],
    k: int,
    *,
    mmr_enabled: bool = True,
    mmr_lambda: float = 0.7,
    max_per_document: int = 2,
) -> list[Any]:
    """从候选里选出至多 k 条：去重 → 配额 → MMR → 回填。

    Args:
        candidates: 已按相关性排序的候选（通常是精排结果）
        k: 需要返回的条数
        mmr_enabled: 是否启用 MMR（False 时按原顺序取）
        mmr_lambda: 相关性权重，越界会钳制到 [0, 1]
        max_per_document: 单文档最多几条；<=0 表示不限制

    Returns:
        选中的候选列表（长度 = min(k, 去重后的候选数)）
    """
    if k <= 0:
        return []
    pool = list(candidates)
    if not pool:
        return []

    # 1. 按 chunk_id 去重：保留 final_score 更高的一条，位置取首次出现的位置
    best_by_id: dict[Any, Any] = {}
    order: list[Any] = []
    for item in pool:
        chunk_id = getattr(item, "chunk_id", None)
        # chunk_id 缺失时按对象身份去重，避免把无关候选折叠成一条
        key = chunk_id if chunk_id is not None else ("object", id(item))
        previous = best_by_id.get(key)
        if previous is None:
            best_by_id[key] = item
            order.append(key)
        elif _score(item) > _score(previous):
            best_by_id[key] = item
    unique = [best_by_id[key] for key in order]

    quota = int(max_per_document) if max_per_document else 0
    lam = 1.0
    try:
        lam = float(mmr_lambda)
    except (TypeError, ValueError):
        lam = 0.7
    lam = min(1.0, max(0.0, lam))

    selected: list[Any] = []
    selected_ids: set[int] = set()
    counts: dict[Any, int] = {}
    remaining = list(unique)

    while remaining and len(selected) < k:
        best_index: Optional[int] = None
        best_value: Optional[float] = None

        for index, item in enumerate(remaining):
            doc_id = getattr(item, "document_id", None)
            # document_id 缺失的候选不纳入配额（配额只约束能识别的文档）
            if quota > 0 and doc_id is not None and counts.get(doc_id, 0) >= quota:
                continue

            relevance = _score(item)
            if mmr_enabled and selected:
                similarity = _max_similarity(item, selected)
                value = lam * relevance - (1.0 - lam) * similarity
            else:
                value = relevance

            if best_value is None or value > best_value + _EPSILON:
                best_value = value
                best_index = index

        if best_index is None:
            break

        chosen = remaining.pop(best_index)
        selected.append(chosen)
        selected_ids.add(id(chosen))
        doc_id = getattr(chosen, "document_id", None)
        counts[doc_id] = counts.get(doc_id, 0) + 1

    # 2. 配额导致选不满：按原顺序回填（不重复），单文档语料也能补到 k 条
    if len(selected) < k:
        for item in unique:
            if len(selected) >= k:
                break
            if id(item) in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(id(item))

    return selected[:k]
