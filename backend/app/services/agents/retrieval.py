"""Retrieval Agent：执行单次子查询的混合检索"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from app.config import settings
from app.services.embedding import embedding_service
from app.services.retriever import HybridRetriever, RetrievalResult, retriever
from app.services.agents.types import GraphState, SubQuery
from app.access import AccessScope
from app.retrieval_filters import coerce_filters

logger = logging.getLogger(__name__)

# F12：每个子查询的检索条数。编排边界（graph._normalize_top_k）已经归一化过一次，
# 这里再钳制一次作为最后一道防线（直接构造 state 调用 retrieve 的内部路径也受约束）。
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20


def _resolve_top_k(value) -> int:
    """state["top_k"] → [1, 20] 内的整数；缺省/非法值回落到 5。"""
    if value is None:
        return DEFAULT_TOP_K
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_TOP_K
    return max(MIN_TOP_K, min(number, MAX_TOP_K))


class RetrievalAgent:
    """
    检索执行 Agent。

    输入：当前子查询（来自 State.current_query_index 对应的 plan 项）
    动作：调用 HybridRetriever.hybrid_search() 执行检索
    输出：追加到 State.retrieved_chunks

    注意：这个 Agent 不做判断，只负责"拿到结果"。
    """

    def __init__(self):
        self.retriever: Optional[HybridRetriever] = retriever

    def set_retriever(self, retriever: HybridRetriever):
        """注入 Retriever 实例（由外部初始化后传入，测试用）"""
        self.retriever = retriever

    async def retrieve(
        self,
        state: GraphState,
        db,  # AsyncSession
    ) -> dict:
        """
        执行当前子查询的检索，将结果追加到 state。

        Args:
            state: 当前图状态（读取 plan / current_query_index）
            db: 数据库会话

        Returns:
            需要更新的 state 字段字典
        """
        plan: list[SubQuery] = state.get("plan", [])
        idx = state.get("current_query_index", 0)

        if idx >= len(plan):
            logger.warning(f"Retrieval: 子查询索引 {idx} 超出范围（共 {len(plan)} 个）")
            return {}

        # 鉴权开启时必须带 scope：graph 会把 API/MCP 解析好的 scope 放进 state，
        # 这里为空说明编排入口漏传（或有人手工拼 state）。在向量化之前就拦住，
        # 既不白烧一次 embedding，也不会让 retriever 拿到 None 去查全库。
        # 用 `not raw_scope` 而不是 `is None`：`{}` 同样说明上游把 scope 丢了
        # （AccessScope.from_dict({}) → None），不能指望下游 retriever 兜底。
        raw_scope = state.get("access_scope")
        if not raw_scope and settings.auth_enabled:
            raise RuntimeError("检索缺少 access_scope（鉴权开启时不允许全库检索）")

        sub_query = plan[idx]
        logger.info(f"Retrieval [{idx+1}/{len(plan)}]: {sub_query.query}")

        # F29：过滤条件与 access_scope 一起从 state 读取；Critic 追加的子查询仍在
        # 同一轮 state/plan 里执行，因此自动继承同一份条件，不需要单独传递。
        filters = coerce_filters(state.get("filters"))

        # 1. 向量化查询（模型推理是 CPU 阻塞，丢线程池）
        query_embedding = await asyncio.to_thread(
            embedding_service.embed_query, sub_query.query
        )

        # 2. 混合检索
        # F12：条数来自 state["top_k"]（graph 已归一化；这里再钳制一次）。
        # 缺省仍是 5，与 REST/MCP 的默认值一致。
        top_k = _resolve_top_k(state.get("top_k"))
        results: list[RetrievalResult] = []
        if self.retriever:
            access_scope = AccessScope.from_dict(raw_scope)
            results = await self.retriever.hybrid_search(
                query=sub_query.query,
                query_embedding=query_embedding,
                db=db,
                top_k=top_k,
                access_scope=access_scope,
                filters=filters,
            )

        # 3. 转为 dict 追加到 state
        chunk_dicts = [
            {
                "chunk_id": r.chunk_id,
                "content": r.content,
                "document_id": r.document_id,
                "document_title": r.document_title,
                "metadata": r.metadata,
                # F20：引用定位用的片段序号（metadata.page_num 已在 metadata 里）
                "chunk_index": r.chunk_index,
                "scores": {
                    "bm25": round(r.bm25_score, 4),
                    "vector": round(r.vector_score, 4),
                    "rerank": round(r.rerank_score, 4),
                    "final": round(r.final_score, 4),
                },
                "sub_query_index": idx,
                "sub_query": sub_query.query,
            }
            for r in results
        ]

        existing = state.get("retrieved_chunks", [])
        updated_chunks = self._merge_chunks(existing, chunk_dicts)

        logger.info(
            f"  → 检索到 {len(chunk_dicts)} 条片段，"
            f"去重/预算后累计 {len(updated_chunks)} 条"
        )

        return {
            "retrieved_chunks": updated_chunks,
            "current_query_index": idx + 1,  # 推进到下一个子查询
        }

    # ── F10：合并 = 去重 → 排序 → 条数上限 → 字符预算 ──
    @staticmethod
    def _final_score(chunk: dict) -> float:
        """取 scores.final（缺失/非数值一律按 0 处理，不让脏数据把排序打挂）。"""
        try:
            return float((chunk.get("scores") or {}).get("final", 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    def _merge_chunks(self, existing: list[dict], incoming: list[dict]) -> list[dict]:
        """把「已有 + 新检索」合并成受预算约束的 retrieved_chunks。

        1. **按 chunk_id 去重**：同一 chunk_id 只留 ``scores.final`` 更高的一条；
           分数相等时保留先到者（已有记录优先）。胜出记录整体保留（sub_query /
           sub_query_index / metadata 等字段都来自胜出那条），不改动 chunk dict 结构。
        2. 按 ``scores.final`` 降序（稳定排序，分数相同保持先到顺序）。
        3. 按 ``agentic_max_chunks`` 截断。
        4. 按累计 ``len(content)`` 对照 ``agentic_max_context_chars`` 截断：
           从高分到低分累加，加入下一条会超预算就停；**至少保留已选中的第一条**
           （单条就超预算时也不能让 retrieved_chunks 变空）。

        注意：这里的预算约束与 ``top_k`` **叠加**生效——单次 ``top_k`` 可以到 20，
        但多个子查询合并后仍要过这里的条数（20）与字符（12000）预算，
        所以调大 top_k 不会让 prompt 无界膨胀。
        """
        max_chunks = int(settings.agentic_max_chunks)
        max_chars = int(settings.agentic_max_context_chars)

        merged: list[dict] = []
        index_by_chunk_id: dict = {}
        for ch in list(existing or []) + list(incoming or []):
            key = ch.get("chunk_id")
            if key is None:
                # 没有 chunk_id 的记录无法判定重复，原样保留
                merged.append(ch)
                continue
            pos = index_by_chunk_id.get(key)
            if pos is None:
                index_by_chunk_id[key] = len(merged)
                merged.append(ch)
            elif self._final_score(ch) > self._final_score(merged[pos]):
                merged[pos] = ch  # 严格更高分才替换；相等保留先到者

        ranked = sorted(merged, key=self._final_score, reverse=True)

        selected: list[dict] = []
        total_chars = 0
        for ch in ranked[: max(0, max_chunks)]:
            length = len(ch.get("content") or "")
            if selected and total_chars + length > max_chars:
                break
            selected.append(ch)
            total_chars += length

        return selected


# 全局单例
retrieval_agent = RetrievalAgent()
