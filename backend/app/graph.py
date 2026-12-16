"""LangGraph StateGraph：四 Agent 多步检索编排图"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Literal

from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig

from app.services.agents.types import GraphState, SubQuery
from app.services.agents.planner import planner_agent
from app.services.agents.retrieval import retrieval_agent
from app.services.agents.critic import critic_agent
from app.services.agents.synthesizer import synthesizer_agent, _normalize_confidence
from app.retrieval_filters import coerce_filters
from app.thread_ids import scoped_thread_id
from app.utils.history import trim_history

logger = logging.getLogger(__name__)

# 最大自循环次数（Critic 每轮 +1，达到上限强制去 Synthesizer）
MAX_ITERATIONS = 3


def _observe_stage(stage: str, started_at: float) -> None:
    """记录 Agent 阶段耗时；指标失败不能影响主流程。"""
    try:
        from app.metrics import STAGE_DURATION

        STAGE_DURATION.labels(stage=stage).observe(time.perf_counter() - started_at)
    except Exception:
        logger.debug("stage metric update failed", exc_info=True)


def _observe_critic_iterations(iterations) -> None:
    """Agentic 查询/报告结束时 observe 最终 Critic 轮数；普通单轮搜索不走这里。"""
    try:
        value = int(iterations or 0)
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        return
    try:
        from app.metrics import CRITIC_ITERATIONS

        CRITIC_ITERATIONS.observe(value)
    except Exception:
        logger.debug("critic iterations metric update failed", exc_info=True)

# F12：每个子查询的检索条数（与 REST Query(ge=1, le=20) / MCP 钳制口径一致）
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20


def _normalize_top_k(value) -> int:
    """把任意来源的 top_k 归一化成 [1, 20] 内的整数。

    REST（pydantic 已约束）/ SSE / MCP / 直接调用 graph 的内部脚本都会经过这里：
      - ``None``、缺字段、非数值（如 "abc"）→ 默认 5；
      - 能转成 int 的按 [1, 20] 钳制（0 → 1，999 → 20）。
    同步与流式入口共用这一个函数，避免两条路径的默认值/边界漂移。
    """
    if value is None:
        return DEFAULT_TOP_K
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_TOP_K
    return max(MIN_TOP_K, min(number, MAX_TOP_K))


# ── Node 函数（每个 Agent 对应一个 Node）──────────

def _normalize_query_key(query: str) -> str:
    """建议查询的比较键：去首尾空白 + 折叠内部空白 + 小写。

    「q1 / Q1 / "  q1  "」必须算同一条，否则 Critic 换个大小写就能让同一轮
    建议被反复追加，循环白跑。
    """
    return " ".join(query.strip().split()).lower()


def _merge_suggested_queries(
    plan: list[SubQuery],
    suggested_queries: list[str] | None,
    max_extra: int = 2,
) -> list[SubQuery]:
    """挑出**真正新增**的 Critic 建议，返回待追加到 plan 的 SubQuery 列表。

    规则（F11，critic_node 与流式循环共用这一处，不复制两套逻辑）：
      - 过滤空建议（非字符串 / 全空白直接跳过）；
      - 与当前完整 plan（原始计划 + 已追加建议）比较，重复则跳过；
      - 同一批建议内部也去重；
      - 最多追加 ``max_extra``（默认 2）条；
      - 保留**原始查询文本**（不返回归一化后的字符串），rationale 统一为
        「Critic 建议补充」。

    全部建议都重复时返回空列表：调用方不追加查询，循环会因
    ``current_query_index == len(plan)`` 自然进入 Synthesizer，
    不会为了跑满迭代次数硬造查询。
    """
    seen = {
        _normalize_query_key(sq.query)
        for sq in (plan or [])
        if getattr(sq, "query", "")
    }

    extra: list[SubQuery] = []
    for q in suggested_queries or []:
        if not isinstance(q, str) or not q.strip():
            continue
        key = _normalize_query_key(q)
        if key in seen:
            continue
        seen.add(key)
        extra.append(SubQuery(q, "Critic 建议补充"))
        if len(extra) >= max_extra:
            break
    return extra


async def planner_node(state: GraphState) -> dict:
    """Node 1: Planner — 问题分解"""
    started_at = time.perf_counter()
    try:
        logger.info("=== [Planner] 开始 ===")
        sub_queries = await planner_agent.plan(
            state["question"],
            history=state.get("history", []),
        )
        return {
            "plan": sub_queries,
            "current_query_index": 0,
            "retrieved_chunks": [],
            "iterations": 0,
        }
    finally:
        _observe_stage("planning", started_at)


async def retrieval_node(state: GraphState, config: RunnableConfig) -> dict:
    """Node 2: Retrieval — 执行子查询检索

    db 会话通过 graph 的 configurable 注入（避免把活动连接塞进 state 被 checkpoint）。
    """
    started_at = time.perf_counter()
    try:
        logger.info("=== [Retrieval] 开始 ===")
        db = None
        if config and config.get("configurable"):
            db = config["configurable"].get("db")
        if not db:
            logger.warning("Retrieval: 未注入 db session，跳过实际检索")
            return {"current_query_index": state.get("current_query_index", 0) + 1}

        return await retrieval_agent.retrieve(state, db)
    finally:
        _observe_stage("retrieval", started_at)


async def critic_node(state: GraphState) -> dict:
    """Node 3: Critic — 信息充分性审查（不充分时把建议查询追加进 plan）

    F11：迭代上限由本节点（编排层）统一强制；Critic 自己只做判断。
    """
    started_at = time.perf_counter()
    try:
        logger.info("=== [Critic] 开始 ===")
        result = await critic_agent.critique(state)

        # 每次经过 Critic 迭代计数 +1
        new_iterations = state.get("iterations", 0) + 1
        result["iterations"] = new_iterations

        verdict = result["critic_verdict"]

        # 防死循环：达到上限强制标记充分（Critic 已不再自己兜底，这里是唯一权威出口之一）
        max_iterations = state.get("max_iterations", MAX_ITERATIONS)
        if new_iterations >= max_iterations:
            verdict.sufficient = True
            verdict.reasoning += f" [强制终止：已达 {max_iterations} 轮]"

        # 不充分 → 追加**去重后**的建议查询，让 retrieval 再跑一轮
        if not verdict.sufficient:
            extra = _merge_suggested_queries(state.get("plan", []), verdict.suggested_queries)
            if extra:
                result["plan"] = list(state.get("plan", [])) + extra
                logger.info(f"→ 追加 {len(extra)} 个补充子查询: {[s.query for s in extra]}")

        return result
    finally:
        _observe_stage("critic", started_at)


async def synthesizer_node(state: GraphState) -> dict:
    """Node 4: Synthesizer — 综合生成答案（报告模式下输出结构化调研报告）"""
    started_at = time.perf_counter()
    try:
        logger.info("=== [Synthesizer] 开始 ===")
        if state.get("report_mode"):
            logger.info("Synthesizer: 报告模式")
            return await synthesizer_agent.synthesize_report(state)
        return await synthesizer_agent.synthesize(state)
    finally:
        _observe_stage("synthesis", started_at)


# ── 条件边函数 ────────────────────────────────

def should_continue_retrieval(
    state: GraphState,
) -> Literal["retrieval", "synthesize"]:
    """
    Critic 后的条件分支：
      - sufficient=True → 去 Synthesizer
      - 未充分但有未执行的子查询（含 Critic 建议补充的）→ 回 Retrieval
      - 达到迭代上限 → 强制去 Synthesizer

    注意：条件边只做路由，不能更新 state；plan 的扩展在 critic_node 内完成。
    """
    verdict = state.get("critic_verdict")
    iterations = state.get("iterations", 0)
    plan = state.get("plan", [])
    current_idx = state.get("current_query_index", 0)
    max_iterations = state.get("max_iterations", MAX_ITERATIONS)

    if verdict and verdict.sufficient:
        logger.info(f"→ Critic 判定信息充分 (conf={verdict.confidence:.2f})，去 Synthesizer")
        return "synthesize"

    if iterations >= max_iterations:
        logger.warning(f"→ 已达最大迭代次数 {max_iterations}，强制去 Synthesizer")
        return "synthesize"

    if current_idx < len(plan):
        logger.info(f"→ 信息不充分，继续执行第 {current_idx+1} 个子查询")
        return "retrieval"

    logger.info("→ 无更多可执行操作，去 Synthesizer")
    return "synthesize"


# ── 构建图 ────────────────────────────────────

def build_graph() -> StateGraph:
    """
    构建 Agentic RAG 多步检索状态机。

    图结构：

        start → [Planner] → [Retrieval] → [Critic]
                                        ↓
                              sufficient? ─否→ [Retrieval] (循环)
                                        │是
                                        ↓
                                  [Synthesizer] → end

    防死循环机制：
      - iterations 计数器，每轮 +1
      - MAX_ITERATIONS=3 上限强制跳出
      - Critic 的 self-loop 有条件边保护
    """
    graph = StateGraph(GraphState)

    # 注册 Node
    graph.add_node("planner", planner_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("critic", critic_node)
    graph.add_node("synthesizer", synthesizer_node)

    # 设置入口
    graph.set_entry_point("planner")

    # 设置边
    graph.add_edge("planner", "retrieval")
    graph.add_conditional_edges(
        "retrieval",
        # 所有子查询都执行完后自动去 Critic
        lambda state: (
            "critic"
            if state.get("current_query_index", 0) >= len(state.get("plan", []))
            else "retrieval"
        ),
        {"retrieval": "retrieval", "critic": "critic"},
    )
    graph.add_conditional_edges(
        "critic",
        should_continue_retrieval,
        {"retrieval": "retrieval", "synthesize": "synthesizer"},
    )
    graph.add_edge("synthesizer", END)

    logger.info("Agentic RAG StateGraph 构建完成")
    return graph


# 编译后的可执行图（单例）
_compiled_graph = None


def _build_checkpointer():
    """构建 LangGraph checkpointer：当前只启用进程内 InMemorySaver。

    限制（README「会话持久化限制」有同步说明）：会话历史只存在于当前进程，
    重启即丢、多 worker 之间互不可见（同一 thread_id 会落到不同进程）。
    之前的 PostgresSaver 分支依赖未安装的 langgraph-checkpoint-postgres，
    且 from_conn_string 是上下文管理器语义、直接当 saver 用本身不可用，
    留着只会让人以为「配了 URI 就持久化」，故整段删除。
    """
    from langgraph.checkpoint.memory import InMemorySaver

    logger.info(
        "已启用内存 checkpointer（仅当前进程有效；重启或多 worker 会丢失/隔离会话；"
        "Postgres checkpointer 未启用）"
    )
    return InMemorySaver()


def get_compiled_graph():
    """获取编译后的图实例（懒加载，带 checkpointer）"""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph().compile(checkpointer=_build_checkpointer())
    return _compiled_graph


async def _load_session_history(thread_id: str) -> list[dict]:
    """从 checkpointer 恢复指定会话的 history（跨请求多轮指代消解）。

    读出来的历史按配置裁剪：checkpointer 里的快照可能来自旧版本或长会话，
    不裁剪会让 prompt 与内存都无界增长。
    """
    graph = get_compiled_graph()
    try:
        snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        if snap and snap.values:
            return trim_history(list(snap.values.get("history") or []))
    except Exception as e:
        logger.warning(f"从 checkpointer 恢复历史失败: {e}")
    return []


async def _save_session_turn(
    thread_id: str,
    history: list[dict],
    question: str,
    answer: str,
) -> None:
    """把本轮问答追加进 history 并写回 checkpointer，供下一轮恢复。

    写入前 trim_history：只用「保留角色 + 截断」的裁剪逻辑，不调用
    normalize_history，避免把已经存储的问答再次脱敏/改写。
    """
    graph = get_compiled_graph()
    try:
        updated = trim_history(
            list(history or [])
            + [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )
        await graph.aupdate_state(
            {"configurable": {"thread_id": thread_id}},
            {"history": updated},
        )
    except Exception as e:
        logger.warning(f"写回 checkpointer 历史失败: {e}")


# ── 便捷执行函数 ──────────────────────────────

async def _invoke_graph(
    question: str,
    db,  # AsyncSession
    report_mode: bool = False,
    max_iterations: int = MAX_ITERATIONS,
    history: list[dict] | None = None,
    thread_id: str | None = None,
    access_scope: dict | None = None,
    top_k: int = DEFAULT_TOP_K,
    filters=None,
) -> tuple[dict, int]:
    """执行编排图，返回 (final_state, latency_ms)。

    thread_id 非空时启用会话持久化：未显式传 history 则从 checkpointer 恢复上一轮
    会话历史，并在本轮结束后把「用户提问 + 助手回答」写回，供下一轮跨请求恢复。
    db 会话仍走 configurable 注入（不把活动连接写进 checkpoint）。

    **会话归属**：真正写进 checkpointer 的 key 不是客户端给的原始 thread_id，而是
    `scoped_thread_id(...)` 拼出的「租户 + 用户 + 原始 id」。这样 REST 与 MCP 用同一套
    命名空间，且任意主体复用别人的 thread_id 也无法寻址到对方历史。

    F12：``top_k`` 在这里归一化后写进初始 state，之后每一轮 retrieval_node 都从
    state 读取，RetrievalAgent 不再硬编码 5。

    F29：``filters`` 同样在这里规范化后写进初始 state；所有 retrieval 轮次
    （含 Critic 追加的子查询）复用同一份条件。
    """
    import time
    start_time = time.time()

    normalized_filters = coerce_filters(filters)
    graph = get_compiled_graph()

    # 没传（None）才自动生成一次性会话 id；空串/非法值交给 scoped_thread_id 抛错。
    # 用 `is not None` 而不是 `or`：`""` 是非法输入，不能被静默换成一个新会话，
    # 否则调用方以为接上了旧会话，实际每次访问的都是全新对话。
    # LangGraph 1.x 在 compile(checkpointer=...) 后要求 config["configurable"]
    # ["thread_id"] 必须存在，所以 None 的情况必须在这里补一个。
    raw_thread_id = thread_id if thread_id is not None else str(uuid.uuid4())
    effective_thread_id = scoped_thread_id(raw_thread_id, access_scope)

    # 跨请求恢复会话历史（指代消解）；显式传入或从 checkpointer 读出的历史
    # 都统一裁剪，保证直接调用 graph 的入口同样受上限约束。
    if history is None:
        history = await _load_session_history(effective_thread_id)
    history = trim_history(history or [])

    config = {"configurable": {"db": db, "thread_id": effective_thread_id}}

    final_state = await graph.ainvoke(
        {
            "question": question,
            "history": history,
            "report_mode": report_mode,
            "max_iterations": max_iterations,
            "access_scope": access_scope,
            "top_k": _normalize_top_k(top_k),
            "filters": normalized_filters.to_state() if normalized_filters else None,
        },
        config=config,
    )
    _observe_critic_iterations(final_state.get("iterations"))

    # 把本轮问答写回 checkpointer
    await _save_session_turn(
        effective_thread_id, history, question, final_state.get("answer", "")
    )

    latency_ms = int((time.time() - start_time) * 1000)
    return final_state, latency_ms


def _state_to_result(final_state: dict, latency_ms: int) -> dict:
    """把图最终 state 转成对外统一的查询结果字典。

    F13：``confidence_score`` 在这里再兜一次底——下游 Agent 理论上已经归一化过，
    但直接拼 state 调用、或第三方 Agent 塞进字符串/NaN 时，不能让对外响应抛
    TypeError 或者输出 >1 的值。非法值统一按 0.0（不是 1.0）处理。
    """
    return {
        "answer": final_state.get("answer", ""),
        "citations": [
            {
                "chunk_id": c.chunk_id,
                "document_title": c.document_title,
                "section": c.section,
                "content_snippet": c.content_snippet,
                # F20：定位信息 + 被引原文（旧 Citation 对象没有这些字段时取默认值）
                "page_num": getattr(c, "page_num", None),
                "chunk_index": getattr(c, "chunk_index", None),
                "document_id": getattr(c, "document_id", None),
                "chunk_content": getattr(c, "chunk_content", "") or "",
            }
            for c in final_state.get("citations", [])
        ],
        "confidence_score": _normalize_confidence(
            final_state.get("confidence_score"), 0.0
        ),
        "citation_valid": bool(final_state.get("citation_valid", False)),
        "latency_ms": latency_ms,
        "trace": {
            "iterations": final_state.get("iterations", 0),
            "sub_queries": [sq.query for sq in final_state.get("plan", [])],
            "chunks_retrieved": len(final_state.get("retrieved_chunks", [])),
            "critic_verdict": (
                final_state.get("critic_verdict").__dict__
                if final_state.get("critic_verdict") else None
            ),
        },
    }


async def run_agentic_query(
    question: str,
    db,  # AsyncSession
    history: list[dict] | None = None,
    thread_id: str | None = None,
    access_scope=None,
    top_k: int = DEFAULT_TOP_K,
    filters=None,
) -> dict:
    """
    一站式执行 Agentic RAG 查询。

    Args:
        question: 用户问题
        db: 数据库会话
        history: 多轮对话历史 [{"role", "content"}]
        thread_id: 会话 ID（非空时启用 checkpointer 跨请求恢复历史）
        top_k: 每个子查询的检索条数（1-20，缺省 5；越界/非法值在这里钳制）
        filters: F29 检索过滤条件（RetrievalFilters / dict / None），非法输入抛 ValueError

    Returns:
        包含 answer / citations / confidence_score / trace 的字典
    """
    final_state, latency_ms = await _invoke_graph(
        question,
        db,
        history=history,
        thread_id=thread_id,
        access_scope=access_scope.to_dict() if access_scope else None,
        top_k=top_k,
        filters=filters,
    )
    result = _state_to_result(final_state, latency_ms)

    logger.info(
        f"Agentic 查询完成: {latency_ms}ms, "
        f"iterations={result['trace']['iterations']}, "
        f"chunks={result['trace']['chunks_retrieved']}, "
        f"conf={result['confidence_score']:.2f}"
    )

    return result


async def run_agentic_report(
    topic: str,
    depth: int,
    db,  # AsyncSession
    access_scope=None,
    filters=None,
) -> dict:
    """
    执行 Agentic 调研报告编排（Synthesizer 走报告模式）。

    Args:
        topic: 调研主题
        depth: 检索深度（迭代轮数，1-5）
        db: 数据库会话
        access_scope: 本次请求的租户/所有者边界
        filters: F29 检索过滤条件（RetrievalFilters / dict / None）

    Returns:
        与 run_agentic_query 同构的字典，answer 为完整 Markdown 报告全文
    """
    max_iterations = max(1, min(int(depth), 5))
    final_state, latency_ms = await _invoke_graph(
        topic,
        db,
        report_mode=True,
        max_iterations=max_iterations,
        access_scope=access_scope.to_dict() if access_scope else None,
        filters=filters,
    )
    result = _state_to_result(final_state, latency_ms)

    logger.info(
        f"Agentic 报告生成完成: {latency_ms}ms, "
        f"iterations={result['trace']['iterations']}, "
        f"chunks={result['trace']['chunks_retrieved']}, "
        f"citations={len(result['citations'])}, "
        f"conf={result['confidence_score']:.2f}"
    )

    return result


async def run_agentic_query_stream(
    question: str,
    db,  # AsyncSession
    history: list[dict] | None = None,
    thread_id: str | None = None,
    access_scope=None,
    top_k: int = DEFAULT_TOP_K,
    filters=None,
):
    """
    Agentic 查询的流式变体：编排逻辑与 build_graph() 完全一致，
    只是 Synthesizer 改用逐 token 流式产出，便于 SSE 推给前端。

    复用同一套 agent 单例（planner/retrieval/critic/synthesizer），
    不依赖 LangGraph 的 astream_events（1.x 已弃用，行为跨版本不稳）。

    F12：``top_k`` 与 ``_invoke_graph`` 用同一个 ``_normalize_top_k`` 归一化，
    并写入**每一轮** retrieval state 与最终 final_state，保证流式路径同样生效。

    F29：``filters`` 同样写入每一轮 retrieval state 与 final_state；Critic 追加的
    补充子查询在同一个 ``plan`` 循环里执行，自动继承同一份过滤条件。

    Yields:
        {"type": "status", "stage": ..., ...}   —— 编排进度（planning/retrieval/critic/synthesizing）
        {"type": "token", "content": str}       —— Synthesizer 逐 token 文本
        {"type": "result", "answer":..., "citations":..., "confidence_score":..., "latency_ms":..., "trace":...}
    """
    import time
    start_time = time.time()

    effective_top_k = _normalize_top_k(top_k)
    normalized_filters = coerce_filters(filters)
    filters_state = normalized_filters.to_state() if normalized_filters else None

    # 与 _invoke_graph 共用同一套会话命名空间（租户 + 用户 + 原始 id）。
    # None = 无状态单轮；空串/非法值仍然要走校验并抛错（不能退化成无状态）。
    effective_thread_id = (
        scoped_thread_id(thread_id, access_scope) if thread_id is not None else None
    )

    # 跨请求恢复会话历史（与 _invoke_graph 保持一致）；显式/恢复的历史都要裁剪
    if history is None and effective_thread_id:
        history = await _load_session_history(effective_thread_id)
    history = trim_history(history or [])

    # ── Planner ──────────────────────────────
    yield {"type": "status", "stage": "planning"}
    planning_started = time.perf_counter()
    try:
        plan = await planner_agent.plan(question, history=history)
    finally:
        _observe_stage("planning", planning_started)
    yield {
        "type": "status",
        "stage": "planned",
        "sub_queries": [sq.query for sq in plan],
    }

    retrieved_chunks: list[dict] = []
    critic_verdict = None
    iterations = 0
    current_idx = 0
    max_iterations = MAX_ITERATIONS

    while True:
        # ── Retrieval：执行 plan 里所有（含 Critic 补充的）子查询 ──
        while current_idx < len(plan):
            sub_query = plan[current_idx]
            yield {
                "type": "status",
                "stage": "retrieval",
                "current_query_index": current_idx,
                "total_sub_queries": len(plan),
                "sub_query": sub_query.query,
            }
            state: GraphState = {
                "question": question,
                "plan": plan,
                "current_query_index": current_idx,
                "retrieved_chunks": retrieved_chunks,
                "critic_verdict": critic_verdict,
                "iterations": iterations,
                "max_iterations": max_iterations,
                "top_k": effective_top_k,
                "access_scope": (
                    access_scope.to_dict() if access_scope else None
                ),
                "filters": filters_state,
            }
            retrieval_started = time.perf_counter()
            try:
                update = await retrieval_agent.retrieve(state, db)
            finally:
                _observe_stage("retrieval", retrieval_started)
            retrieved_chunks = update.get("retrieved_chunks", retrieved_chunks)
            current_idx = update.get("current_query_index", current_idx + 1)
            yield {
                "type": "status",
                "stage": "retrieved",
                "chunks_retrieved": len(retrieved_chunks),
            }

        # ── Critic ────────────────────────────
        yield {"type": "status", "stage": "critic"}
        state = {
            "question": question,
            "plan": plan,
            "current_query_index": current_idx,
            "retrieved_chunks": retrieved_chunks,
            "critic_verdict": critic_verdict,
            "iterations": iterations,
            "max_iterations": max_iterations,
            "top_k": effective_top_k,
            "access_scope": access_scope.to_dict() if access_scope else None,
            "filters": filters_state,
        }
        critic_started = time.perf_counter()
        try:
            critic_result = await critic_agent.critique(state)
        finally:
            _observe_stage("critic", critic_started)
        critic_verdict = critic_result["critic_verdict"]
        iterations += 1

        # 防死循环（与 critic_node / should_continue_retrieval 一致）
        if iterations >= max_iterations and not critic_verdict.sufficient:
            critic_verdict.sufficient = True
            critic_verdict.reasoning += f" [强制终止：已达 {max_iterations} 轮]"

        # 追加建议：与 critic_node 共用同一处去重/上限逻辑
        if not critic_verdict.sufficient:
            plan = plan + _merge_suggested_queries(plan, critic_verdict.suggested_queries)

        yield {
            "type": "status",
            "stage": "critiqued",
            "sufficient": critic_verdict.sufficient,
            "iterations": iterations,
        }

        if critic_verdict.sufficient or iterations >= max_iterations:
            break
        if current_idx < len(plan):
            continue
        break

    # ── Synthesizer（流式）───────────────────
    yield {"type": "status", "stage": "synthesizing"}
    final_state = {
        "question": question,
        "history": history,
        "plan": plan,
        "current_query_index": current_idx,
        "retrieved_chunks": retrieved_chunks,
        "critic_verdict": critic_verdict,
        "iterations": iterations,
        "max_iterations": max_iterations,
        "top_k": effective_top_k,
        "access_scope": access_scope.to_dict() if access_scope else None,
        "filters": filters_state,
    }
    synth_result = None
    synthesis_started = time.perf_counter()
    try:
        async for kind, payload in synthesizer_agent.synthesize_stream(final_state):
            if kind == "token":
                yield {"type": "token", "content": payload}
            else:
                synth_result = payload
    finally:
        _observe_stage("synthesis", synthesis_started)

    _observe_critic_iterations(iterations)

    latency_ms = int((time.time() - start_time) * 1000)

    # 把本轮问答写回 checkpointer
    if effective_thread_id:
        await _save_session_turn(
            effective_thread_id, history, question, synth_result.get("answer", "")
        )

    yield {
        "type": "result",
        "answer": synth_result["answer"],
        "citations": [
            {
                "chunk_id": c.chunk_id,
                "document_title": c.document_title,
                "section": c.section,
                "content_snippet": c.content_snippet,
                # F20：流式 result 与同步 result 字段保持一致
                "page_num": getattr(c, "page_num", None),
                "chunk_index": getattr(c, "chunk_index", None),
                "document_id": getattr(c, "document_id", None),
                "chunk_content": getattr(c, "chunk_content", "") or "",
            }
            for c in synth_result["citations"]
        ],
        "confidence_score": _normalize_confidence(
            synth_result.get("confidence_score"), 0.0
        ),
        "citation_valid": bool(synth_result.get("citation_valid", False)),
        "latency_ms": latency_ms,
        "trace": {
            "iterations": iterations,
            "sub_queries": [sq.query for sq in plan],
            "chunks_retrieved": len(retrieved_chunks),
            "critic_verdict": (
                critic_verdict.__dict__ if critic_verdict else None
            ),
        },
    }
