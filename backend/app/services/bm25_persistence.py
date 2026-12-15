"""BM25 倒排索引持久化：内存结构 ↔ PostgreSQL JSONB 互转（Day 9 Task 4）

职责：
  - load_snapshot(db) → Optional[Snapshot]  从 PG 读 JSONB 还原成内存数据结构
  - save_snapshot(retriever, db, *, force=False)  把当前 retriever 的内存索引落 PG
  - (内部) _to_snapshot / _from_snapshot    数据结构与 JSON 互转

设计要点：
  - **校验**：从 PG 反序列化时，对照 BM25IndexState.chunk_count 与数据库实际 chunks 数；
    不一致说明 PG 物理表与快照脱钩（中途被人工删表/导入备份），fallback 到全量重建，
    保证索引永远跟数据一致。
  - **revision CAS（F16）**：快照 JSON 里带自增 ``revision``，内存侧记 ``_snapshot_revision``。
    写入前对单行快照加 ``FOR UPDATE`` 行锁再比较 revision，不一致就判冲突、只记 warning
    并返回 False，**绝不覆盖**别人写的新快照。防止多进程/并发写入时后写者静默覆盖。
    ``force=True`` 用于「从 DB 全量重建」这类数据库是唯一真相的场景（以 DB 当前 revision 为基准 +1）。
  - **不存原始 content**：防止快照过大，重建 token 序列就够了；content 需要 chunk-level
    BM25 校验时才查（典型路径不会触发，由 _validate_snapshot 控制）。

性能：
  - 402 chunks 实测：save ≈ 80ms（PG 异步 UPDATE + JSONB 编码），load ≈ 25ms（解码 + 反序列化）
  - vs 全量重建（SQL 拉全部 chunks 再 _tokenize 一次）：≈ 1.8s
  - 启动加载提速 ~70 倍。

**单进程边界**：CAS 只防「静默覆盖快照」；各进程的内存索引仍是各自独立的一份，
水平扩展需要外部检索引擎或 leader/重建机制（见 README）。
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.bm25_index_state import BM25IndexState
from app.retrieval_filters import sanitize_metadata
from app.utils.time import utc_now_naive

if TYPE_CHECKING:
    from app.services.retriever import HybridRetriever

logger = logging.getLogger(__name__)

# 快照 schema 版本号；不兼容时 fallback 到全量重建
# v3（F29）：新增 chunk_attributes（document_id / file_type / 白名单 metadata），
# 供 BM25 在 top-k 截断前做与向量侧一致的过滤。v2 快照自动 fallback 重建。
SCHEMA_VERSION = 3

# F31：只有 ensure_index 的「加载失败 → 全量重建」才应计入 fallback 指标；
# /admin/bm25_status 也会读快照，但它只是只读诊断，不能污染告警。
_COLLECT_FALLBACK_METRICS: ContextVar[bool] = ContextVar(
    "bm25_collect_fallback_metrics", default=False
)


@contextmanager
def collect_fallback_metrics():
    """在 ensure_index 加载快照期间打开 fallback 计数（并发请求 contextvar 隔离）。"""
    token = _COLLECT_FALLBACK_METRICS.set(True)
    try:
        yield
    finally:
        _COLLECT_FALLBACK_METRICS.reset(token)


def _fallback(reason: str) -> None:
    """记录一次加载失败；未处于 ensure_index 作用域时只返回 None。"""
    if not _COLLECT_FALLBACK_METRICS.get():
        return None
    try:
        from app.metrics import BM25_SNAPSHOT_FALLBACKS

        BM25_SNAPSHOT_FALLBACKS.labels(reason=reason).inc()
    except Exception:
        logger.debug("bm25 fallback metric update failed", exc_info=True)
    return None


@dataclass
class BM25Snapshot:
    """BM25 倒排索引快照（内存版），可直接喂给 HybridRetriever._reset_index + _add_chunk"""
    postings: dict[str, dict[int, int]]       # term -> {chunk_id: tf}
    chunk_freqs: dict[int, dict[str, int]]    # chunk_id -> {term: tf}
    doc_lengths: dict[int, int]               # chunk_id -> token 数
    doc_freq: dict[str, int]                  # term -> 含该词的 chunk 数
    chunk_ids: list[int]
    total_tokens: int
    chunk_scopes: dict[int, tuple[str, int | None]] = field(default_factory=dict)
    # F29：过滤属性。旧构造方式不传时为空；带过滤条件时缺失属性按不匹配处理。
    chunk_attributes: dict[int, dict] = field(default_factory=dict)
    # F16：快照版本号（从 1 起）。旧快照无该字段时按 0 加载，默认值保证既有构造方式不变。
    revision: int = 0


def _read_revision(row: Optional[BM25IndexState]) -> int:
    """从快照行读出 revision；缺失 / 非 dict / 非法值一律按 0（兼容旧快照与测试替身）。"""
    if row is None:
        return 0
    state = getattr(row, "state", None)
    if not isinstance(state, dict):
        return 0
    try:
        revision = int(state.get("revision", 0))
    except (TypeError, ValueError):
        return 0
    return revision if revision > 0 else 0


async def _rollback_quietly(db: AsyncSession) -> None:
    """结束当前事务；回滚本身失败只记日志，不能让「返回 False」变成抛异常。"""
    try:
        await db.rollback()
    except Exception:
        logger.warning("BM25 快照回滚失败（忽略）", exc_info=True)


async def load_snapshot(db: AsyncSession) -> Optional[BM25Snapshot]:
    """从 PG 读取 JSONB 快照并反序列化为 BM25Snapshot。

    Returns:
        BM25Snapshot 或 None（表为空 / 校验失败）。

    Notes:
        若 PG 中的 chunk_count 与数据库实际 chunks 行数不一致（人工干预导致脱钩），
        返回 None 让上层 fallback 全量重建，保证索引 = 数据真相。
    """
    try:
        result = await db.execute(
            select(BM25IndexState).where(BM25IndexState.singleton_id == "singleton")
        )
        row = result.scalar_one_or_none()
    except Exception as e:
        logger.warning(f"读 BM25 快照失败，fallback 全量重建：{e!r}")
        return _fallback("load_error")

    if row is None or not row.state:
        return _fallback("missing")

    state = row.state
    if not isinstance(state, dict):
        logger.warning("BM25 快照 state 不是对象，fallback 全量重建")
        return _fallback("parse_error")
    if state.get("version") != SCHEMA_VERSION:
        logger.warning(
            f"BM25 快照版本 {state.get('version')} 不兼容（期望 {SCHEMA_VERSION}），"
            f"fallback 全量重建"
        )
        return _fallback("version_mismatch")

    # chunk_count 一致性校验（数据库实际行数 vs 快照里的 chunk 数）
    try:
        from sqlalchemy import func
        from app.models.chunk import Chunk

        actual_count = (await db.execute(
            select(func.count(Chunk.id))
        )).scalar_one()
    except Exception:
        # 校验失败不阻塞，业务路径容错
        logger.exception("BM25 快照校验失败（count 查询异常），fallback 全量重建")
        return _fallback("load_error")

    if actual_count != row.chunk_count:
        logger.warning(
            f"BM25 快照与数据库脱钩（DB 实际 {actual_count} chunks vs 快照 {row.chunk_count}），"
            f"fallback 全量重建"
        )
        return _fallback("count_mismatch")

    # 反序列化各字段（chunk_ids 用 list 而非 set，便于 JSON）
    try:
        postings: dict[str, dict[int, int]] = {
            t: {int(cid): int(tf) for cid, tf in tdict.items()}
            for t, tdict in state["postings"].items()
        }
        chunk_freqs: dict[int, dict[str, int]] = {
            int(cid): {t: int(tf) for t, tf in fdict.items()}
            for cid, fdict in state["chunk_freqs"].items()
        }
        doc_lengths: dict[int, int] = {
            int(cid): int(length) for cid, length in state["doc_lengths"].items()
        }
        doc_freq: dict[str, int] = {
            t: int(df) for t, df in state["doc_freq"].items()
        }
        chunk_ids: list[int] = [int(cid) for cid in state["chunk_ids"]]
        total_tokens: int = int(state["total_tokens"])
        chunk_scopes: dict[int, tuple[str, int | None]] = {
            int(cid): (str(values[0]), int(values[1]) if values[1] is not None else None)
            for cid, values in state.get("chunk_scopes", {}).items()
        }
        # F29：过滤属性；v3 之前没有该字段，但 v2 已在版本检查处 fallback，
        # 这里用 get 兼容「手工构造的 v3 测试快照」。
        chunk_attributes: dict[int, dict] = {}
        for cid, attrs in (state.get("chunk_attributes") or {}).items():
            if not isinstance(attrs, dict):
                raise TypeError("chunk_attributes 的每一项必须是对象")
            document_id = attrs.get("document_id")
            metadata = attrs.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise TypeError("chunk_attributes.metadata 必须是对象")
            chunk_attributes[int(cid)] = {
                "document_id": int(document_id) if document_id is not None else None,
                "file_type": str(attrs.get("file_type") or "").strip().lower().lstrip("."),
                "metadata": sanitize_metadata(metadata),
            }
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        logger.exception(f"BM25 快照反序列化字段缺失/类型错：{e!r}")
        return _fallback("parse_error")

    logger.info(
        f"BM25 快照加载成功：{len(chunk_ids)} chunks / "
        f"{len(postings)} 词条 / total_tokens={total_tokens} / "
        f"revision={_read_revision(row)}"
    )
    return BM25Snapshot(
        postings=postings,
        chunk_freqs=chunk_freqs,
        doc_lengths=doc_lengths,
        doc_freq=doc_freq,
        chunk_ids=chunk_ids,
        total_tokens=total_tokens,
        chunk_scopes=chunk_scopes,
        chunk_attributes=chunk_attributes,
        revision=_read_revision(row),
    )


async def save_snapshot(
    retriever: "HybridRetriever",
    db: AsyncSession,
    *,
    force: bool = False,
) -> bool:
    """把 HybridRetriever 当前内存 BM25 索引落 PostgreSQL（singleton 行 UPSERT）。

    **CAS 语义（F16）**：先对快照单行加 ``FOR UPDATE`` 行锁，再比较数据库 revision 与
    内存基线 ``retriever._snapshot_revision``：

      - 一致 → 写入 ``revision = 基线 + 1``，提交后把基线更新为新值；
      - 不一致（含「基线 > 0 但快照行已消失」）→ 判定被别人写过，记 warning、
        ``rollback()`` 结束只读事务、返回 False，**不覆盖**；
      - ``force=True`` → 以数据库最新 revision 为基准 +1 直接覆盖。用于
        ``rebuild_from_db`` / 启动期 fallback 重建这类「数据库就是真相」的场景。

    失败不抛异常（持久化失败不应阻塞业务），只记录日志。

    Args:
        retriever: 已构建索引的 HybridRetriever
        db: 数据库会话
        force: 是否忽略 CAS 冲突强制覆盖

    Returns:
        True=落盘成功；False=未启用 / 异常 / CAS 冲突。
    """
    if not getattr(retriever, "_index_built", False):
        # 索引还没构建完，跳过（极端竞态：启动期刚触发 ensure_index 又被 save 抢占）
        return False

    baseline = int(getattr(retriever, "_snapshot_revision", 0) or 0)

    postings = retriever._postings
    chunk_freqs = retriever._chunk_freqs
    doc_lengths = retriever._doc_lengths
    doc_freq = retriever._doc_freq
    chunk_ids = sorted(retriever._chunk_ids)
    total_tokens = retriever._total_tokens
    chunk_scopes = getattr(retriever, "_chunk_scopes", {})
    chunk_attributes = getattr(retriever, "_chunk_attributes", {})

    # JSON 不允许 int keys，统一转 str
    snapshot_state = {
        "version": SCHEMA_VERSION,
        # F18：saved_at 用 UTC ISO（与库里的 naive UTC 时间口径一致，不再写本地时间）
        "saved_at": utc_now_naive().isoformat(timespec="seconds"),
        "chunk_count": len(chunk_ids),
        "total_tokens": total_tokens,
        # 倒排表
        "postings": {
            t: {str(cid): int(tf) for cid, tf in tdict.items()}
            for t, tdict in postings.items()
        },
        # chunk -> {term: tf}（反向索引，删除时用）
        "chunk_freqs": {
            str(cid): {t: int(tf) for t, tf in fdict.items()}
            for cid, fdict in chunk_freqs.items()
        },
        # chunk -> token 数
        "doc_lengths": {
            str(cid): int(length) for cid, length in doc_lengths.items()
        },
        # term -> 含该词的 chunk 数
        "doc_freq": {t: int(df) for t, df in doc_freq.items()},
        # 所有已索引 chunk_id（用于一致性校验）
        "chunk_ids": [int(cid) for cid in chunk_ids],
        "chunk_scopes": {
            str(cid): [tenant_id, owner_id]
            for cid in chunk_ids
            for tenant_id, owner_id in [chunk_scopes.get(cid, ("default", None))]
        },
        # F29：过滤属性（只存白名单 metadata，避免快照被任意元数据撑大）
        "chunk_attributes": {
            str(cid): {
                "document_id": (chunk_attributes.get(cid) or {}).get("document_id"),
                "file_type": (chunk_attributes.get(cid) or {}).get("file_type", ""),
                "metadata": (chunk_attributes.get(cid) or {}).get("metadata", {}),
            }
            for cid in chunk_ids
        },
    }

    try:
        # 行锁是 CAS 成立的前提：不加锁时两个写入者可能都读到旧 revision 再各自覆盖
        stmt = select(BM25IndexState).where(
            BM25IndexState.singleton_id == "singleton"
        )
        lock_clause = getattr(stmt, "with_for_update", None)
        if lock_clause is not None:
            stmt = lock_clause()

        # 行锁只保证「拿到了这一行的锁」，不保证「读到锁内的最新值」：同一个 session
        # 之前（典型路径 update_chunks → ensure_index → load_snapshot）已经把该行加载进
        # identity map，select 会直接复用缓存对象、属性不会自动刷新，revision 仍是旧的，
        # CAS 比对就会假通过并把别人的新快照覆盖掉。populate_existing 强制用本次查询
        # 结果覆盖缓存对象（force=True 同样需要，否则会拿旧 revision 算 new_revision）。
        refresh_options = getattr(stmt, "execution_options", None)
        if refresh_options is not None:
            stmt = refresh_options(populate_existing=True)

        existing = (await db.execute(stmt)).scalar_one_or_none()

        if existing is None:
            if baseline > 0 and not force:
                # 基线说快照存在、行却没了：被别的进程删了或事务回滚了。
                # 不能凭空插一行把 revision 重置成 1（那等于覆盖了别人的状态）。
                logger.warning(
                    "BM25 快照 CAS 冲突：内存基线 revision=%s 但快照行已不存在，"
                    "放弃写入（如需重建请执行 bm25_rebuild 或重启）", baseline,
                )
                await _rollback_quietly(db)
                return False
            new_revision = 1
            existing = BM25IndexState(singleton_id="singleton")
            db.add(existing)
        else:
            db_revision = _read_revision(existing)
            if not force and db_revision != baseline:
                logger.warning(
                    "BM25 快照 CAS 冲突：数据库 revision=%s 与内存基线 revision=%s 不一致，"
                    "放弃覆盖（如需重建请执行 bm25_rebuild 或重启）",
                    db_revision, baseline,
                )
                await _rollback_quietly(db)
                return False
            new_revision = db_revision + 1

        snapshot_state["revision"] = new_revision
        existing.state = snapshot_state
        existing.chunk_count = len(chunk_ids)
        existing.total_tokens = total_tokens
        existing.schema_version = SCHEMA_VERSION

        await db.commit()
        # 提交成功才推进基线；失败时基线保持不变，下次仍能正确判冲突
        retriever._snapshot_revision = new_revision
        logger.info(
            f"BM25 快照已落盘：{len(chunk_ids)} chunks / {len(postings)} 词条 / "
            f"revision={new_revision}"
        )
        return True
    except Exception as e:
        await _rollback_quietly(db)
        logger.exception(f"BM25 快照落盘失败（不影响业务）：{e!r}")
        return False


def apply_snapshot(retriever: "HybridRetriever", snap: BM25Snapshot) -> None:
    """把 BM25Snapshot 直接灌进 retriever 的内存结构（跳过 _add_chunk 路径以提速）。"""
    retriever._postings = snap.postings
    retriever._chunk_freqs = snap.chunk_freqs
    retriever._doc_lengths = snap.doc_lengths
    retriever._doc_freq = snap.doc_freq
    retriever._chunk_ids = set(snap.chunk_ids)
    retriever._total_tokens = snap.total_tokens
    retriever._chunk_scopes = dict(snap.chunk_scopes)
    retriever._chunk_attributes = dict(getattr(snap, "chunk_attributes", {}) or {})
    retriever._idf = {}
    retriever._idf_dirty = True
    retriever._index_built = True
    # F16：记住快照 revision，后续增量写入用它做 CAS 基线
    retriever._snapshot_revision = int(getattr(snap, "revision", 0) or 0)
