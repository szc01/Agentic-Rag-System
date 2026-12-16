"""混合检索器：BM25（稀疏）+ 向量（稠密）+ Reranker（重排）"""
from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass, field

import jieba

from app.config import settings
from app.retrieval_filters import RetrievalFilters, coerce_filters, sanitize_metadata
from app.services.diversity import select_diverse_results

logger = logging.getLogger(__name__)

# jieba 首次分词会打印 "Building prefix dict..." 等 DEBUG 日志，压到 WARNING 减少噪声
jieba.setLogLevel(logging.WARNING)

# RRF 融合常数（经典取值 60）
RRF_K = 60


def enhancement_uses_llm(retriever_obj, enhance: str = "auto") -> bool:
    """判断给定检索器在该 enhance 模式下是否可能调用 LLM。

    真实 ``HybridRetriever`` 走 ``enhancement_uses_llm`` 方法；测试替身若未实现
    该方法也没有开关属性，按纯检索（False）处理，避免破坏既有 fake 用例。
    """
    method = getattr(retriever_obj, "enhancement_uses_llm", None)
    if callable(method):
        return bool(method(enhance))
    if enhance == "none":
        return False
    if enhance in ("rewrite", "hyde"):
        return True
    return bool(
        getattr(retriever_obj, "query_rewrite_enabled", False)
        or getattr(retriever_obj, "hyde_enabled", False)
    )


def _record_rerank_request(result: str) -> None:
    """Reranker 结果计数（低基数 label：ok/fallback/error）。"""
    try:
        from app.metrics import RERANK_REQUESTS

        RERANK_REQUESTS.labels(result=result).inc()
    except Exception:
        logger.debug("rerank metric update failed", exc_info=True)


def _record_reranker_fallback(reason: str) -> None:
    """Reranker 实际降级计数（低基数 label：timeout/error）。"""
    try:
        from app.metrics import RERANKER_FALLBACKS

        RERANKER_FALLBACKS.labels(reason=reason).inc()
    except Exception:
        logger.debug("reranker fallback metric update failed", exc_info=True)

# 中文停用词表（BM25 分词时过滤高频虚词/代词/标点，保留内容词）
CHINESE_STOPWORDS = frozenset({
    "的", "了", "和", "与", "或", "及", "以及", "并且", "而且", "但是", "然而",
    "在", "是", "有", "为", "被", "把", "对", "向", "从", "到", "于", "由",
    "这", "那", "其", "该", "此", "之", "个", "些", "各", "每", "某", "等",
    "而", "但", "并", "且", "也", "都", "就", "要", "能", "会", "可以", "可",
    "我们", "你们", "他们", "它们", "自己", "什么", "怎么", "如何", "为什么",
    "哪些", "哪个", "这个", "那个", "这些", "那些", "一个", "一种", "一种",
    "进行", "通过", "以及", "中", "上", "下", "内", "外", "时", "后", "前",
    "不", "没", "无", "非", "更", "最", "较", "很", "太", "非常", "还", "又",
    "再", "着", "过", "了", "呢", "吗", "啊", "吧", "么", "哦", "嗯", "呀",
})


@dataclass
class RetrievalResult:
    """单条检索结果（content/document_id 等由 hydrate 从数据库回填）"""
    chunk_id: int
    content: str = ""
    document_id: int = 0
    document_title: str = ""
    metadata: dict = field(default_factory=dict)
    # F20：片段在文档内的序号（Chunk.chunk_index），用于引用定位
    chunk_index: int = 0
    # 分数
    bm25_score: float = 0.0
    vector_score: float = 0.0       # 余弦相似度 (0-1)
    rerank_score: float = 0.0       # Reranker 分数 (0-1)
    final_score: float = 0.0        # 最终融合分数（RRF 归一化到 0-1）
    # F25：MMR 多样性用的片段向量（hydrate 时从 Chunk.embedding 带入）。
    # repr=False / compare=False：不污染既有日志与对象相等断言。
    embedding: list[float] = field(default_factory=list, repr=False, compare=False)


class HybridRetriever:
    """
    混合检索管线：

      1. BM25 稀疏检索 → 关键词精确匹配（处理专有名词/缩写）
      2. 向量稠密检索 → pgvector 余弦距离（走 HNSW 索引）
      3. RRF 融合 → 融合两路排序
      4. （可选）BGE-Reranker 重排 → 对粗排 top-N 候选精排

    BM25 索引为内存倒排结构（term -> {chunk_id: tf} + term -> doc_freq），首次检索时
    从 PostgreSQL 全量加载构建；之后文档入库/删除通过 add_chunks / remove_chunks 增量维护，
    不再全量重建。
    """

    def __init__(
        self,
        bm25_weight: float = 0.3,
        vector_weight: float = 0.4,
        rerank_weight: float = 0.3,
        top_k: int = 10,
        reranker_enabled: bool | None = None,
        rerank_candidates: int = 20,
        rerank_timeout: float | None = None,
        rerank_top_k: int | None = None,
        rerank_fallback_on_timeout: bool | None = None,
    ):
        from app.config import settings

        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.rerank_weight = rerank_weight
        self.top_k = top_k
        # 是否启用 Reranker（None 时读取配置，便于对比实验一键开关）
        self.reranker_enabled = (
            settings.reranker_enabled if reranker_enabled is None else reranker_enabled
        )
        # Reranker 重排的候选集大小（先粗排取 top-N，再精排）
        self.rerank_candidates = rerank_candidates
        # Day 9 Task 5：超时 + 截断 + 降级开关（None 时读 settings）
        self.rerank_timeout = (
            settings.rerank_timeout if rerank_timeout is None else rerank_timeout
        )
        self.rerank_top_k = (
            settings.rerank_top_k if rerank_top_k is None else rerank_top_k
        )
        self.rerank_fallback_on_timeout = (
            settings.rerank_fallback_on_timeout
            if rerank_fallback_on_timeout is None
            else rerank_fallback_on_timeout
        )

        # 查询增强开关（默认读配置；eval 时通过 hybrid_search(enhance=...) 覆盖）
        self.query_rewrite_enabled = settings.query_rewrite_enabled
        self.hyde_enabled = settings.hyde_enabled

        # BM25 倒排索引（自定义内存结构，支持增量增删；见 _add_chunk / _remove_chunk）
        self._postings: dict[str, dict[int, int]] = {}      # term -> {chunk_id: tf}
        self._chunk_freqs: dict[int, dict[str, int]] = {}   # chunk_id -> {term: tf}（删除反查）
        self._doc_lengths: dict[int, int] = {}              # chunk_id -> token 数
        self._doc_freq: dict[str, int] = {}                 # term -> 含该词的 chunk 数
        self._chunk_ids: set[int] = set()
        self._chunk_scopes: dict[int, tuple[str, int | None]] = {}
        # F29：过滤所需属性（document_id / file_type / 白名单 metadata）。
        # 旧调用方不传时保持空字典；带过滤条件时缺失属性按不匹配处理。
        self._chunk_attributes: dict[int, dict] = {}
        self._total_tokens: int = 0
        self._idf: dict[str, float] = {}
        self._idf_dirty: bool = False
        self._index_built = False
        # F16：已落盘快照的 revision 基线（CAS 比较用；0 表示"我还没写过/没读过快照"）
        self._snapshot_revision: int = 0
        # 索引写锁：ensure_index 的「读快照/重建 + 落盘」和增量增删必须互斥。
        # 只在「写」路径持有；检索读路径不抢锁，靠 build 时的整体换引用保证一致。
        self._index_lock = asyncio.Lock()

        # Reranker（lazy load）
        self._reranker = None
        self._reranker_load_lock = asyncio.Lock()

    # ── 索引管理 ──────────────────────────────
    # Okapi BM25 参数（与 rank_bm25.BM25Okapi 默认值一致，保证打分公式不变）
    BM25_K1 = 1.5
    BM25_B = 0.75
    BM25_EPSILON = 0.25

    def _new_staging_index(self) -> "HybridRetriever":
        """构造一个只带空索引字段的暂存实例（不跑 __init__、不读 settings）。"""
        staging = object.__new__(type(self))
        staging._postings = {}
        staging._chunk_freqs = {}
        staging._doc_lengths = {}
        staging._doc_freq = {}
        staging._chunk_ids = set()
        staging._chunk_scopes = {}
        staging._chunk_attributes = {}
        staging._total_tokens = 0
        staging._idf = {}
        staging._idf_dirty = False
        staging._index_built = False
        return staging

    def _install_index(self, staging: "HybridRetriever") -> None:
        """把暂存索引整体换入：只替换引用，读者不会看到「已清空、未填充」的中间态。"""
        self._postings = staging._postings
        self._chunk_freqs = staging._chunk_freqs
        self._doc_lengths = staging._doc_lengths
        self._doc_freq = staging._doc_freq
        self._chunk_ids = staging._chunk_ids
        self._chunk_scopes = staging._chunk_scopes
        self._chunk_attributes = staging._chunk_attributes
        self._total_tokens = staging._total_tokens
        self._idf = staging._idf
        self._idf_dirty = True
        self._index_built = True

    def build_bm25_index(self, chunks: list[dict]):
        """从 chunks 列表全量构建 BM25 倒排索引（首次加载 / 全量重建）。

        先在暂存结构上建完再整体换引用：并发检索的读者要么看到旧索引，要么看到
        新索引，不会撞上「_reset_index() 之后、填充之前」的空索引窗口。
        """
        staging = self._new_staging_index()
        for ch in chunks:
            staging._add_chunk(
                ch["chunk_id"],
                self._tokenize(ch["content"]),
                tenant_id=ch.get("tenant_id", "default"),
                owner_id=ch.get("owner_id"),
                document_id=ch.get("document_id"),
                file_type=ch.get("file_type"),
                metadata=ch.get("metadata"),
            )
        self._install_index(staging)
        logger.info(f"BM25 索引构建完成，共 {len(self._chunk_ids)} 个分片")

    async def ensure_index(self, db):
        """确保 BM25 索引已构建：优先尝试从 PG 快照加载；否则全量从 PG 重建 + 落盘。

        启动期 cold start 时实测加载 ≈25ms，远快于全量重建 ≈1.8s（402 chunks）。
        快照校验失败（schema 不兼容 / 与 chunks 表脱钩）会自动 fallback 到全量重建。

        「加载/重建 + 落盘」整段在 ``_index_lock`` 内，锁内二次检查 ``_index_built``，
        保证并发首查只构建一次（否则多个协程会重复建索引并互相覆盖）。
        """
        if self._index_built:
            return
        async with self._index_lock:
            if self._index_built:
                return
            # 0. 优先尝试 PG 快照加载（Day 9 Task 4）
            from app.services.bm25_persistence import (
                apply_snapshot,
                collect_fallback_metrics,
                load_snapshot,
                save_snapshot,
            )

            with collect_fallback_metrics():
                snap = await load_snapshot(db)
            if snap is not None:
                apply_snapshot(self, snap)
                return

            # 1. Fallback：全量从 PG 重建 → 立刻落盘，下次启动走快照路径
            chunks = await self._load_chunks_from_db(db)
            self.build_bm25_index(chunks)
            # 数据库是真相：这里有可能是「快照坏了/脱钩了」才走到重建，
            # 内存基线不可信，必须 force 覆盖（否则会被自己的旧基线判冲突卡死）。
            await save_snapshot(self, db, force=True)

    async def rebuild_from_db(self, db) -> tuple[int, int, bool]:
        """全量重建：持索引锁完成「读库 → 重建 → 落盘」。

        返回 ``(chunk_count, vocab_size, saved_ok)``；``saved_ok=False`` 表示内存索引
        已重建但快照落盘失败，由调用方决定是否报错（管理端据此返回 500）。

        先 ``await`` 查库、再同步 reset+build：查库期间旧索引仍然完整可查，
        不会出现「先清空、再等数据库」的空索引窗口。
        """
        from app.services.bm25_persistence import save_snapshot

        async with self._index_lock:
            chunks = await self._load_chunks_from_db(db)
            self.build_bm25_index(chunks)
            # 重建是「以 DB 为准」，绕过 CAS：内存里的基线可能正是要丢弃的那份快照
            ok = await save_snapshot(self, db, force=True)
            return len(chunks), len(self._postings), ok

    async def add_chunks(self, chunks: list[dict], db) -> None:
        """增量新增 chunks（若索引尚未构建，先全量加载现有 chunk，避免残缺索引）。

        ``ensure_index`` 必须在锁外先完成：它自己不持锁，但若在锁内调用，首次
        cold start 就会「持锁 → ensure_index 再申请同一把锁」而死锁。
        """
        await self.ensure_index(db)
        async with self._index_lock:
            changed = False
            for ch in chunks:
                changed |= self._add_chunk(
                    ch["chunk_id"],
                    self._tokenize(ch["content"]),
                    tenant_id=ch.get("tenant_id", "default"),
                    owner_id=ch.get("owner_id"),
                    document_id=ch.get("document_id"),
                    file_type=ch.get("file_type"),
                    metadata=ch.get("metadata"),
                )
            self._index_built = True
            if changed:
                self._idf_dirty = True
                # Day 9 Task 4：增量新增后落盘快照
                from app.services.bm25_persistence import save_snapshot
                await save_snapshot(self, db)

    async def remove_chunks(self, chunk_ids: list[int], db) -> None:
        """增量删除 chunks（幂等：不存在的 chunk_id 直接跳过）。"""
        await self.ensure_index(db)
        async with self._index_lock:
            changed = False
            for cid in chunk_ids:
                changed |= self._remove_chunk(cid)
            if changed:
                self._idf_dirty = True
                # Day 9 Task 4：增量删除后落盘快照
                from app.services.bm25_persistence import save_snapshot
                await save_snapshot(self, db)

    async def update_chunks(
        self,
        remove_ids: list[int],
        add_chunks: list[dict],
        db,
    ) -> None:
        """一次锁内完成「删旧分片 + 加新分片」，并且**只落一次快照**（F16）。

        为什么需要它：入库替换旧版本时先 ``remove_chunks`` 再 ``add_chunks``，
        两个方法各自会序列化整份 JSONB 并写库，同一份文档变更因此产生两次
        O(索引规模) 的写放大。合并后一次写库。

        语义：锁外先 ``ensure_index``（首次 cold start 若在锁内调用会自锁），
        锁内做删 + 加、标记 ``_idf_dirty``；**只有内存索引真的变了才保存**，
        没有变化（旧 id 不存在、新 chunk 已索引）不会产生多余写。

        ``add_chunks`` / ``remove_chunks`` 的默认行为保持不变：它们仍各自触发
        一次保存，既有调用方（空分片路径、删除文档路径）语义不受影响。
        """
        await self.ensure_index(db)
        async with self._index_lock:
            changed = False
            for cid in remove_ids:
                changed |= self._remove_chunk(cid)
            for ch in add_chunks:
                changed |= self._add_chunk(
                    ch["chunk_id"],
                    self._tokenize(ch["content"]),
                    tenant_id=ch.get("tenant_id", "default"),
                    owner_id=ch.get("owner_id"),
                    document_id=ch.get("document_id"),
                    file_type=ch.get("file_type"),
                    metadata=ch.get("metadata"),
                )
            self._index_built = True
            if changed:
                self._idf_dirty = True
                from app.services.bm25_persistence import save_snapshot
                # 增量写入走默认 force=False：CAS 冲突时放弃覆盖，由重建兜底
                await save_snapshot(self, db)

    def _reset_index(self) -> None:
        """清空索引（仅供测试/诊断；生产重建走 ``rebuild_from_db``，它在锁内整体换引用）。"""
        self._postings = {}
        self._chunk_freqs = {}
        self._doc_lengths = {}
        self._doc_freq = {}
        self._chunk_ids = set()
        self._chunk_scopes = {}
        self._chunk_attributes = {}
        self._total_tokens = 0
        self._idf = {}
        self._idf_dirty = True
        self._index_built = False

    def _add_chunk(
        self,
        chunk_id: int,
        tokens: list[str],
        *,
        tenant_id: str = "default",
        owner_id: int | None = None,
        document_id: int | None = None,
        file_type: str | None = None,
        metadata: dict | None = None,
    ) -> bool:
        """往倒排索引插入一个 chunk；已存在则跳过（幂等），返回是否发生变化。

        F29：额外记录过滤属性。缺省值保持兼容——老调用方不传时这些属性为空，
        带过滤条件检索时按「不匹配」处理（fail-closed），不影响无过滤路径。
        """
        if chunk_id in self._chunk_ids:
            return False
        freqs: dict[str, int] = {}
        for t in tokens:
            freqs[t] = freqs.get(t, 0) + 1
        self._chunk_freqs[chunk_id] = freqs
        self._doc_lengths[chunk_id] = len(tokens)
        self._total_tokens += len(tokens)
        self._chunk_ids.add(chunk_id)
        self._chunk_scopes[chunk_id] = (tenant_id or "default", owner_id)
        self._chunk_attributes[chunk_id] = {
            "document_id": document_id,
            "file_type": (file_type or "").strip().lower().lstrip("."),
            "metadata": sanitize_metadata(metadata),
        }
        for t, tf in freqs.items():
            self._postings.setdefault(t, {})[chunk_id] = tf
            self._doc_freq[t] = self._doc_freq.get(t, 0) + 1
        return True

    def _remove_chunk(self, chunk_id: int) -> bool:
        """从倒排索引删除一个 chunk；不存在则跳过（幂等），返回是否发生变化。"""
        freqs = self._chunk_freqs.pop(chunk_id, None)
        if freqs is None:
            return False
        self._chunk_ids.discard(chunk_id)
        self._chunk_scopes.pop(chunk_id, None)
        self._chunk_attributes.pop(chunk_id, None)
        self._total_tokens -= self._doc_lengths.pop(chunk_id, 0)
        for t, tf in freqs.items():
            post = self._postings.get(t)
            if post is not None:
                post.pop(chunk_id, None)
                if not post:
                    self._postings.pop(t, None)
            new_df = self._doc_freq.get(t, 0) - 1
            if new_df <= 0:
                self._doc_freq.pop(t, None)
            else:
                self._doc_freq[t] = new_df
        return True

    def _ensure_idf(self) -> None:
        """从 doc_freq 重算 idf（增量增删后置 dirty，懒计算）。"""
        if not self._idf_dirty:
            return
        self._idf = {}
        n = len(self._chunk_ids)
        if n == 0:
            self._idf_dirty = False
            return

        idf_sum = 0.0
        negative: list[str] = []
        for t, df in self._doc_freq.items():
            idf = math.log(n - df + 0.5) - math.log(df + 0.5)
            self._idf[t] = idf
            idf_sum += idf
            if idf < 0:
                negative.append(t)
        if self._idf:
            eps = self.BM25_EPSILON * (idf_sum / len(self._idf))
            for t in negative:
                self._idf[t] = eps
        self._idf_dirty = False

    def _bm25_score(self, query_tokens: list[str], chunk_id: int) -> float:
        """Okapi BM25 打分（k1=1.5, b=0.75），与 rank_bm25.BM25Okapi 一致。"""
        dl = self._doc_lengths.get(chunk_id, 0)
        n = len(self._chunk_ids)
        if dl == 0 or n == 0:
            return 0.0
        avgdl = self._total_tokens / n
        if avgdl <= 0:
            return 0.0

        score = 0.0
        for t in query_tokens:
            tf = self._postings.get(t, {}).get(chunk_id, 0)
            if tf == 0:
                continue
            idf = self._idf.get(t, 0.0)
            num = idf * tf * (self.BM25_K1 + 1)
            den = tf + self.BM25_K1 * (1 - self.BM25_B + self.BM25_B * dl / avgdl)
            score += num / den
        return score

    async def _load_chunks_from_db(self, db) -> list[dict]:
        """从数据库加载全部 chunk（含 F29 过滤属性）用于构建 BM25。"""
        from sqlalchemy import select
        from app.models.chunk import Chunk
        from app.models.document import Document

        result = await db.execute(
            select(
                Chunk.id,
                Chunk.content,
                Chunk.tenant_id,
                Chunk.owner_id,
                Chunk.document_id,
                Chunk.metadata_,
                Document.file_type,
            ).join(Document, Chunk.document_id == Document.id)
        )
        rows = result.all()
        return [
            {
                "chunk_id": r.id,
                "content": r.content,
                "tenant_id": r.tenant_id,
                "owner_id": r.owner_id,
                "document_id": r.document_id,
                "file_type": r.file_type,
                "metadata": r.metadata_ or {},
            }
            for r in rows
        ]

    def _tokenize(self, text: str) -> list[str]:
        """中文分词（jieba 精确模式 + 停用词过滤）；英文/数字/下划线按词切分。

        相比旧版「字符 + 双字滑动窗口」，jieba 切出语义完整的词并过滤停用词，
        可将 BM25 索引词汇表缩减约 34%；代价是字面命中率略降约 3pt，属
        「以少量精度换取索引/内存精简」的取舍，更适合大规模知识库。
        对比实验见 backend/output/tokenizer_compare.md。
        """
        text = text.lower()

        # 英文 / 数字 / 下划线：按连续字母数字串切分（与旧版保持一致）
        tokens = re.findall(r"[a-z0-9_]+", text)

        # 中文部分：去掉英文/数字后交给 jieba 分词，过滤停用词与纯标点
        chinese_part = re.sub(r"[a-z0-9_]+", " ", text)
        for word in jieba.cut(chinese_part):
            word = word.strip()
            if not word or word in CHINESE_STOPWORDS:
                continue
            # 只保留含中文的词，丢弃标点与纯空白
            if re.search(r"[一-鿿]", word):
                tokens.append(word)
        return tokens

    def _tokenize_char_window(self, text: str) -> list[str]:
        """旧版字符滑动窗口分词（保留用于「jieba vs 字符窗口」对比实验）。"""
        text = text.lower()
        english = re.findall(r"[a-z0-9_]+", text)
        chinese_chars = re.findall(r"[一-鿿]", text)
        chinese_bigrams = [
            text[i:i+2] for i in range(len(text)-1)
            if text[i] in chinese_chars and text[i+1] in chinese_chars
        ]
        return english + chinese_bigrams

    # ── 检索方法 ──────────────────────────────

    async def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        db,  # AsyncSession
        top_k: int | None = None,
        mode: str = "hybrid",
        enhance: str = "auto",
        access_scope=None,
        rerank_override: bool | None = None,
        apply_diversity: bool | None = None,
        filters: RetrievalFilters | dict | None = None,
    ) -> list[RetrievalResult]:
        """
        执行检索，返回排序后的结果列表。

        Args:
            query: 用户查询文本
            query_embedding: 查询向量（由 EmbeddingService 预计算）
            db: 数据库会话
            top_k: 返回数量
            mode: 消融实验用检索模式。
                  "hybrid"（默认）= BM25 + 向量 + RRF；
                  "bm25" = 仅 BM25 稀疏检索；
                  "vector" = 仅向量稠密检索。
            enhance: 查询增强开关。
                  "auto"（默认）= 读 config 的 query_rewrite_enabled / hyde_enabled；
                  "none" = 不增强；"rewrite" = 查询改写；"hyde" = HyDE。
            access_scope: 鉴权范围。
            rerank_override: 本次调用的精排开关，``None`` = 沿用实例配置。查询改写内部
                  用它让子查询召回跳过精排，而不是去改写 ``self.reranker_enabled``
                  （实例是进程级单例，改字段会被并发请求看见）。
            apply_diversity: 是否执行第 6 步「去重/配额/MMR」。
                  ``None``（默认）= 执行；``False`` = 跳过并保留当前排序。
                  查询改写的子查询必须传 ``False``：RRF 按子查询排名计分，子查询内部
                  先做 MMR 会污染排名；最终合并后由外层统一执行一次。
            filters: F29 元数据过滤（``RetrievalFilters`` 或同构 dict）。
                  ``None``/空条件 = 不额外约束；非法输入抛 ``ValueError``。
                  过滤在两路召回与候选池截断**之前**生效，且始终与 ``access_scope``
                  取 AND，不会放宽租户/所有者边界。

        Returns:
            排序后的 RetrievalResult 列表（已回填 content/document_title/metadata）

        Raises:
            ValueError: 鉴权开启但没有显式传 access_scope；或 filters 非法。
                `AccessScope` 的默认值（tenant=default / is_admin=True）是为了本地
                演示零配置，但在鉴权开启的部署里，漏传 scope 等于「静默返回全库」。
                这里 fail-fast，杜绝这类隐性越权路径（调用方若确实想读全量，应显式
                构造一个 demo scope，而不是省略参数）。
        """
        filters = coerce_filters(filters)
        if access_scope is None and settings.auth_enabled:
            raise ValueError("鉴权开启时检索必须显式提供 access_scope")

        k = top_k or self.top_k
        # 本次调用的精排开关（局部变量，绝不改实例字段）
        use_reranker = (
            self.reranker_enabled if rerank_override is None else rerank_override
        )

        # 查询增强（rewrite / hyde）：在进入单次检索前按开关分派。
        # 两者可叠加：rewrite 变体各自召回，原始 query 的向量检索用 HyDE 向量。
        use_rewrite, use_hyde = self._resolve_enhance(enhance)
        if use_rewrite:
            return await self._search_with_rewrite(
                query,
                query_embedding,
                db,
                k,
                mode,
                access_scope=access_scope,
                reranker_enabled=use_reranker,
                use_hyde=use_hyde,
                filters=filters,
            )
        if use_hyde:
            hypo_emb = await self._hyde_embedding(query)
            if hypo_emb:
                query_embedding = hypo_emb  # BM25 一路仍用原始 query 文本

        # 候选集大小：精排或多样性选择都需要比 k 更大的池子（reranker 关也要取够）
        mmr_enabled, mmr_lambda, max_per_doc = self._diversity_config()
        diversity_active = (
            apply_diversity is not False and (mmr_enabled or max_per_doc > 0)
        )
        candidate_k = (
            max(k, self.rerank_candidates)
            if (use_reranker or diversity_active)
            else k
        )

        # 0. 确保 BM25 索引就绪（首次/失效后从 PG 重建）
        await self.ensure_index(db)

        # 1. BM25 稀疏检索（mode="vector" 时跳过）
        bm25_results = (
            self._bm25_search(query, candidate_k * 2, access_scope=access_scope, filters=filters)
            if self._index_built and mode != "vector" else []
        )

        # 2. 向量稠密检索（mode="bm25" 时跳过；pgvector 余弦距离，走 HNSW 索引）
        vector_results = (
            await self._vector_search(
                query_embedding,
                candidate_k * 2,
                db,
                access_scope=access_scope,
                filters=filters,
            )
            if mode != "bm25" else []
        )

        # 3. 排序：单路模式直接用单路分数，hybrid 走 RRF 融合
        if mode == "bm25":
            ranked = bm25_results[:candidate_k]
        elif mode == "vector":
            ranked = vector_results[:candidate_k]
        else:
            ranked = self._rrf_fuse(bm25_results, vector_results, top_k=candidate_k)

        # 4. 从 DB 回填 chunk 详情（content / document_title / metadata）
        results = await self._hydrate_results(
            ranked,
            db,
            bm25_map=dict(bm25_results),
            vector_map=dict(vector_results),
            access_scope=access_scope,
        )

        # 5. Reranker 精排（返回候选池，交给后续多样性选择再截到 k）
        if use_reranker and len(results) > k:
            results = await self._safe_rerank(query, results, candidate_k)

        # 6. 去重 / 单文档配额 / MMR（子查询可显式关闭，避免污染 RRF 排名）
        if apply_diversity is not False:
            results = select_diverse_results(
                results,
                k,
                mmr_enabled=mmr_enabled,
                mmr_lambda=mmr_lambda,
                max_per_document=max_per_doc,
            )

        try:
            from app.metrics import RETRIEVAL_REQUESTS

            RETRIEVAL_REQUESTS.labels(
                mode,
                "hit" if results[:k] else "empty",
            ).inc()
        except Exception:
            pass
        return results[:k]

    def _resolve_enhance(self, enhance: str) -> tuple[bool, bool]:
        """把 enhance 参数解析为 (use_rewrite, use_hyde)。"""
        if enhance == "none":
            return False, False
        if enhance == "rewrite":
            return True, False
        if enhance == "hyde":
            return False, True
        # "auto"：读配置开关
        return self.query_rewrite_enabled, self.hyde_enabled

    def enhancement_uses_llm(self, enhance: str = "auto") -> bool:
        """该 enhance 模式是否可能调用 LLM（rewrite / HyDE 任一启用）。

        REST 单轮检索与 MCP ``hybrid_search`` 用它决定是否消费每用户 LLM 配额；
        与 ``hybrid_search`` 内部 ``_resolve_enhance("auto")`` 读同一份实例开关，
        避免调用方与检索实现的口径漂移。
        """
        use_rewrite, use_hyde = self._resolve_enhance(enhance)
        return bool(use_rewrite or use_hyde)

    def _diversity_config(self) -> tuple[bool, float, int]:
        """读取去重/配额/MMR 配置并做边界钳制（调用时读取，便于测试 monkeypatch）。"""
        enabled = bool(getattr(settings, "mmr_enabled", True))
        try:
            lam = float(getattr(settings, "mmr_lambda", 0.7))
        except (TypeError, ValueError):
            lam = 0.7
        if not math.isfinite(lam):
            lam = 0.7
        lam = min(1.0, max(0.0, lam))
        try:
            per_doc = int(getattr(settings, "max_chunks_per_document", 2))
        except (TypeError, ValueError):
            per_doc = 2
        return enabled, lam, per_doc

    async def _search_with_rewrite(
        self,
        query: str,
        query_embedding: list[float],
        db,
        k: int,
        mode: str,
        access_scope=None,
        reranker_enabled: bool | None = None,
        use_hyde: bool = False,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievalResult]:
        """查询改写：原始 query + LLM 改写变体分别召回（无精排），RRF 合并候选后统一精排。

        设计：每个变体先做「BM25+向量+RRF」粗召回取候选（candidate_k），合并去重后
        只对合并候选做一次 Reranker 精排——既避免对每个变体重复精排，又让精排在更大的
        合并候选集上工作（两段式召回→精排）。

        F24：``use_hyde=True`` 时，原始 query 这一路的**向量**改用 HyDE 假设文档向量，
        BM25 仍用原始 query 文本；改写变体各自用自己的文本向量。HyDE 只调用一次，
        失败/返回空则回退传入的 ``query_embedding``，rewrite 仍照常生效。

        子查询召回要「跳过精排」时通过 ``rerank_override=False`` 传给 ``hybrid_search``；
        同时传 ``apply_diversity=False`` 保留子查询原始排名供 RRF 计分，多样性只在合并
        （及可选精排）之后统一做一次。这里不改写 ``self.reranker_enabled``——它是进程级
        单例字段，来回赋值会让并发请求读到「被别人临时关掉精排」的状态，且 ``finally``
        恢复值也可能被覆盖。
        """
        from app.services.query_enhance import query_enhancer
        from app.services.embedding import embedding_service

        variants = await query_enhancer.rewrite(query)
        use_reranker = self.reranker_enabled if reranker_enabled is None else reranker_enabled
        mmr_enabled, mmr_lambda, max_per_doc = self._diversity_config()
        candidate_k = (
            max(k, self.rerank_candidates)
            if (use_reranker or mmr_enabled or max_per_doc > 0)
            else k
        )

        # F24：HyDE 只算一次，只影响「原始 query」的向量检索；BM25 文本保持原样
        original_embedding = query_embedding
        if use_hyde:
            hypo_emb = await self._hyde_embedding(query)
            if hypo_emb:
                original_embedding = hypo_emb

        result_lists: list[list[RetrievalResult]] = []
        result_lists.append(
            await self.hybrid_search(
                query,
                original_embedding,
                db,
                top_k=candidate_k,
                mode=mode,
                enhance="none",
                access_scope=access_scope,
                rerank_override=False,  # 子查询召回不做精排
                # 子查询保留原始排名供 RRF 合并；多样性只在合并后做一次
                apply_diversity=False,
                filters=filters,
            )
        )
        for q in variants:
            emb = await asyncio.to_thread(embedding_service.embed_query, q)
            result_lists.append(
                await self.hybrid_search(
                    q,
                    emb,
                    db,
                    top_k=candidate_k,
                    mode=mode,
                    enhance="none",
                    access_scope=access_scope,
                    rerank_override=False,  # 子查询召回不做精排
                    apply_diversity=False,
                    filters=filters,
                )
            )

        merged = self._rrf_merge_results(result_lists, candidate_k)
        if use_reranker and len(merged) > k:
            merged = await self._safe_rerank(query, merged, candidate_k)
        merged = select_diverse_results(
            merged,
            k,
            mmr_enabled=mmr_enabled,
            mmr_lambda=mmr_lambda,
            max_per_document=max_per_doc,
        )
        return merged[:k]

    def _rrf_merge_results(
        self,
        result_lists: list[list[RetrievalResult]],
        top_k: int,
    ) -> list[RetrievalResult]:
        """对多个查询各自的排序结果做 RRF 合并（按排名倒数加和）。"""
        rrf: dict[int, float] = {}
        best: dict[int, RetrievalResult] = {}
        for results in result_lists:
            for rank, r in enumerate(results):
                rrf[r.chunk_id] = rrf.get(r.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
                best.setdefault(r.chunk_id, r)

        n_lists = sum(1 for r in result_lists if r)
        if not rrf or n_lists == 0:
            return []

        ranked_ids = sorted(rrf, key=lambda cid: rrf[cid], reverse=True)[:top_k]
        max_score = n_lists / (RRF_K + 1)
        merged = []
        for cid in ranked_ids:
            r = best[cid]
            r.final_score = round(rrf[cid] / max_score, 4)
            merged.append(r)
        return merged

    async def _hyde_embedding(self, query: str) -> list[float] | None:
        """HyDE：生成假设回答文档并向量化；失败返回 None（回退原始 query 向量）。"""
        from app.services.query_enhance import query_enhancer
        from app.services.embedding import embedding_service
        from app.services.llm import LLMCostLimitError

        try:
            hypo = await query_enhancer.hyde(query)
            if not hypo:
                return None
            return await asyncio.to_thread(embedding_service.embed_query, hypo)
        except asyncio.CancelledError:
            raise
        except LLMCostLimitError:
            # 成本预算超限必须向上抛，不能被 HyDE 增强降级吞掉后继续检索/调 LLM
            raise
        except Exception as e:
            # HyDE 是增强项：生成/向量化失败不能让整次检索失败
            logger.warning(f"HyDE 向量化失败，回退原始 query 向量: {e!r}")
            return None

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        access_scope=None,
        filters: RetrievalFilters | dict | None = None,
    ) -> list[tuple[int, float]]:
        """BM25 检索：只对含查询词的候选 chunk 打分（倒排索引剪枝）。

        F29：``access_scope`` 与 ``filters`` 都在打分/``top_k`` 截断前生效。
        索引里缺少过滤属性（老快照/老调用方）的 chunk 直接判为不匹配。
        """
        if not self._index_built:
            return []
        filters = coerce_filters(filters)
        self._ensure_idf()
        tokens = self._tokenize(query)

        candidates: set[int] = set()
        for t in tokens:
            post = self._postings.get(t)
            if post:
                candidates.update(post.keys())

        if access_scope is not None:
            candidates = {
                cid for cid in candidates
                if access_scope.can_access(*self._chunk_scopes.get(cid, ("default", None)))
            }
        if filters is not None:
            matched: set[int] = set()
            for cid in candidates:
                attrs = self._chunk_attributes.get(cid) or {}
                if filters.matches(
                    document_id=attrs.get("document_id"),
                    file_type=attrs.get("file_type"),
                    metadata=attrs.get("metadata"),
                ):
                    matched.add(cid)
            candidates = matched
        scored = [(cid, self._bm25_score(tokens, cid)) for cid in candidates]
        scored = [(cid, s) for cid, s in scored if s > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))  # 分数降序，同分按 chunk_id 升序（与旧实现一致）
        return [(cid, float(s)) for cid, s in scored[:top_k]]

    async def _vector_search(
        self,
        query_embedding: list[float],
        top_k: int,
        db,
        access_scope=None,
        filters: RetrievalFilters | dict | None = None,
    ) -> list[tuple[int, float]]:
        """pgvector 余弦相似度检索（ORDER BY <=> 可命中 HNSW vector_cosine_ops）。

        F29：文档级/文件类型/分片元数据条件全部下推到 SQL，在 ``LIMIT top_k``
        之前生效；``AccessScope`` 条件始终保留并与过滤条件 AND。
        """
        from sqlalchemy import func, select
        from app.models.chunk import Chunk
        from app.models.document import Document

        filters = coerce_filters(filters)
        distance = Chunk.embedding.cosine_distance(query_embedding)
        conditions = [Chunk.embedding.isnot(None)]
        if access_scope is not None:
            conditions.extend(access_scope.conditions(Chunk))
        stmt = select(Chunk.id, (1 - distance).label("similarity"))
        if filters is not None:
            if filters.document_ids:
                conditions.append(Chunk.document_id.in_(list(filters.document_ids)))
            if filters.file_types:
                stmt = stmt.join(Document, Chunk.document_id == Document.id)
                conditions.append(
                    func.lower(Document.file_type).in_(sorted(filters.file_type_set or ()))
                )
            if filters.metadata:
                for key, value in filters.metadata.items():
                    if isinstance(value, bool):
                        rendered = "true" if value else "false"
                    else:
                        rendered = str(value)
                    # JSON 路径与值都走绑定参数，不拼接任何不可信字符串
                    conditions.append(Chunk.metadata_[key].as_string() == rendered)
        stmt = stmt.where(*conditions).order_by(distance).limit(top_k)
        result = await db.execute(stmt)
        rows = result.all()
        return [(row[0], float(row[1])) for row in rows]

    def _rrf_fuse(
        self,
        bm25_results: list[tuple[int, float]],
        vector_results: list[tuple[int, float]],
        top_k: int,
        k: int = RRF_K,
    ) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion：按各路的排名倒数加和。

        返回 [(chunk_id, fused_score)]，分数归一化到 0-1：
        同时出现在两路第一名时 = 1.0。
        """
        rrf: dict[int, float] = {}
        for rank, (chunk_id, _score) in enumerate(bm25_results):
            rrf[chunk_id] = rrf.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
        for rank, (chunk_id, _score) in enumerate(vector_results):
            rrf[chunk_id] = rrf.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)

        ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]

        n_rankers = (1 if bm25_results else 0) + (1 if vector_results else 0)
        max_score = n_rankers / (k + 1)
        if max_score > 0:
            return [(cid, round(s / max_score, 4)) for cid, s in ranked]
        return ranked

    async def _hydrate_results(
        self,
        ranked: list[tuple[int, float]],
        db,
        bm25_map: dict[int, float],
        vector_map: dict[int, float],
        access_scope=None,
    ) -> list[RetrievalResult]:
        """根据 chunk_id 列表回填 content / document_title / metadata。"""
        if not ranked:
            return []

        from sqlalchemy import select
        from app.models.chunk import Chunk
        from app.models.document import Document

        ids = [cid for cid, _s in ranked]
        conditions = [Chunk.id.in_(ids)]
        if access_scope is not None:
            conditions.extend(access_scope.conditions(Chunk))
        stmt = (
            select(Chunk, Document.title, Document.filename)
            .join(Document, Chunk.document_id == Document.id)
            .where(*conditions)
        )
        rows = (await db.execute(stmt)).all()
        row_map = {chunk.id: (chunk, title, filename) for chunk, title, filename in rows}

        results = []
        for chunk_id, fused_score in ranked:
            item = row_map.get(chunk_id)
            if item is None:
                continue
            chunk, title, filename = item
            results.append(RetrievalResult(
                chunk_id=chunk_id,
                content=chunk.content,
                document_id=chunk.document_id,
                document_title=title or filename,
                metadata=chunk.metadata_ or {},
                chunk_index=int(getattr(chunk, "chunk_index", 0) or 0),
                bm25_score=bm25_map.get(chunk_id, 0.0),
                vector_score=vector_map.get(chunk_id, 0.0),
                final_score=fused_score,
                embedding=self._coerce_embedding(getattr(chunk, "embedding", None)),
            ))

        return results

    @staticmethod
    def _coerce_embedding(value) -> list[float]:
        """把 pgvector 返回值（numpy / list）转成 float 列表；异常/非有限值一律当空。"""
        if value is None:
            return []
        out: list[float] = []
        try:
            for item in value:
                number = float(item)
                if not math.isfinite(number):
                    return []
                out.append(number)
        except (TypeError, ValueError):
            return []
        return out

    # ── Reranker ─────────────────────────────────────────────

    async def _safe_rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        k: int,
    ) -> list[RetrievalResult]:
        """Reranker 调用入口：先按 rerank_top_k 截断，再用 wait_for 包超时，超时按开关降级。

        设计动机：CPU 版 bge-reranker-base 在候选集 30、单条 ~250 字时 P50 ≈ 1.36s；
        偶发长尾会拖到 2-3s，体感等待差。设置硬超时 + 截断 + 降级，让精排失败
        时无缝回落到粗排（RRF 归一化分数），保证 P95 总在 2s 内。

        Args:
            query: 用户查询
            candidates: 粗排候选
            k: 输出保留条数（F25 的多样性选择传入 candidate_k，以保留更大候选池）

        Returns:
            精排后结果；若 Reranker 超时降级则返回按 final_score 排序的粗排候选前 k 条。
        """
        if not candidates:
            return candidates

        # 1. 截断送精排的候选数（rerank_top_k），避免长尾拖慢精排本身
        rerank_in = candidates[: max(k, self.rerank_top_k)]

        # 2. 超时硬护栏：超时后按 rerank_fallback_on_timeout 决定降级还是抛错
        try:
            reranked = await asyncio.wait_for(
                self._rerank_results(query, rerank_in),
                timeout=self.rerank_timeout,
            )
            _record_rerank_request("ok")
            return reranked[:k]
        except asyncio.TimeoutError:
            logger.warning(
                f"Reranker 超时（>{self.rerank_timeout:.2f}s，候选 {len(rerank_in)} 条），"
                f"降级到粗排 top{k}"
            )
            if self.rerank_fallback_on_timeout:
                _record_rerank_request("fallback")
                _record_reranker_fallback("timeout")
                # 回退：按粗排 final_score 取 top-k（不标注 rerank_score=0，便于排查超时）
                for r in candidates:
                    r.rerank_score = 0.0
                return sorted(candidates, key=lambda x: x.final_score, reverse=True)[:k]
            _record_rerank_request("error")
            raise
        except Exception as e:
            logger.error(f"Reranker 异常：{e!r}，降级到粗排 top{k}")
            if self.rerank_fallback_on_timeout:
                _record_rerank_request("fallback")
                _record_reranker_fallback("error")
                for r in candidates:
                    r.rerank_score = 0.0
                return sorted(candidates, key=lambda x: x.final_score, reverse=True)[:k]
            _record_rerank_request("error")
            raise

    @staticmethod
    def _sigmoid(x: float) -> float:
        """把 CrossEncoder 原始 logits 归一化到 (0, 1)。"""
        return 1.0 / (1.0 + math.exp(-x))

    async def _rerank_results(
        self,
        query: str,
        candidates: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """BGE-Reranker 精排：对粗排候选重打分并融合。

        注意：本机 sentence-transformers 版本的 CrossEncoder 没有
        compute_score 方法（只有 predict）；且 predict 对单标签模型默认
        已应用 sigmoid，返回值即 (0, 1) 概率，可直接与 RRF 融合分加权，
        无需再归一化。
        """
        if not self._reranker:
            async with self._reranker_load_lock:
                if not self._reranker:
                    # 模型下载/加载是阻塞操作，丢线程池避免卡住事件循环
                    await asyncio.to_thread(self._load_reranker)

        pairs = [[query, c.content] for c in candidates]
        # CrossEncoder 推理是 CPU/GPU 阻塞，丢线程池
        from app.config import settings

        scores = await asyncio.to_thread(
            self._reranker.predict,
            pairs,
            batch_size=settings.rerank_batch_size,
            show_progress_bar=False,
        )

        for r, s in zip(candidates, scores):
            s = float(s)
            # 防御性截断：确保融合分处于 (0, 1)，避免个别版本返回原始 logits
            if s < 0.0 or s > 1.0:
                s = self._sigmoid(s)
            r.rerank_score = s
            r.final_score = (
                r.final_score * (1 - self.rerank_weight) +
                r.rerank_score * self.rerank_weight
            )

        return sorted(candidates, key=lambda x: x.final_score, reverse=True)

    def _load_reranker(self):
        """Lazy load Reranker 模型"""
        from sentence_transformers import CrossEncoder
        from app.config import settings

        logger.info("正在加载 Reranker 模型...")
        self._reranker = CrossEncoder(settings.reranker_model, device=settings.embedding_device)
        logger.info("Reranker 模型加载完成")


# 全局单例
retriever = HybridRetriever()
