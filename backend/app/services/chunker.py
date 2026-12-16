"""智能分片器：将解析出的文本块切分为适合检索的 Chunk。

F22：分片长度必须与向量侧的截断口径一致。
``EmbeddingService`` 在 embed_texts 里做 ``t[:max_seq_length * 2]``
（默认 max_seq_length=512 → 1024 字符），超过这个长度的分片会被**静默截断**：
尾部内容既进不了向量，也永远不会被向量检索命中。因此这里定义硬上限
``MAX_CHUNK_CHARS = 1024``，任何分支产出的 chunk 都不得超过
``min(chunk_size, MAX_CHUNK_CHARS)``。

同时修复了旧实现的四个数据丢失/失真问题：
  1. 表格/代码块整块入库不拆（长表格必被向量侧截断）；
  2. ``_split_by_structure`` 完全不限长度；
  3. 段落路径没有 overlap（overlap 只在长度兜底路径生效）；
  4. ``MIN_CHUNK_SIZE`` 在多处直接丢弃短块（短 FAQ / 条款会消失）。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# 默认分片参数
DEFAULT_CHUNK_SIZE = 500       # 每片目标字符数（中文约 250-300 字）
DEFAULT_CHUNK_OVERLAP = 50     # 相邻分片重叠字符数
MIN_CHUNK_SIZE = 50           # 最小分片大小（低于此值不再丢弃，优先并入相邻块）

# 与 EmbeddingService(max_seq_length=512) 的 t[:max_seq_length * 2] 对齐：
# 超过这个长度的分片在向量侧会被静默截断（尾部内容永远检索不到）。
# tests/test_chunker.py 有一条断言钉住「本常量 == EmbeddingService().max_seq_length * 2」。
MAX_CHUNK_CHARS = 1024


@dataclass
class Chunk:
    """一个分片"""
    content: str
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)
    token_count: int = 0


@dataclass
class SubQuery:
    """Planner 分解出的子查询"""
    query: str
    rationale: str = ""        # 为什么需要查这个子问题


class DocumentChunker:
    """
    多策略混合分片器。

    策略优先级：
      1. 标题/章节边界分割（保留语义完整性）
      2. 段落边界分割（自然段落，相邻块带 overlap）
      3. 固定长度截断 + 重叠（兜底，保证内容不丢）

    特殊处理：
      - 表格按行拆分，续块重复表头（首块含表头）
      - 代码块按长度硬切（不重复内容）
      - 中文按句子/子句断句（避免在词语中间切断）
      - 短块不再丢弃：低于 MIN_CHUNK_SIZE 的碎片优先并入相邻块，放不下也独立保留
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_chunk_size: int = MIN_CHUNK_SIZE,
    ):
        # 硬上限：任何分支都不得超过与 embedding 截断对齐的 1024
        self.chunk_size = max(1, min(int(chunk_size), MAX_CHUNK_CHARS))
        # overlap 必须明显小于上限：只钳到「< chunk_size」时，overlap=chunk_size-1
        # 会让每次只前进 1 个字符，产出大量几乎只含旧内容的重复块。
        self.overlap = max(0, min(int(overlap), self.chunk_size // 2))
        self.min_chunk_size = max(0, int(min_chunk_size))

    # ── 入口 ──────────────────────────────────────────

    def chunk_blocks(
        self,
        blocks: list[dict],  # [{"content": ..., "metadata": ...}, ...]
        document_id: int = 0,
    ) -> list[Chunk]:
        """
        将 Parser 输出的文本块列表切分为 Chunk 列表。

        Args:
            blocks: 解析器输出的文本块列表
            document_id: 所属文档 ID

        Returns:
            list[Chunk]: 分片列表（chunk_index 跨 block 连续从 0 递增）
        """
        chunks: list[Chunk] = []
        global_idx = 0

        for block in blocks:
            content = block.get("content") or ""
            meta = block.get("metadata") or {}

            # 只跳过纯空白 block（旧实现会把短 FAQ 一起丢掉）
            if not content.strip():
                continue

            if meta.get("is_table"):
                pieces = self._split_table(content)
            elif meta.get("is_code"):
                pieces = self._hard_split(content)
            elif meta.get("is_heading"):
                pieces = self._split_by_structure(content)
            else:
                pieces = self._split_text(content)

            for piece in pieces:
                piece = piece.strip()
                if not piece:
                    continue
                chunks.append(Chunk(
                    content=piece,
                    chunk_index=global_idx,
                    metadata={**meta, "document_id": document_id},
                    token_count=self._estimate_tokens(piece),
                ))
                global_idx += 1

        return chunks

    # ── 表格 / 代码 ────────────────────────────────────

    def _split_table(self, content: str) -> list[str]:
        """表格按行拆分，续块重复表头。

        规则：
          - 首行视为表头；数据行按原顺序装入，每块 ≤ chunk_size；
          - 超限时开新块并重复表头；
          - 单行本身超限 → 该行按长度硬切（内容不丢，不重复数据行）；
          - 首行本身超限 → 整段退化为长度硬切（无法再重复表头）；
          - 表头 + 单行本身就放不下 → 退化为「表头单独成块、数据行不带表头」，
            绝不拼出超过 chunk_size 的块（否则会突破 MAX_CHUNK_CHARS，
            重新触发 embedding 侧静默截断）；
          - 只有表头、没有数据行 → 返回表头，内容不丢。
        """
        lines = content.splitlines()
        if not lines:
            return []
        if len(lines) == 1:
            return self._hard_split(lines[0])

        header = lines[0]
        body = [line for line in lines[1:] if line.strip()]
        if len(header) > self.chunk_size:
            return self._hard_split(content)
        if not body:
            # 仅表头 / 表头后全是空行：保留表头，不能返回空列表
            return [header] if header.strip() else []

        pieces: list[str] = []
        buffer = header
        started = False

        for line in body:
            if len(line) > self.chunk_size:
                # 单行超限：先输出已有块，再对该行做长度硬切
                if started and buffer:
                    pieces.append(buffer)
                segments = self._hard_split(line)
                if segments:
                    merged = f"{header}\n{segments[0]}" if header else segments[0]
                    if len(merged) <= self.chunk_size:
                        pieces.append(merged)
                    else:
                        if header:
                            pieces.append(header)
                        pieces.append(segments[0])
                    pieces.extend(segments[1:])
                buffer = header
                started = False
                continue

            candidate = f"{buffer}\n{line}" if buffer else line
            if len(candidate) <= self.chunk_size:
                buffer = candidate
                started = True
                continue

            # 当前块已满：先输出（只有装入过数据行才输出，避免孤零零重复表头）
            if started and buffer:
                pieces.append(buffer)

            merged = f"{header}\n{line}" if header else line
            if len(merged) <= self.chunk_size:
                buffer = merged
                started = True
                continue

            # 表头 + 这一行本身就超限：表头单独成块，数据行不带表头。
            # 清空 header，避免后续每一行都跟着重复一个放不下的表头。
            if header:
                pieces.append(header)
                header = ""
            buffer = line
            started = True

        if started and buffer:
            pieces.append(buffer)
        return pieces

    # ── 标题 / 结构 ────────────────────────────────────

    def _split_by_structure(self, text: str) -> list[str]:
        """按子标题聚段，再套用与正文相同的长度上限与拆分逻辑。"""
        segments: list[str] = []
        current: list[str] = []

        for line in text.splitlines():
            if self._is_structure_line(line) and current:
                segments.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            segments.append("\n".join(current))

        pieces: list[str] = []
        for segment in segments:
            if segment.strip():
                pieces.extend(self._split_text(segment))
        return pieces

    @staticmethod
    def _is_structure_line(line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        return stripped.startswith("#") or stripped.startswith((
            "一、", "二、", "三、", "四、", "五、",
            "1.", "2.", "3.", "4.", "5.",
            "（1）", "（2）", "（3）",
        ))

    # ── 正文：段落 + overlap + 长度兜底 ─────────────────

    def _split_text(self, text: str) -> list[str]:
        paragraphs = self._split_paragraphs(text)
        pieces: list[str] = []
        buffer = ""

        for para in paragraphs:
            if len(para) > self.chunk_size:
                if buffer:
                    pieces.append(buffer)
                    buffer = ""
                pieces.extend(self._split_by_length(para))
                continue

            candidate = f"{buffer}\n{para}" if buffer else para
            if len(candidate) <= self.chunk_size:
                buffer = candidate
                continue

            # 缓冲区已满：输出当前块，下一块带上 overlap 尾巴
            tail = self._overlap_tail(buffer)
            pieces.append(buffer)
            candidate = f"{tail}\n{para}" if tail else para
            if len(candidate) > self.chunk_size:
                candidate = para
            buffer = candidate

        if buffer:
            pieces.append(buffer)

        return self._merge_short_pieces(pieces)

    def _overlap_tail(self, buffer: str) -> str:
        """取上一块末尾 overlap 个字符；overlap=0 时返回空串。"""
        if not buffer or self.overlap <= 0:
            return ""
        return buffer[-self.overlap:]

    def _merge_short_pieces(self, pieces: list[str]) -> list[str]:
        """把低于 min_chunk_size 的碎片并入相邻块；放不下就独立保留。"""
        result: list[str] = []
        pending_short: Optional[str] = None

        for raw in pieces:
            piece = raw.strip()
            if not piece:
                continue

            if len(piece) >= self.min_chunk_size:
                if pending_short is not None:
                    merged = f"{pending_short}\n{piece}"
                    if len(merged) <= self.chunk_size:
                        result.append(merged)
                        pending_short = None
                        continue
                    result.append(pending_short)
                    pending_short = None
                result.append(piece)
                continue

            # 短碎片：优先并入前一块
            if result and len(result[-1]) + 1 + len(piece) <= self.chunk_size:
                result[-1] = f"{result[-1]}\n{piece}"
            elif pending_short is None:
                pending_short = piece
            else:
                merged = f"{pending_short}\n{piece}"
                if len(merged) <= self.chunk_size:
                    pending_short = merged
                else:
                    result.append(pending_short)
                    pending_short = piece

        if pending_short is not None:
            result.append(pending_short)
        return result

    # ── 基础工具 ──────────────────────────────────────

    def _split_paragraphs(self, text: str) -> list[str]:
        """按空行/换行分割为段落"""
        # 先按双换行（段落边界）分割
        raw_paragraphs = re.split(r"\n\s*\n", text)
        paragraphs: list[str] = []
        for p in raw_paragraphs:
            p = p.strip()
            if not p:
                continue
            # 单个段落内如果太长，按句号/分号再细分
            if len(p) > self.chunk_size * 1.5:
                sentences = re.split(r"(?<=[。！？；\n])", p)
                paragraphs.extend(s.strip() for s in sentences if s.strip())
            else:
                paragraphs.append(p)
        return paragraphs

    def _split_by_length(self, text: str) -> list[str]:
        """固定长度截断 + 重叠（兜底策略，保证内容不丢）"""
        segments = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            # 尝试在句号/换行处断开
            if end < text_len:
                break_point = text.rfind("。", start, end)
                if break_point == -1 or break_point < start + self.min_chunk_size:
                    break_point = text.rfind("\n", start, end)
                if break_point == -1 or break_point < start + self.min_chunk_size:
                    break_point = end
                else:
                    break_point += 1  # 包含句号
            else:
                break_point = text_len

            segment = text[start:break_point].strip()
            if segment:
                segments.append(segment)

            # 已切到文本末尾，直接退出，避免 start 回退造成死循环
            if break_point == text_len:
                break

            # 保底前进：overlap 已在 __init__ 钳制为 < chunk_size，
            # 这里再用 max(start + 1, ...) 兜底，保证一定推进
            start = max(start + 1, break_point - self.overlap)
        return segments

    def _hard_split(self, text: str) -> list[str]:
        """按长度硬切，不加 overlap（表格/代码的「内容不丢」兜底）。

        切点优先落在后半段的换行处：避免把 `line_16` 这类 token 拆成两半
        （代码块被切碎后语义会变）。找不到合适换行才按字符硬切。
        """
        text = text.strip()
        if not text:
            return []
        pieces: list[str] = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                newline = text.rfind("\n", start, end)
                if newline > start + self.chunk_size // 2:
                    end = newline
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            start = max(end, start + 1)
        return pieces

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """粗略估算 token 数（中文 ~1.5 字符/token，英文 ~4 字符/token）"""
        chinese_chars = len(re.compile(r"[\u4e00-\u9fff]").findall(text))
        other_chars = len(text) - chinese_chars
        return int(chinese_chars / 1.5 + other_chars / 4)


# 全局单例
chunker = DocumentChunker()
