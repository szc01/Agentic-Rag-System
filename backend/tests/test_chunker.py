"""F22：分片长度与 embedding 截断口径一致。

修复前的问题：
  1. 表格/代码块整块入库不拆 —— 长表格必被 EmbeddingService 的
     ``t[:max_seq_length * 2]``（默认 1024 字符）静默截断，尾部永远检索不到；
  2. ``_split_by_structure`` 完全不限长度，整个章节成一个超限块；
  3. 段落路径没有 overlap（只有长度兜底路径有）；
  4. ``MIN_CHUNK_SIZE`` 在多处直接丢弃短块 —— 短 FAQ / 条款直接消失。

本文件逐条钉住：MAX_CHUNK_CHARS 与 embedding 对齐、每块不超上限、表格拆行且
表头重复/数据行不丢、长章节受限、段落 overlap、短 FAQ 保留、metadata 与
chunk_index 连续、空 block 不产 chunk、脚本调用签名兼容。
"""
import pytest

from app.services.chunker import (
    MIN_CHUNK_SIZE,
    DocumentChunker,
)


def _blocks(*items, **common_meta) -> list[dict]:
    result = []
    for content in items:
        result.append({"content": content, "metadata": dict(common_meta)})
    return result


# ── 1. 常量与 embedding 截断对齐 ──────────────────────────


class TestMaxChunkCharsAlignment:
    def test_constant_matches_embedding_truncation(self):
        from app.services.chunker import MAX_CHUNK_CHARS
        from app.services.embedding import EmbeddingService

        assert MAX_CHUNK_CHARS == EmbeddingService().max_seq_length * 2

    def test_chunk_size_is_clamped_to_max(self):
        from app.services.chunker import MAX_CHUNK_CHARS

        chunker = DocumentChunker(chunk_size=5000, overlap=50)
        assert chunker.chunk_size == MAX_CHUNK_CHARS

        chunks = chunker.chunk_blocks(_blocks("长" * 6000))
        assert chunks
        assert all(len(c.content) <= MAX_CHUNK_CHARS for c in chunks)

    def test_overlap_is_clamped_below_chunk_size(self):
        chunker = DocumentChunker(chunk_size=100, overlap=500)
        assert chunker.overlap < chunker.chunk_size

        chunks = chunker.chunk_blocks(_blocks("段落内容。" * 200))
        assert chunks
        assert all(len(c.content) <= 100 for c in chunks)
        # 不因 overlap 过大而死循环 / 产生重复空块
        assert len(chunks) < 200


# ── 2. 表格：按行拆分、表头重复、数据行不丢 ────────────────


class TestTableSplit:
    @staticmethod
    def _table_content(rows: int = 60) -> tuple[str, list[str]]:
        header = "| 项目 | 说明 |"
        separator = "| --- | --- |"
        data = [f"| 第{i}行数据 | 数值{i}说明 |" for i in range(rows)]
        return "\n".join([header, separator] + data), data

    def test_long_table_is_split_by_rows_with_repeated_header(self):
        content, data_lines = self._table_content(60)
        chunker = DocumentChunker(chunk_size=200, overlap=50)

        chunks = chunker.chunk_blocks(
            [{"content": content, "metadata": {"is_table": True, "page_num": 3}}]
        )

        assert len(chunks) > 1, "60 行的表格在 200 字符上限下必须拆成多块"
        assert all(len(c.content) <= 200 for c in chunks)
        header = "| 项目 | 说明 |"
        assert all(c.content.startswith(header) for c in chunks), "续块必须重复表头"
        # 每条数据行按序出现且只出现一次（表头/分隔行会随块重复，不算数据行）
        joined = "\n".join(c.content for c in chunks)
        for line in data_lines:
            assert joined.count(line) == 1
        # 顺序保持
        positions = [joined.index(line) for line in data_lines]
        assert positions == sorted(positions)
        # metadata 保留
        assert all(c.metadata["is_table"] is True for c in chunks)
        assert all(c.metadata["page_num"] == 3 for c in chunks)

    def test_overlong_single_row_is_hard_split_without_losing_content(self):
        header = "| 列 |"
        overlong = "| " + ("x" * 900) + " |"
        content = header + "\n" + overlong
        chunker = DocumentChunker(chunk_size=200, overlap=50)

        chunks = chunker.chunk_blocks(
            [{"content": content, "metadata": {"is_table": True}}]
        )

        assert all(len(c.content) <= 200 for c in chunks)
        joined = "".join(c.content for c in chunks)
        assert "x" * 900 in joined, "超长行必须完整保留"
        assert joined.count("x") == 900, "硬切不重复内容"

    def test_overlong_header_degrades_to_hard_split(self):
        content = "头" * 600 + "\n| a | b |"
        chunker = DocumentChunker(chunk_size=200, overlap=50)

        chunks = chunker.chunk_blocks(
            [{"content": content, "metadata": {"is_table": True}}]
        )

        assert all(len(c.content) <= 200 for c in chunks)
        joined = "".join(c.content for c in chunks)
        assert "头" * 600 in joined


# ── 3. 代码块 / 长章节 / 段落 ─────────────────────────────


class TestTextSplit:
    def test_code_block_is_hard_split_without_loss(self):
        code = "\n".join(f"line_{i} = {i}" for i in range(400))
        chunker = DocumentChunker(chunk_size=200, overlap=50)

        chunks = chunker.chunk_blocks(
            [{"content": code, "metadata": {"is_code": True}}]
        )

        assert len(chunks) > 1
        assert all(len(c.content) <= 200 for c in chunks)
        # 硬切点可能落在空白处，chunk 边界会 strip 掉空白；去掉所有空白后必须完全一致
        joined = "".join(c.content for c in chunks)
        assert "".join(joined.split()) == "".join(code.split())
        assert joined.count("line_") == code.count("line_")
        assert "line_399 = 399" in joined

    def test_long_heading_section_is_capped(self):
        body = "\n".join("这是一个很长的章节段落，用来验证标题路径也会套用同一长度上限。" for _ in range(40))
        content = "## 第一章 总则\n" + body
        chunker = DocumentChunker(chunk_size=200, overlap=50)

        chunks = chunker.chunk_blocks(
            [{"content": content, "metadata": {"is_heading": True, "page_num": 7}}]
        )

        assert len(chunks) > 1
        assert all(len(c.content) <= 200 for c in chunks)
        assert all(c.metadata["page_num"] == 7 for c in chunks)
        joined = "\n".join(c.content for c in chunks)
        assert "第一章 总则" in joined

    def test_adjacent_paragraph_chunks_have_overlap(self):
        # 70 字段落 + 20 字 overlap = 91 ≤ 100，能真正带上尾巴；
        # 80 字段落 + 20 字会超限，实现会正确地放弃重叠而不是超限。
        paragraphs = ["甲" * 70, "乙" * 70, "丙" * 70]
        content = "\n\n".join(paragraphs)
        chunker = DocumentChunker(chunk_size=100, overlap=20)

        chunks = chunker.chunk_blocks(_blocks(content))

        assert len(chunks) >= 2
        assert all(len(c.content) <= 100 for c in chunks)
        # 相邻块之间存在非空 overlap（上一块末尾 20 字出现在下一块开头）
        for prev, nxt in zip(chunks, chunks[1:]):
            tail = prev.content[-20:]
            assert tail
            assert nxt.content.startswith(tail)

    def test_overlap_is_capped_at_half_chunk_size(self):
        chunker = DocumentChunker(chunk_size=100, overlap=99)
        assert chunker.overlap == 50

        content = "".join(f"{i:04d}" for i in range(300))  # 1200 字符，字符各不相同
        chunks = chunker.chunk_blocks(_blocks(content))

        assert all(c.content.strip() for c in chunks)
        assert all(len(c.content) <= 100 for c in chunks)
        # 每次至少前进 50 字符：不会退化成「每次 1 字符、201 个重复块」
        assert len(chunks) <= 1200 // 50 + 2
        assert len({c.content for c in chunks}) == len(chunks)

    def test_short_faq_is_kept(self):
        faq = "Q: 退款多久到账？\nA: 3 个工作日。"
        assert len(faq) < MIN_CHUNK_SIZE
        chunker = DocumentChunker()

        chunks = chunker.chunk_blocks(_blocks(faq))

        assert len(chunks) == 1
        assert "退款多久到账" in chunks[0].content

    def test_short_tail_prefers_merging_into_neighbour(self):
        chunker = DocumentChunker(chunk_size=100, overlap=0, min_chunk_size=50)
        # 直接验证碎片合并策略：短碎片并入前一块（不超上限）
        merged = chunker._merge_short_pieces(["甲" * 60, "乙" * 20])
        assert merged == ["甲" * 60 + "\n" + "乙" * 20]

        # 放不下时独立保留（不丢弃）
        kept = chunker._merge_short_pieces(["甲" * 90, "乙" * 20])
        assert len(kept) == 2
        assert kept[1] == "乙" * 20

    def test_no_chunk_exceeds_limit_for_mixed_content(self):
        chunker = DocumentChunker(chunk_size=300, overlap=50)
        blocks = [
            {"content": "普通段落。" * 200, "metadata": {}},
            {"content": "\n".join("| 行 | 值 |" for _ in range(200)), "metadata": {"is_table": True}},
            {"content": "code " * 600, "metadata": {"is_code": True}},
            {"content": "## 标题\n" + "正文" * 600, "metadata": {"is_heading": True}},
        ]

        chunks = chunker.chunk_blocks(blocks, document_id=11)

        assert chunks
        assert all(len(c.content) <= 300 for c in chunks)
        assert all(c.metadata["document_id"] == 11 for c in chunks)


# ── 4. chunk_index / 空 block / 调用签名 ───────────────────


class TestIndexAndCompat:
    def test_chunk_index_is_continuous_across_blocks(self):
        chunker = DocumentChunker(chunk_size=100, overlap=20)
        blocks = [
            {"content": "甲" * 250, "metadata": {}},
            {"content": "| h | v |\n" + "\n".join("| r | v |" for _ in range(80)), "metadata": {"is_table": True}},
            {"content": "## 标题\n" + "乙" * 250, "metadata": {"is_heading": True}},
        ]

        chunks = chunker.chunk_blocks(blocks, document_id=5)

        assert len(chunks) > 3
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        assert all(c.metadata["document_id"] == 5 for c in chunks)

    def test_blank_blocks_produce_no_chunks(self):
        chunker = DocumentChunker()

        chunks = chunker.chunk_blocks([
            {"content": "", "metadata": {}},
            {"content": "   \n\n\t ", "metadata": {}},
            {"content": None, "metadata": {}},
        ])

        assert chunks == []

    def test_eval_chunking_call_signature_still_works(self):
        """scripts/eval_chunking.py 用 DocumentChunker(chunk_size, overlap).chunk_blocks(blocks, document_id=)。"""
        chunker = DocumentChunker(chunk_size=300, overlap=50)
        chunks = chunker.chunk_blocks(
            [{"content": "# 文档\n\n" + "评测文本。" * 100, "metadata": {"source_type": "markdown"}}],
            document_id=3,
        )

        assert chunks
        assert all(hasattr(c, "content") and hasattr(c, "chunk_index") for c in chunks)
        assert all(len(c.content) <= 300 for c in chunks)

    @pytest.mark.parametrize("chunk_size", [300, 500, 800])
    def test_common_chunk_sizes_are_respected(self, chunk_size):
        chunker = DocumentChunker(chunk_size=chunk_size, overlap=50)
        chunks = chunker.chunk_blocks(_blocks("内容。" * 2000))

        assert chunks
        assert all(len(c.content) <= chunk_size for c in chunks)