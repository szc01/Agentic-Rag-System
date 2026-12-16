"""引用格式化工具"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import re


NO_CITATION_ANSWER = "根据当前知识库中的可检索资料，无法给出带可靠来源引用的回答。"

# F21：检索结果相关度过低时的统一拒答文案。与 NO_CITATION_ANSWER（LLM 给了答案
# 但引用不合法）区分开：这里表示「证据本身不足，根本没调用 LLM」。
INSUFFICIENT_EVIDENCE_ANSWER = (
    "根据当前知识库的检索结果，没有找到与本问题足够相关的内容，"
    "无法给出可靠回答。建议换一种问法，或先入库更相关的资料。"
)

# F20：被引原文上限。够人工核对整段论证，又不至于把整篇文档塞进响应体。
# 与 content_snippet（固定 100 字，仅用于卡片摘要）是两个不同用途的字段。
CITATION_CHUNK_CONTENT_LIMIT = 2000


def as_optional_int(value) -> Optional[int]:
    """把元数据里的页码/序号转成 Optional[int]；缺失、布尔、非数值一律 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError：float('inf') / 超长 float 转 int 会抛，按「非法」处理
        return None


def citation_page_num(metadata: Optional[dict]) -> Optional[int]:
    """从 chunk metadata 里取页码（parser 写的是 metadata.page_num）。"""
    if not isinstance(metadata, dict):
        return None
    return as_optional_int(metadata.get("page_num"))


class CitationValidationError(ValueError):
    """Raised when an answer has missing or out-of-range citation markers."""


# 引用标记的唯一解析口径：`[1]`、`[12]`……流式校验与终态校验共用，
# 避免「流式放行一半、末尾兜底换答案」的两套规则互相漂移。
CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")


def find_citation_markers(text: str) -> list[int]:
    """按出现顺序返回文本中的全部引用编号（含重复）。"""
    return [int(n) for n in CITATION_MARKER_RE.findall(text or "")]


def assert_citation_markers_in_range(text: str, chunk_count: int) -> None:
    """文本里出现任何越界引用编号就抛 ``CitationValidationError``。

    流式合成每推一个 token 都要过这道闸：越界标记一旦推出就再也收不回来，
    只靠末尾 ``enforce_citations`` 兜底等于把 `[9]` 送到用户屏幕上再删。
    """
    for ref in find_citation_markers(text):
        if ref < 1 or ref > chunk_count:
            raise CitationValidationError(
                f"引用编号 [{ref}] 超出范围（可用片段 {chunk_count} 条）"
            )


@dataclass
class FormattedCitation:
    """格式化后的引用"""
    index: int  # 引用编号 [1], [2] ...
    inline_mark: str  # 内联标记，如 "[1]"
    display_text: str  # 展示文本，如 "《企业制度手册》第3章"
    source_snippet: str  # 原文片段


def format_citations(citations: list[dict]) -> list[FormattedCitation]:
    """
    将原始引用列表格式化为可展示的引用对象。
    
    Args:
        citations: [{"chunk_id", "document_title", "section", "content_snippet"}, ...]
        
    Returns:
        格式化后的引用列表
    """
    formatted = []
    for i, cit in enumerate(citations, start=1):
        title = cit.get("document_title", "未知来源")
        section = cit.get("section", "")
        snippet = (cit.get("content_snippet") or "")[:150]

        display = f"《{title}》"
        if section:
            display += f" · {section}"

        formatted.append(FormattedCitation(
            index=i,
            inline_mark=f"[{i}]",
            display_text=display,
            source_snippet=snippet,
        ))

    return formatted


def insert_citation_marks(answer: str, citations: list[dict]) -> str:
    """
    确保答案文本中的引用标记格式统一。
    
    如果 LLM 已经输出了 [n] 标记则保留，
    否则在答案末尾追加引用列表。
    
    Args:
        answer: 原始答案文本
        citations: 引用列表
        
    Returns:
        处理后的答案文本
    """
    import re

    # 检查是否已有 [n] 标记
    has_inline_citations = bool(re.search(r"\[\d+\]", answer))

    if has_inline_citations and citations:
        # 已有内联引用，追加引用说明
        ref_section = "\n\n---\n**参考文献：**\n"
        for i, cit in enumerate(citations, 1):
            title = cit.get("document_title", "未知")
            section = cit.get("section", "")
            line = f"[{i}] {title}"
            if section:
                line += f"（{section}）"
            ref_section += f"{line}\n"
        return answer + ref_section
    elif citations:
        # 无内联引用，在末尾追加
        ref_section = "\n\n---\n**参考来源：**\n"
        for i, cit in enumerate(citations, 1):
            title = cit.get("document_title", "未知")
            snippet = (cit.get("content_snippet") or "")[:100]
            ref_section += f"[{i}] {title}: \"{snippet}...\"\n"
        return answer + ref_section

    return answer


def enforce_citations(
    answer: str,
    citations: list,
    source_chunks: list[dict],
) -> tuple[str, list, bool]:
    """Fail closed unless every answer citation maps to a retrieved chunk.

    Returns ``(answer, normalized_citations, valid)``.  When validation fails,
    the factual answer is replaced by a refusal so an uncited answer is never
    returned to the caller as if it were trustworthy.
    """
    text = (answer or "").strip()
    if not text:
        return NO_CITATION_ANSWER, [], False

    refs = sorted(set(find_citation_markers(text)))
    if not refs:
        return NO_CITATION_ANSWER, [], False
    if any(ref < 1 or ref > len(source_chunks) for ref in refs):
        return NO_CITATION_ANSWER, [], False

    normalized = []
    for ref in refs:
        chunk = source_chunks[ref - 1]
        metadata = chunk.get("metadata") or {}
        content = chunk.get("content") or ""
        normalized.append({
            "chunk_id": chunk.get("chunk_id", 0),
            "document_title": chunk.get("document_title", ""),
            "section": metadata.get("section", ""),
            "content_snippet": content[:100],
            # F20：定位信息 + 被引原文。字段只从 source chunk 的权威值补齐，
            # 不让 LLM 在 JSON 里自报的页码/序号影响核对结果。
            "page_num": citation_page_num(metadata),
            "chunk_index": as_optional_int(chunk.get("chunk_index")),
            "document_id": as_optional_int(chunk.get("document_id")),
            "chunk_content": content[:CITATION_CHUNK_CONTENT_LIMIT],
        })
    # A provider may return a citation object with no inline marker; the
    # marker check above is the source of truth.
    return text, normalized, bool(citations or normalized)
