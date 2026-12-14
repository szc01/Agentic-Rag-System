"""引用格式化工具"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import re


NO_CITATION_ANSWER = "根据当前知识库中的可检索资料，无法给出带可靠来源引用的回答。"


class CitationValidationError(ValueError):
    """Raised when an answer has missing or out-of-range citation markers."""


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

    refs = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    if not refs:
        return NO_CITATION_ANSWER, [], False
    if any(ref < 1 or ref > len(source_chunks) for ref in refs):
        return NO_CITATION_ANSWER, [], False

    normalized = []
    for ref in refs:
        chunk = source_chunks[ref - 1]
        normalized.append({
            "chunk_id": chunk.get("chunk_id", 0),
            "document_title": chunk.get("document_title", ""),
            "section": (chunk.get("metadata") or {}).get("section", ""),
            "content_snippet": (chunk.get("content") or "")[:100],
        })
    # A provider may return a citation object with no inline marker; the
    # marker check above is the source of truth.
    return text, normalized, bool(citations or normalized)
