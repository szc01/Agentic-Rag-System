"""文档解析器：支持 PDF / Word / Markdown / HTML / TXT → 统一文本块列表

F23：解析失败必须显式化，而不是静默「成功」或空转重试：
  - ``DocumentParseError``（ValueError 子类）标记确定性的解析失败，
    ``EmptyDocumentError`` / ``DocumentLimitError`` 是其子类；
  - 文本解码统一走 ``_decode_text``：utf-8-sig/utf-8 → gb18030 → 带 BOM 的 utf-16；
  - PDF 有页数上限、DOCX 有解压体积上限（在进入 pdfplumber / python-docx 之前拦）。
"""
from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ParsedBlock:
    """解析出的文本块"""
    content: str
    metadata: dict = field(default_factory=dict)
    # metadata 可包含: page_num, section_title, is_table, is_code, source_type


class UnsupportedFileFormat(ValueError):
    """文件扩展名没有对应解析器（例如旧版 .doc、未知后缀）。"""


class DocumentParseError(ValueError):
    """文档解析失败（确定性问题，重试没有意义）。

    ingestion 与 job 层据此区分「可重试的临时故障」与「换多少次都一样」的
    解析错误：后者首次即置 failed，不再 sleep 重试。
    """


class EmptyDocumentError(DocumentParseError):
    """解析出 0 个文本块（扫描版 PDF 可能需要 OCR）。"""


class DocumentLimitError(DocumentParseError):
    """文档超过解析边界（PDF 页数 / DOCX 解压体积）。"""


def _looks_like_binary(text: str) -> bool:
    """gb18030 几乎能「解码」任意字节，用控制字符比例兜住纯二进制乱码。"""
    if "\ufffd" in text:
        return True
    if not text:
        return False
    control = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r\f\b")
    return control > 0 and control / len(text) > 0.01


def _decode_text(path: Path) -> str:
    """按 utf-8-sig/utf-8 → gb18030 → 带 BOM 的 utf-16 顺序解码。

    与 Path.read_text 的 universal newlines 行为保持一致：统一把 CRLF/CR 归一成 LF，
    否则 Windows 上写出的文件（\\r\\n）会让 split("\\n\\n") 失效、整篇文档只解析出一块。

    全部失败（或解出来是二进制乱码）抛 ``DocumentParseError``，错误信息明确
    指出编码问题，便于上传方自行转码。
    """
    raw = path.read_bytes()

    def _normalize(text: str) -> str:
        return text.replace("\r\n", "\n").replace("\r", "\n")

    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if _looks_like_binary(text):
            continue
        return _normalize(text)

    # utf-16 只在有 BOM 时尝试：无 BOM 时会把普通 ASCII 文本解成乱码
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = raw.decode("utf-16")
            if not _looks_like_binary(text):
                return _normalize(text)
        except UnicodeDecodeError:
            pass

    raise DocumentParseError(
        f"无法解码文本文件 {path.name}：既不是 UTF-8/GB18030，也不是带 BOM 的 UTF-16，"
        f"文件可能是二进制或使用了其它编码"
    )


class DocumentParser:
    """
    统一文档解析入口。
    
    支持格式：
      - PDF  → pdfplumber（保留版面、表格）
      - Word → python-docx（段落 + 表格）
      - Markdown → 直接读取
      - HTML  → BeautifulSoup（html2text 已移除）
      - TXT   → 直接读取
    
    输出：Generator[ParsedBlock]，每个 block 是一个语义单元（段落/表格/标题）。
    """

    def __init__(self):
        self._parsers = {
            ".pdf": self._parse_pdf,
            ".docx": self._parse_docx,
            ".md": self._parse_markdown,
            ".markdown": self._parse_markdown,
            ".html": self._parse_html,
            ".htm": self._parse_html,
            ".txt": self._parse_text,
        }

    def parse(self, file_path: str | Path) -> Generator[ParsedBlock, None, None]:
        """
        根据文件扩展名自动选择解析器，生成文本块序列。
        
        Args:
            file_path: 文件路径
            
        Yields:
            ParsedBlock: 解析出的文本块
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        parser_func = self._parsers.get(ext)
        if not parser_func:
            # 不能回退纯文本：.doc / .xyz 按文本读只会产生乱码块，
            # 把「格式不支持」推迟成下游的检索质量事故。
            raise UnsupportedFileFormat(f"不支持的文件类型: {ext or 'unknown'}")

        try:
            yield from parser_func(path)
        except (DocumentParseError, UnsupportedFileFormat):
            # 已归类的解析错误原样透传：EmptyDocumentError / DocumentLimitError
            # 必须保留子类类型，job 层靠它区分「不可重试」。
            raise
        except Exception as e:
            # 第三方解析器（pdfplumber / python-docx / bs4…）抛出的确定性异常
            # （损坏 PDF、合法 ZIP 但不是 DOCX、HTML 解析失败等）统一归入
            # DocumentParseError：否则 job 会当成临时故障重试 3 次，且
            # job.error 里只有底层英文异常，用户看不懂。
            logger.error(f"解析文件 {file_path} 失败（{type(e).__name__}）: {e}")
            raise DocumentParseError(
                f"解析文件 {path.name} 失败（{type(e).__name__}）：{e}"
            ) from e

    # ── 各格式解析实现 ──────────────────────────────

    def _parse_pdf(self, path: Path) -> Generator[ParsedBlock, None, None]:
        """PDF 解析：逐页提取文本 + 表格（提取前先校验页数上限）"""
        import pdfplumber

        max_pages = settings.max_pdf_pages
        with pdfplumber.open(str(path)) as pdf:
            page_count = len(pdf.pages)
            if page_count > max_pages:
                raise DocumentLimitError(
                    f"PDF 页数 {page_count} 超过上限 {max_pages}，"
                    f"请拆分后上传（MAX_PDF_PAGES={max_pages}）"
                )
            for page_num, page in enumerate(pdf.pages, start=1):
                # 提取页面文本
                text = page.extract_text() or ""
                if text.strip():
                    yield ParsedBlock(
                        content=text.strip(),
                        metadata={"page_num": page_num, "source_type": "pdf"},
                    )

                # 提取表格
                tables = page.extract_tables()
                for table_idx, table in enumerate(tables or []):
                    if not table:
                        continue
                    rows = []
                    for row in table:
                        cell_text = " | ".join(
                            (cell or "").strip().replace("\n", " ") for cell in row
                        )
                        rows.append(cell_text)
                    table_str = "\n".join(rows)
                    if table_str.strip():
                        yield ParsedBlock(
                            content=table_str,
                            metadata={
                                "page_num": page_num,
                                "source_type": "pdf",
                                "is_table": True,
                                "table_index": table_idx,
                            },
                        )

    def _parse_docx(self, path: Path) -> Generator[ParsedBlock, None, None]:
        """Word 文档解析：段落 + 表格

        DOCX 是 ZIP：上传体积上限拦不住「重复零字节」的解压炸弹，所以先读
        ZIP 条目声明的 file_size 总和，超过 MAX_DOCX_UNCOMPRESSED_MB 或非法
        ZIP 一律在调用 python-docx 之前拒绝。
        """
        self._check_docx_archive(path)
        from docx import Document

        doc = Document(str(path))

        # 段落
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                style_name = para.style.name if para.style else ""
                yield ParsedBlock(
                    content=text,
                    metadata={
                        "source_type": "docx",
                        "style": style_name,
                        "is_heading": "Heading" in style_name or "Title" in style_name,
                    },
                )

        # 表格
        for table_idx, table in enumerate(doc.tables):
            rows = []
            for row in table.rows:
                cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
                rows.append(" | ".join(cells))
            table_str = "\n".join(rows)
            if table_str.strip():
                yield ParsedBlock(
                    content=table_str,
                    metadata={"source_type": "docx", "is_table": True, "table_index": table_idx},
                )

    @staticmethod
    def _check_docx_archive(path: Path) -> None:
        """在调用 python-docx 之前检查 ZIP 结构与解压体积。"""
        max_mb = settings.max_docx_uncompressed_mb
        max_bytes = max_mb * 1024 * 1024
        try:
            with zipfile.ZipFile(path) as archive:
                total = sum(info.file_size for info in archive.infolist())
        except zipfile.BadZipFile as exc:
            raise DocumentParseError(
                f"DOCX 文件损坏（不是合法 ZIP）：{exc}"
            ) from exc
        except OSError as exc:
            raise DocumentParseError(f"DOCX 文件无法读取：{exc}") from exc

        if total > max_bytes:
            raise DocumentLimitError(
                f"DOCX 解压后 {total} 字节，超过上限 {max_mb}MB"
                f"（MAX_DOCX_UNCOMPRESSED_MB={max_mb}）"
            )

    def _parse_markdown(self, path: Path) -> Generator[ParsedBlock, None, None]:
        """Markdown 解析：按空行分块，保留标题层级"""
        content = _decode_text(path)
        blocks = content.split("\n\n")

        for block in blocks:
            text = block.strip()
            if not text:
                continue
            lines = text.split("\n")
            first_line = lines[0] if lines else ""
            is_heading = first_line.startswith("#")
            yield ParsedBlock(
                content=text,
                metadata={
                    "source_type": "markdown",
                    "is_heading": is_heading,
                    "heading_level": first_line.count("#") if is_heading else 0,
                },
            )

    def _parse_html(self, path: Path) -> Generator[ParsedBlock, None, None]:
        """HTML 解析：提取正文内容，去掉标签噪声"""
        from bs4 import BeautifulSoup

        html_content = _decode_text(path)
        soup = BeautifulSoup(html_content, "lxml")

        # 去掉 script/style
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        for block in text.split("\n\n"):
            block = block.strip()
            if block and len(block) > 10:  # 过滤太短的碎片
                yield ParsedBlock(content=block, metadata={"source_type": "html"})

    def _parse_text(self, path: Path) -> Generator[ParsedBlock, None, None]:
        """纯文本解析：按段落分块"""
        content = _decode_text(path)
        for block in content.split("\n\n"):
            block = block.strip()
            if block:
                yield ParsedBlock(content=block, metadata={"source_type": "text"})


# 全局单例
parser = DocumentParser()
