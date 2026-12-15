"""F23：解析失败显式化与解析边界。

修复前的问题：
  1. 解析出 0 个 chunks 时文档被置为 ready + total_chunks=0 —— 扫描版 PDF
     静默「成功」，上层看到成功却检索不到任何内容；
  2. md/html/txt 全部 read_text(encoding="utf-8")，GBK/GB18030 文件直接抛
     UnicodeDecodeError（用户只看到 500 / 无意义堆栈）；
  3. PDF 无页数上限、DOCX 是 ZIP 但只有 50MB 上传上限，拦不住解压炸弹；
  4. ingestion_jobs 对所有异常统一重试 3 次，确定性的解析失败也空转重试。

本文件覆盖：GBK 解码、二进制乱码、空解析置 error、PDF 页数上限、
DOCX 解压体积上限（在 python-docx 之前）、job 的可重试/不可重试分类；
R7-2 追加：第三方解析器异常（损坏 PDF、合法 ZIP 但不是 DOCX）统一归入
DocumentParseError，且子类不被二次包装。"""
import zipfile
from types import SimpleNamespace

import pytest

from app.config import settings
from app.services.parser import (
    DocumentLimitError,
    DocumentParseError,
    DocumentParser,
    EmptyDocumentError,
)


# ── 1. 文本编码 ───────────────────────────────────────────


class TestTextDecoding:
    def test_gbk_txt_is_decoded(self, tmp_path):
        p = tmp_path / "gbk.txt"
        p.write_bytes("第一段中文内容\n\n第二段中文内容".encode("gbk"))

        blocks = list(DocumentParser().parse(str(p)))

        assert len(blocks) == 2
        assert "第一段中文内容" in blocks[0].content

    def test_gbk_markdown_is_decoded(self, tmp_path):
        p = tmp_path / "gbk.md"
        p.write_bytes("# 中文标题\n\n中文正文段落".encode("gbk"))

        blocks = list(DocumentParser().parse(str(p)))

        assert blocks
        assert any("中文标题" in b.content for b in blocks)

    def test_gbk_html_is_decoded(self, tmp_path):
        p = tmp_path / "gbk.html"
        p.write_bytes(
            "<html><body><p>中文正文段落内容足够长，不会被过滤掉</p></body></html>".encode("gbk")
        )

        blocks = list(DocumentParser().parse(str(p)))

        assert blocks
        assert any("中文正文段落" in b.content for b in blocks)

    def test_binary_garbage_raises_encoding_error(self, tmp_path):
        p = tmp_path / "garbage.txt"
        p.write_bytes(b"\x00\x01\x02\x03\xff\xfe\xfd" * 100)

        with pytest.raises(DocumentParseError) as exc:
            list(DocumentParser().parse(str(p)))

        message = str(exc.value)
        assert "UTF-8" in message and "GB18030" in message

    def test_utf16_with_bom_is_decoded(self, tmp_path):
        p = tmp_path / "utf16.txt"
        p.write_bytes("中文内容一\n\n中文内容二".encode("utf-16"))

        blocks = list(DocumentParser().parse(str(p)))

        assert len(blocks) == 2
        assert "中文内容一" in blocks[0].content

    def test_crlf_is_normalized_like_read_text(self, tmp_path):
        """回归：Windows CRLF 文件必须像 Path.read_text 一样归一换行。

        否则 split("\\n\\n") 匹配不到 "\\r\\n\\r\\n"，整篇会缩成一个块。
        """
        p = tmp_path / "crlf.md"
        p.write_bytes("# 标题\r\n\r\n正文段落1\r\n\r\n## 子标题\r\n\r\n正文段落2".encode("utf-8"))

        blocks = list(DocumentParser().parse(str(p)))

        assert len(blocks) >= 3
        assert all("\r" not in b.content for b in blocks)


# ── 2. 空解析 → error（绝不 ready）─────────────────────────


class _EmptyParser:
    def parse(self, _path):
        return iter([])


class _IngestDb:
    def __init__(self, doc):
        self.doc = doc
        self.commits = 0

    async def get(self, _model, _pk):
        return self.doc

    async def execute(self, _stmt):
        class _Result:
            def all(self):
                return []

        return _Result()

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        return None


class TestEmptyDocument:
    @pytest.mark.asyncio
    async def test_scanned_pdf_is_marked_error_not_ready(self, monkeypatch, tmp_path):
        from app.services import ingestion as ing

        doc = SimpleNamespace(
            id=1,
            filename="scan.pdf",
            file_path=str(tmp_path / "scan.pdf"),
            tenant_id="t",
            owner_id=None,
            status="queued",
            title=None,
            total_chunks=0,
        )
        db = _IngestDb(doc)
        monkeypatch.setattr(ing.ingestion_service, "parser", _EmptyParser())

        with pytest.raises(EmptyDocumentError) as exc:
            await ing.ingestion_service.ingest_document(db, 1)

        assert "OCR" in str(exc.value)
        assert doc.status == "error"
        assert doc.status != "ready"
        assert doc.total_chunks == 0


# ── 3. 解析边界：PDF 页数 / DOCX 解压体积 ──────────────────


class TestParseLimits:
    def test_pdf_page_limit_raises_before_extraction(self, monkeypatch, tmp_path):
        import pdfplumber

        class _FakePdf:
            pages = [object(), object(), object()]

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        monkeypatch.setattr(settings, "max_pdf_pages", 2)
        monkeypatch.setattr(pdfplumber, "open", lambda *_a, **_kw: _FakePdf())
        p = tmp_path / "many.pdf"
        p.write_bytes(b"%PDF-1.4 fake")

        with pytest.raises(DocumentLimitError) as exc:
            list(DocumentParser().parse(str(p)))

        assert "页数" in str(exc.value)
        assert "2" in str(exc.value)

    def test_docx_zip_bomb_is_rejected_before_python_docx(self, monkeypatch, tmp_path):
        import zipfile

        import docx

        p = tmp_path / "bomb.docx"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", b"\x00" * (5 * 1024 * 1024))

        monkeypatch.setattr(settings, "max_docx_uncompressed_mb", 1)

        def _should_not_open(*_a, **_kw):
            raise AssertionError("超限 DOCX 不应进入 python-docx")

        monkeypatch.setattr(docx, "Document", _should_not_open)

        with pytest.raises(DocumentLimitError) as exc:
            list(DocumentParser().parse(str(p)))

        assert "解压后" in str(exc.value)

    def test_invalid_docx_zip_raises_parse_error(self, tmp_path):
        p = tmp_path / "broken.docx"
        p.write_bytes(b"not a zip at all")

        with pytest.raises(DocumentParseError) as exc:
            list(DocumentParser().parse(str(p)))

        assert "ZIP" in str(exc.value)


# ── 3.5 第三方解析器异常归类（R7-2）──────────────────────


class TestThirdPartyFailureIsWrapped:
    """第三方解析器的确定性异常必须在 parse() 边界归入 DocumentParseError。

    否则 job 会把「损坏 PDF」「合法 ZIP 但不是 DOCX」当成临时故障重试 3 次，
    且 job.error 只有底层英文异常。
    """

    def test_valid_zip_without_docx_structure_is_parse_error(self, tmp_path):
        # 合法 ZIP，但缺 [Content_Types].xml / word/document.xml：
        # python-docx 抛 KeyError("There is no item named ...")
        p = tmp_path / "not_a_docx.docx"
        with zipfile.ZipFile(p, "w") as archive:
            archive.writestr("hello.txt", "not a docx at all")

        with pytest.raises(DocumentParseError) as exc:
            list(DocumentParser().parse(str(p)))

        assert type(exc.value) is DocumentParseError
        assert "not_a_docx.docx" in str(exc.value)
        assert exc.value.__cause__ is not None, "必须保留原始 cause 便于排查"

    def test_broken_pdf_is_parse_error(self, tmp_path):
        # 以 %PDF- 开头但结构损坏：pdfplumber/Pdfminer 抛 PdfminerException
        p = tmp_path / "broken.pdf"
        p.write_bytes(b"%PDF-1.4\n1 0 obj\nnot really a pdf\n%%EOF\n")

        with pytest.raises(DocumentParseError) as exc:
            list(DocumentParser().parse(str(p)))

        assert type(exc.value) is DocumentParseError
        assert "broken.pdf" in str(exc.value)

    @pytest.mark.parametrize("error_type", [EmptyDocumentError, DocumentLimitError])
    def test_known_subclasses_are_not_rewrapped(self, tmp_path, monkeypatch, error_type):
        p = tmp_path / "doc.txt"
        p.write_text("任意内容", encoding="utf-8")
        parser = DocumentParser()

        def boom(_path):
            raise error_type("原始子类错误")
            yield  # pragma: no cover

        monkeypatch.setitem(parser._parsers, ".txt", boom)

        with pytest.raises(DocumentParseError) as exc:
            list(parser.parse(str(p)))

        assert type(exc.value) is error_type, (
            "EmptyDocumentError / DocumentLimitError 不能在边界被拍平成 DocumentParseError"
        )


# ── 4. job 重试分类 ────────────────────────────────────────


class _JobSession:
    def __init__(self, job, doc):
        self.job = job
        self.doc = doc
        self.commits = 0
        self.rollbacks = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def get(self, model, _pk):
        from app.models.ingestion_job import IngestionJob

        return self.job if model is IngestionJob else self.doc

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


class TestJobRetryClassification:
    @staticmethod
    def _job(**overrides):
        base = {
            "id": 1,
            "document_id": 1,
            "attempts": 0,
            "max_attempts": 3,
            "status": "queued",
            "error": None,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    @pytest.mark.asyncio
    async def test_parse_error_fails_immediately_without_sleep(self, monkeypatch):
        from app.services import ingestion_jobs as ij

        job = self._job()
        doc = SimpleNamespace(id=1, status="queued")
        session = _JobSession(job, doc)
        sleeps: list[float] = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        async def fake_ingest(_db, _doc_id):
            raise EmptyDocumentError("未解析出任何文本内容（扫描版 PDF 可能需要 OCR）")

        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: session)
        monkeypatch.setattr(
            ij, "ingestion_service", SimpleNamespace(ingest_document=fake_ingest)
        )
        monkeypatch.setattr(ij, "asyncio", SimpleNamespace(sleep=fake_sleep))

        await ij.run_ingestion_job(1)

        assert job.attempts == 1, "解析错误只允许尝试一次"
        assert job.status == "failed"
        assert "EmptyDocumentError" in job.error
        assert "OCR" in job.error
        assert doc.status == "error"
        assert sleeps == [], "确定性解析失败不能 sleep 重试"

    @pytest.mark.asyncio
    async def test_document_limit_error_is_also_non_retryable(self, monkeypatch):
        from app.services import ingestion_jobs as ij

        job = self._job()
        doc = SimpleNamespace(id=1, status="queued")
        session = _JobSession(job, doc)
        calls = {"n": 0}

        async def fake_ingest(_db, _doc_id):
            calls["n"] += 1
            raise DocumentLimitError("PDF 页数 900 超过上限 500")

        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: session)
        monkeypatch.setattr(
            ij, "ingestion_service", SimpleNamespace(ingest_document=fake_ingest)
        )
        monkeypatch.setattr(ij, "asyncio", SimpleNamespace(sleep=lambda *_a: None))

        await ij.run_ingestion_job(1)

        assert calls["n"] == 1
        assert job.status == "failed"

    @pytest.mark.asyncio
    async def test_real_corrupt_document_fails_on_first_attempt(self, monkeypatch, tmp_path):
        """R7-2：损坏 docx 经真实 parser 抛 DocumentParseError，job 只尝试 1 次。"""
        from app.services import ingestion_jobs as ij
        from app.services.parser import DocumentParser

        broken = tmp_path / "broken.docx"
        broken.write_bytes(b"not a zip")

        job = self._job()
        doc = SimpleNamespace(id=1, status="queued")
        session = _JobSession(job, doc)
        calls = {"n": 0}
        sleeps: list[float] = []

        async def fake_ingest(_db, _doc_id):
            calls["n"] += 1
            # 走真实 parser：验证边界归类后的异常能被 job 识别为不可重试
            list(DocumentParser().parse(str(broken)))

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: session)
        monkeypatch.setattr(
            ij, "ingestion_service", SimpleNamespace(ingest_document=fake_ingest)
        )
        monkeypatch.setattr(ij, "asyncio", SimpleNamespace(sleep=fake_sleep))

        await ij.run_ingestion_job(1)

        assert calls["n"] == 1
        assert job.attempts == 1
        assert job.status == "failed"
        assert "DocumentParseError" in job.error
        assert doc.status == "error"
        assert sleeps == [], "确定性解析失败不能 sleep 重试"

    @pytest.mark.asyncio
    async def test_transient_error_still_retries(self, monkeypatch):
        from app.services import ingestion_jobs as ij

        job = self._job()
        doc = SimpleNamespace(id=1, status="queued")
        session = _JobSession(job, doc)
        calls = {"n": 0}
        sleeps: list[float] = []

        async def fake_ingest(_db, _doc_id):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("数据库连接闪断")

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(ij, "AsyncSessionLocal", lambda: session)
        monkeypatch.setattr(
            ij, "ingestion_service", SimpleNamespace(ingest_document=fake_ingest)
        )
        monkeypatch.setattr(ij, "asyncio", SimpleNamespace(sleep=fake_sleep))

        await ij.run_ingestion_job(1)

        assert calls["n"] == 2
        assert job.attempts == 2
        assert job.status == "succeeded"
        assert len(sleeps) == 1, "临时故障仍按退避重试"


# ── 5. 配置与文档同步 ─────────────────────────────────────


class TestConfigSync:
    def test_config_defaults(self):
        from app.config import Settings

        settings_obj = Settings()
        assert settings_obj.max_pdf_pages == 500
        assert settings_obj.max_docx_uncompressed_mb == 200

    def test_env_example_documents_limits(self):
        from pathlib import Path

        env = (Path(__file__).resolve().parents[2] / ".env.example").read_text(
            encoding="utf-8"
        )
        assert "MAX_PDF_PAGES=500" in env
        assert "MAX_DOCX_UNCOMPRESSED_MB=200" in env
