"""文档批量上传测试：部分失败隔离"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestBatchUpload:
    """批量上传接口单元测试"""

    @pytest.mark.asyncio
    async def test_upload_batch_partial_failure(self):
        from app.api import documents as dmod
        from app.api.documents import upload_batch

        f1 = MagicMock()
        f1.filename = "a.txt"
        f2 = MagicMock()
        f2.filename = "b.txt"

        async def fake_ingest_single(file, db):
            if file is f1:
                return {"id": 1, "filename": "a.txt", "file_type": "txt",
                        "status": "ready", "total_chunks": 3}
            raise RuntimeError("boom")

        db = MagicMock()
        db.rollback = AsyncMock()

        with patch.object(dmod, "_ingest_single", side_effect=fake_ingest_single):
            resp = await upload_batch([f1, f2], db)

        assert resp["total"] == 2
        assert resp["succeeded"] == 1
        assert resp["failed"] == 1
        assert resp["results"][0]["status"] == "ready"
        assert resp["results"][1]["status"] == "failed"
        assert "boom" in resp["results"][1]["error"]
        db.rollback.assert_awaited_once()  # 失败文件回滚，不影响其他


class TestValidateUpload:
    """F06：扩展名白名单之外，还要挡旧版 .doc 与伪造文件头。"""

    @pytest.fixture(autouse=True)
    def _settings(self, monkeypatch):
        from app.config import settings

        monkeypatch.setattr(
            settings,
            "allowed_extensions",
            ".pdf,.docx,.md,.markdown,.txt,.html,.htm",
        )
        monkeypatch.setattr(settings, "max_upload_size_mb", 1)

    def test_legacy_doc_rejected_even_if_whitelisted(self, monkeypatch):
        from app.api.documents import _validate_upload
        from app.config import settings

        monkeypatch.setattr(
            settings,
            "allowed_extensions",
            ".pdf,.doc,.docx,.md,.markdown,.txt,.html,.htm",
        )
        error, ok = _validate_upload("旧文档.doc", b"\xd0\xcf\x11\xe0")
        assert ok is False
        assert "另存为 .docx" in error

    def test_pdf_magic_header_enforced(self):
        from app.api.documents import _validate_upload

        error, ok = _validate_upload("fake.pdf", b"not a pdf")
        assert ok is False and "%PDF-" in error

        error, ok = _validate_upload("real.pdf", b"%PDF-1.7\n...")
        assert ok is True and error == ""

    def test_docx_magic_header_enforced(self):
        from app.api.documents import _validate_upload

        error, ok = _validate_upload("fake.docx", b"plain text")
        assert ok is False and "ZIP" in error

        error, ok = _validate_upload("real.docx", b"PK\x03\x04rest")
        assert ok is True and error == ""

    def test_plain_text_formats_skip_magic_check(self):
        from app.api.documents import _validate_upload

        for name in ("a.md", "a.markdown", "a.txt", "a.html", "a.htm"):
            error, ok = _validate_upload(name, b"plain content")
            assert ok is True, (name, error)

    def test_unknown_extension_rejected(self):
        from app.api.documents import _validate_upload

        error, ok = _validate_upload("x.xyz", b"data")
        assert ok is False
        assert "不支持的文件类型" in error

    def test_oversize_rejected(self):
        from app.api.documents import _validate_upload

        error, ok = _validate_upload("big.txt", b"x" * (1024 * 1024 + 1))
        assert ok is False
        assert "1MB" in error


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
