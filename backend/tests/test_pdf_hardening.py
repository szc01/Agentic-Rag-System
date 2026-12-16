"""F17：Chrome 路径解析、headless 隔离参数、临时资源清理、Markdown→HTML 白名单净化"""
import os
import subprocess
import tempfile

import pytest
from unittest.mock import MagicMock, patch

from app.api import report as rmod


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _mkdir_chrome_file():
    """建一个真实存在的假 Chrome 可执行文件，返回 (fd 已关闭的路径)。"""
    fd, path = tempfile.mkstemp()
    os.close(fd)
    return path


def _fake_pdf_run(pdf_bytes: bytes = b"%PDF-1.4 fake pdf content"):
    """伪造 Chrome：记录 argv 与临时目录状态，写出 PDF。"""
    calls: dict = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = list(cmd)
        calls["kwargs"] = kwargs
        pdf_path = next(a for a in cmd if a.startswith("--print-to-pdf=")).split("=", 1)[1]
        profile_dir = next(a for a in cmd if a.startswith("--user-data-dir=")).split("=", 1)[1]
        calls["pdf_path"] = pdf_path
        calls["profile_dir"] = profile_dir
        calls["workdir"] = os.path.dirname(pdf_path)
        calls["workdir_existed"] = os.path.isdir(calls["workdir"])
        calls["profile_existed"] = os.path.isdir(profile_dir)
        calls["html_existed"] = os.path.isfile(os.path.join(calls["workdir"], "report.html"))
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)
        return MagicMock(returncode=0, stderr=b"")

    return fake_run, calls


def _capture_failing_run(exc=None, returncode: int = 0, stderr: bytes = b""):
    """伪造失败调用，同时记录临时目录路径。"""
    calls: dict = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = list(cmd)
        calls["workdir"] = os.path.dirname(
            next(a for a in cmd if a.startswith("--print-to-pdf=")).split("=", 1)[1]
        )
        if exc is not None:
            raise exc
        return MagicMock(returncode=returncode, stderr=stderr)

    return fake_run, calls


class TestResolveChromePath:
    def test_explicit_existing_path_is_used(self, tmp_path):
        exe = tmp_path / "chrome.exe"
        exe.write_text("", encoding="utf-8")
        with patch.object(rmod.settings, "chrome_path", str(exe)):
            assert rmod._resolve_chrome_path() == str(exe)

    def test_explicit_missing_path_raises_with_config_value(self, tmp_path):
        missing = tmp_path / "no-such-chrome"
        with patch.object(rmod.settings, "chrome_path", str(missing)):
            with pytest.raises(RuntimeError) as exc:
                rmod._resolve_chrome_path()
        message = str(exc.value)
        assert str(missing) in message
        assert "CHROME_PATH" in message

    def test_blank_falls_back_to_which(self, tmp_path):
        exe = tmp_path / "chromium"
        exe.write_text("", encoding="utf-8")

        def fake_which(name):
            return str(exe) if name == "chromium" else None

        with patch.object(rmod.settings, "chrome_path", ""), \
             patch.object(rmod.shutil, "which", side_effect=fake_which), \
             patch.object(rmod, "_platform_chrome_candidates", return_value=[]):
            assert rmod._resolve_chrome_path() == str(exe)

    def test_blank_falls_back_to_platform_candidates(self, tmp_path):
        exe = tmp_path / "chrome.exe"
        exe.write_text("", encoding="utf-8")
        missing = str(tmp_path / "missing.exe")
        with patch.object(rmod.settings, "chrome_path", "   "), \
             patch.object(rmod.shutil, "which", return_value=None), \
             patch.object(
                 rmod, "_platform_chrome_candidates", return_value=[missing, str(exe)]
             ):
            assert rmod._resolve_chrome_path() == str(exe)

    def test_not_found_raises_clear_error(self):
        with patch.object(rmod.settings, "chrome_path", ""), \
             patch.object(rmod.shutil, "which", return_value=None), \
             patch.object(rmod, "_platform_chrome_candidates", return_value=[]):
            with pytest.raises(RuntimeError) as exc:
                rmod._resolve_chrome_path()
        message = str(exc.value)
        assert "Chrome/Chromium" in message
        assert "CHROME_PATH" in message

    def test_platform_candidates_cover_common_names(self):
        names = {os.path.basename(p) for p in rmod._platform_chrome_candidates()}
        assert names, "平台候选路径不能为空"
        if os.name == "nt":
            assert "chrome.exe" in names or "msedge.exe" in names


class TestNoPersonalPath:
    def test_chrome_path_default_is_blank(self):
        default = rmod.settings.__class__.model_fields["chrome_path"].default
        assert default == ""

    def test_env_example_chrome_path_is_blank(self):
        with open(os.path.join(REPO_ROOT, ".env.example"), encoding="utf-8") as f:
            lines = [line.strip() for line in f]
        chrome_lines = [line for line in lines if line.startswith("CHROME_PATH=")]
        assert chrome_lines == ["CHROME_PATH="]

    def test_runtime_sources_have_no_personal_path(self):
        """运行路径（后端代码 + 配置 + 交付脚本）不得残留个人用户名路径。"""
        marker = "278" + "09"  # 拆开写，避免本测试文件自身命中
        targets = [
            os.path.join(REPO_ROOT, ".env.example"),
            os.path.join(REPO_ROOT, "README.md"),
            os.path.join(REPO_ROOT, "Dockerfile"),
            os.path.join(REPO_ROOT, "docker-compose.yml"),
            os.path.join(REPO_ROOT, "scripts", "verify_review_fixes.py"),
        ]
        app_dir = os.path.join(REPO_ROOT, "backend", "app")
        for dirpath, dirnames, filenames in os.walk(app_dir):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            targets.extend(
                os.path.join(dirpath, name) for name in filenames if name.endswith(".py")
            )
        offenders = []
        for path in targets:
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8", errors="ignore") as f:
                if marker in f.read():
                    offenders.append(os.path.relpath(path, REPO_ROOT))
        assert offenders == [], f"运行路径中仍有个人用户名路径：{offenders}"


class TestChromeCommandAndCleanup:
    def test_command_has_isolation_flags_and_real_temp_profile(self):
        fake_run, calls = _fake_pdf_run()
        chrome = _mkdir_chrome_file()
        try:
            with patch.object(rmod.settings, "chrome_path", chrome), \
                 patch.object(rmod.subprocess, "run", side_effect=fake_run):
                pdf = rmod._md_to_pdf_sync("# 标题\n正文")
        finally:
            os.remove(chrome)

        cmd = calls["cmd"]
        assert cmd[0] == chrome
        assert "--headless=new" in cmd
        assert "--no-sandbox" in cmd
        assert "--disable-dev-shm-usage" in cmd
        user_data = [a for a in cmd if a.startswith("--user-data-dir=")][0]
        assert "rag-chrome-" in user_data
        assert calls["profile_existed"] is True
        assert calls["workdir_existed"] is True
        assert calls["html_existed"] is True
        assert calls["kwargs"]["timeout"] == 60
        assert pdf.startswith(b"%PDF-")
        assert not os.path.exists(calls["workdir"]), "成功后必须清理临时目录"

    def test_temp_dir_cleaned_on_non_zero_exit(self):
        fake_run, calls = _capture_failing_run(returncode=2, stderr=b"crash")
        chrome = _mkdir_chrome_file()
        try:
            with patch.object(rmod.settings, "chrome_path", chrome), \
                 patch.object(rmod.subprocess, "run", side_effect=fake_run):
                with pytest.raises(RuntimeError) as exc:
                    rmod._md_to_pdf_sync("# 标题")
        finally:
            os.remove(chrome)
        assert "Chrome 退出码 2" in str(exc.value)
        assert not os.path.exists(calls["workdir"]), "非零退出也必须清理临时目录"

    def test_temp_dir_cleaned_on_timeout(self):
        exc_timeout = subprocess.TimeoutExpired(cmd=["chrome"], timeout=60)
        fake_run, calls = _capture_failing_run(exc=exc_timeout)
        chrome = _mkdir_chrome_file()
        try:
            with patch.object(rmod.settings, "chrome_path", chrome), \
                 patch.object(rmod.subprocess, "run", side_effect=fake_run):
                with pytest.raises(subprocess.TimeoutExpired):
                    rmod._md_to_pdf_sync("# 标题")
        finally:
            os.remove(chrome)
        assert not os.path.exists(calls["workdir"]), "超时也必须清理临时目录"

    def test_temp_dir_cleaned_when_output_is_not_pdf(self):
        fake_run, calls = _fake_pdf_run(pdf_bytes=b"<html>not a pdf</html>")
        chrome = _mkdir_chrome_file()
        try:
            with patch.object(rmod.settings, "chrome_path", chrome), \
                 patch.object(rmod.subprocess, "run", side_effect=fake_run):
                with pytest.raises(RuntimeError) as exc:
                    rmod._md_to_pdf_sync("# 标题")
        finally:
            os.remove(chrome)
        assert "不是合法 PDF" in str(exc.value)
        assert not os.path.exists(calls["workdir"]), "输出非 PDF 也必须清理临时目录"

    def test_missing_chrome_fails_before_creating_temp_dir(self, tmp_path):
        missing = tmp_path / "nope"
        with patch.object(rmod.settings, "chrome_path", str(missing)), \
             patch.object(rmod.subprocess, "run") as run_mock:
            with pytest.raises(RuntimeError):
                rmod._md_to_pdf_sync("# 标题")
        run_mock.assert_not_called()


class TestHtmlSanitization:
    def test_script_and_style_stripped_with_content(self):
        out = rmod._sanitize_html_fragment(
            "<script>alert(1)</script><style>body{display:none}</style><p>正文</p>"
        )
        assert "alert(1)" not in out
        assert "display:none" not in out
        assert "<script" not in out
        assert "<style" not in out
        assert out == "<p>正文</p>"

    def test_event_handler_attributes_removed(self):
        out = rmod._sanitize_html_fragment('<img src="a.png" onerror="alert(1)">')
        assert "onerror" not in out
        assert "alert(1)" not in out
        assert 'src="a.png"' in out

    @pytest.mark.parametrize(
        "href",
        [
            "javascript:alert(1)",
            "JaVaScRiPt:alert(1)",
            "java\tscript:alert(1)",
            "vbscript:msgbox(1)",
            "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==",
            "file:///etc/passwd",
        ],
    )
    def test_dangerous_url_schemes_rejected(self, href):
        out = rmod._sanitize_html_fragment(f'<a href="{href}">x</a>')
        assert "href" not in out, out
        assert out == "<a>x</a>"

    def test_data_uri_image_src_rejected(self):
        out = rmod._sanitize_html_fragment('<img src="data:image/svg+xml;base64,AAAA">')
        assert "src=" not in out
        assert "<img" in out

    def test_iframe_dropped_with_content(self):
        out = rmod._sanitize_html_fragment(
            '<iframe src="https://evil.example" srcdoc="<script>alert(1)</script>">'
            "</iframe>after"
        )
        assert "iframe" not in out
        assert "alert" not in out
        assert "srcdoc" not in out
        assert out.endswith("after")

    @pytest.mark.parametrize(
        "tag",
        ["form", "input", "button", "textarea", "select", "object", "embed", "svg", "math",
         "style", "link", "meta", "base", "template", "noscript"],
    )
    def test_dangerous_containers_dropped(self, tag):
        out = rmod._sanitize_html_fragment(f'<{tag} onload="x()">payload</{tag}>ok')
        assert tag not in out.lower(), out
        assert "payload" not in out, out
        assert "ok" in out

    def test_srcdoc_attribute_blocked_anywhere(self):
        out = rmod._sanitize_html_fragment('<div srcdoc="<script>x</script>">y</div>')
        assert "srcdoc" not in out
        assert out == "<div>y</div>"

    def test_safe_links_kept(self):
        out = rmod._sanitize_html_fragment(
            '<a href="mailto:a@b.com">m</a><a href="#sec">s</a>'
            '<a href="/rel/path">r</a><a href="https://example.com/x?y=1">h</a>'
        )
        assert 'href="mailto:a@b.com"' in out
        assert 'href="#sec"' in out
        assert 'href="/rel/path"' in out
        assert 'href="https://example.com/x?y=1"' in out

    def test_text_angle_brackets_escaped(self):
        out = rmod._sanitize_html_fragment("<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>")
        assert "<script>" not in out
        assert "&lt;script&gt;" in out

    def test_nested_tag_trick_does_not_emit_script(self):
        out = rmod._sanitize_html_fragment("<scr<script>ipt>alert(1)</script>")
        assert "<script" not in out

    def test_normal_markdown_structure_preserved(self):
        md = (
            "# 一级标题\n\n## 二级标题\n\n段落 **加粗** *斜体* `inline`\n\n"
            "- 列表一\n- 列表二\n\n1. 有序一\n\n> 引用一段\n\n---\n\n"
            "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
            "```python\nprint(1)\n```\n\n[链接](https://example.com/a?b=1)\n"
        )
        html = rmod._markdown_to_html(md)
        for fragment in (
            "<h1>", "<h2>", "<strong>", "<em>", "<code", "<ul>", "<li>", "<ol>",
            "<blockquote>", "<hr", "<table>", "<th", "<td>", "<pre>",
            'href="https://example.com/a?b=1"',
        ):
            assert fragment in html, fragment
        assert "一级标题" in html
        assert ">print<" in html or "print" in html

    def test_markdown_to_html_sanitizes_raw_html_in_body(self):
        html = rmod._markdown_to_html(
            '<script>alert(1)</script>\n\n'
            '<img src=x onerror="alert(2)">\n\n'
            '<a href="javascript:alert(3)">点我</a>\n\n正常段落'
        )
        assert "alert(1)" not in html
        assert "onerror" not in html
        assert "alert(2)" not in html
        assert "javascript:" not in html
        assert "alert(3)" not in html
        assert "点我" in html
        assert "正常段落" in html
        # 本模块自带的样式必须保留（净化只作用于正文片段）
        assert "Microsoft YaHei" in html


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
