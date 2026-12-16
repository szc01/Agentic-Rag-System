"""调研报告 API：生成 / 列表 / 下载"""
import asyncio
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from html import escape as _escape_html
from html.parser import HTMLParser

import markdown as md_lib
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel, Field

from app.config import settings
from app.access import AccessScope, coerce_scope, get_access_scope
from app.database import get_db, AsyncSessionLocal
from app.models.report import Report
from app.rate_limit import (
    RateLimitExceeded,
    enforce_llm_quota,
    enforce_rate_limit,
    report_generate_limiter,
    rest_rate_limit_key,
)
from app.retrieval_filters import RetrievalFilters, coerce_filters
from app.usage import track_usage
from app.utils.time import utc_now_naive

logger = logging.getLogger(__name__)

router = APIRouter()

# ── PDF 导出（markdown → HTML → Chrome headless → PDF）──────────────

_PDF_CSS = """
body {
  font-family: "Microsoft YaHei", "PingFang SC", "SimSun", sans-serif;
  color: #1f2328;
  line-height: 1.7;
  font-size: 14px;
  max-width: 820px;
  margin: 40px auto;
  padding: 0 24px;
}
h1, h2, h3, h4 { color: #0f1419; line-height: 1.3; }
h1 { font-size: 24px; border-bottom: 2px solid #e1e4e8; padding-bottom: 8px; }
h2 { font-size: 20px; border-bottom: 1px solid #e1e4e8; padding-bottom: 6px; margin-top: 28px; }
h3 { font-size: 16px; margin-top: 20px; }
code {
  font-family: Consolas, "Courier New", monospace;
  background: #f6f8fa;
  padding: 2px 5px;
  border-radius: 4px;
  font-size: 13px;
}
pre {
  background: #f6f8fa;
  border: 1px solid #e1e4e8;
  border-radius: 6px;
  padding: 12px;
  overflow-x: auto;
}
pre code { background: transparent; padding: 0; }
blockquote {
  margin: 12px 0;
  padding: 4px 16px;
  border-left: 4px solid #d0d7de;
  color: #57606a;
  background: #f6f8fa;
}
table { border-collapse: collapse; width: 100%; margin: 16px 0; }
th, td { border: 1px solid #d0d7de; padding: 6px 12px; text-align: left; }
th { background: #f6f8fa; font-weight: 600; }
a { color: #0969da; text-decoration: none; }
"""


# ── HTML 白名单净化（报告正文来自 LLM，不能直接交给浏览器）───────────
#
# 只保留 Markdown 渲染会产出的结构标签；危险元素连同其内容一起丢弃，
# 属性按白名单过滤，URL 只允许 http/https/mailto/# 与相对路径。
# 用 HTMLParser 解析而不是正则替换标签，避免 <scr<script>ipt> 之类的绕过。

_ALLOWED_TAGS = frozenset({
    "a", "abbr", "b", "blockquote", "br", "caption", "code", "dd", "del", "div", "dl",
    "dt", "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img", "ins", "kbd", "li",
    "ol", "p", "pre", "s", "samp", "small", "span", "strong", "sub", "sup", "table",
    "tbody", "td", "tfoot", "th", "thead", "tr", "tt", "u", "ul", "var",
})

# 连同内容一起丢弃（markdown 不会产出这些标签）
_DROP_WITH_CONTENT = frozenset({
    "applet", "base", "button", "embed", "form", "frame", "frameset", "iframe", "input",
    "link", "math", "meta", "noscript", "object", "script", "select", "style", "svg",
    "template", "textarea",
})

_COMMON_ATTRS = frozenset({"class", "id", "title", "align", "colspan", "rowspan"})
_TAG_ATTRS = {
    "a": frozenset({"href", "name"}),
    "img": frozenset({"src", "alt", "width", "height"}),
}
# 即使出现在白名单标签上也一律删除的属性
_BLOCKED_ATTRS = frozenset({
    "srcdoc", "srcset", "formaction", "action", "background", "poster", "dynsrc",
    "lowsrc", "ping", "style",
})
_SAFE_URL_SCHEMES = frozenset({"http", "https", "mailto"})
_URL_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):")


def _is_safe_url(value) -> bool:
    """URL 属性白名单：http/https/mailto/#fragment/相对路径，其余一律拒绝。"""
    raw = "" if value is None else str(value)
    # 去掉不可打印字符与所有空白，防 "java\tscript:" / "java script:" 绕过
    cleaned = "".join(ch for ch in raw if ch.isprintable())
    probe = "".join(cleaned.split())
    if not probe:
        return False
    if probe.startswith("#"):
        return True
    match = _URL_SCHEME_RE.match(probe)
    if match is None:
        # 相对路径，或协议相对 URL（//host/path，浏览器按当前协议处理）
        return True
    return match.group(1).lower() in _SAFE_URL_SCHEMES


def _filter_attrs(tag: str, attrs) -> list[tuple[str, str]]:
    allowed = _COMMON_ATTRS | _TAG_ATTRS.get(tag, frozenset())
    kept: list[tuple[str, str]] = []
    for name, value in attrs:
        lname = (name or "").lower()
        if not lname or lname.startswith("on") or lname in _BLOCKED_ATTRS:
            continue
        if lname not in allowed:
            continue
        if lname in {"href", "src"} and not _is_safe_url(value):
            continue
        kept.append((lname, "" if value is None else str(value)))
    return kept


class _Sanitizer(HTMLParser):
    """白名单 HTML 重建器：不在白名单的标签被剥掉，危险元素整块丢弃。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self._drop_stack: list[str] = []

    @property
    def suppressed(self) -> bool:
        return bool(self._drop_stack)

    def _render(self, tag: str, attrs, closing: bool = False) -> str:
        rendered = "".join(
            f' {name}="{_escape_html(value, quote=True)}"'
            for name, value in _filter_attrs(tag, attrs)
        )
        return f"<{tag}{rendered}>" if not closing else f"</{tag}>"

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in _DROP_WITH_CONTENT:
            self._drop_stack.append(tag)
            return
        if self.suppressed or tag not in _ALLOWED_TAGS:
            return
        self.parts.append(self._render(tag, attrs))

    def handle_startendtag(self, tag, attrs):
        tag = tag.lower()
        if tag in _DROP_WITH_CONTENT or self.suppressed or tag not in _ALLOWED_TAGS:
            return
        self.parts.append(self._render(tag, attrs))

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in _DROP_WITH_CONTENT:
            if tag in self._drop_stack:
                while self._drop_stack and self._drop_stack.pop() != tag:
                    pass
            return
        if self.suppressed or tag not in _ALLOWED_TAGS:
            return
        self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        if not self.suppressed:
            self.parts.append(_escape_html(data, quote=False))

    def handle_entityref(self, name):
        if not self.suppressed:
            self.parts.append(f"&{name};")

    def handle_charref(self, name):
        if not self.suppressed:
            self.parts.append(f"&#{name};")


def _sanitize_html_fragment(raw: str) -> str:
    """对渲染出的 HTML 片段做白名单净化，返回可安全内联的片段。"""
    parser = _Sanitizer()
    parser.feed(raw or "")
    parser.close()
    return "".join(parser.parts)


def _markdown_to_html(md: str) -> str:
    """把 Markdown 报告渲染为内联 CSS 的完整 HTML 文档（正文先经白名单净化）。"""
    body = md_lib.markdown(
        md,
        extensions=["tables", "fenced_code", "sane_lists", "nl2br", "codehilite"],
    )
    # 只净化正文片段；下方 <style> 由本模块固定生成，不经过净化器
    body = _sanitize_html_fragment(body)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        f"<style>{_PDF_CSS}</style>\n"
        "</head>\n<body>\n"
        f"{body}\n"
        "</body>\n</html>\n"
    )


_CHROME_EXECUTABLE_NAMES = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
    "msedge",
)


def _platform_chrome_candidates() -> list[str]:
    """平台常见安装位置（PROGRAMFILES / LOCALAPPDATA / Applications / 发行版路径）。"""
    candidates: list[str] = []
    if os.name == "nt":
        roots = [
            os.environ.get("PROGRAMFILES"),
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("LOCALAPPDATA"),
        ]
        relatives = (
            os.path.join("Google", "Chrome", "Application", "chrome.exe"),
            os.path.join("Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join("Chromium", "Application", "chrome.exe"),
        )
        for root in roots:
            if not root:
                continue
            candidates.extend(os.path.join(root, rel) for rel in relatives)
    elif sys.platform == "darwin":
        candidates.extend([
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ])
    else:
        candidates.extend([
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/opt/google/chrome/chrome",
            "/snap/bin/chromium",
            "/usr/bin/microsoft-edge",
        ])
    return candidates


def _resolve_chrome_path() -> str:
    """解析 Chrome/Chromium 可执行文件路径。

    CHROME_PATH 非空时只认该路径（不存在直接报错，不静默换浏览器）；
    留空时按 PATH 命令名 → 平台常见安装位置顺序探测。
    """
    configured = (settings.chrome_path or "").strip()
    if configured:
        if not os.path.isfile(configured):
            raise RuntimeError(
                f"CHROME_PATH 指向的文件不存在：{configured}。"
                "请修正配置，或留空以自动探测系统 Chrome/Chromium/Edge"
            )
        return configured

    for name in _CHROME_EXECUTABLE_NAMES:
        found = shutil.which(name)
        if found and os.path.isfile(found):
            return found

    for candidate in _platform_chrome_candidates():
        if os.path.isfile(candidate):
            return candidate

    raise RuntimeError(
        "未找到 Chrome/Chromium，无法导出 PDF。请设置环境变量 CHROME_PATH"
        "（容器内通常是 /usr/bin/chromium），或安装 Chrome/Chromium 后重试"
    )


def _chrome_pdf_command(
    chrome: str, html_path: str, pdf_path: str, profile_dir: str
) -> list[str]:
    """Chrome headless 打印命令（隔离参数见各条注释）。"""
    return [
        chrome,
        "--headless=new",
        "--disable-gpu",
        # 只渲染本服务自己生成、且已白名单净化的本地 HTML，不接受用户上传 HTML，
        # 因此这里关闭沙箱是可接受的；容器内以 root 运行时没有它 Chrome 直接起不来。
        "--no-sandbox",
        # 容器 /dev/shm 默认 64MB，共享内存不足会让 Chrome 渲染进程崩溃
        "--disable-dev-shm-usage",
        # 每次导出一个独立 profile，避免并发导出共享配置互相污染
        f"--user-data-dir={profile_dir}",
        f"--print-to-pdf={pdf_path}",
        "--no-pdf-header-footer",
        html_path,
    ]


def _md_to_pdf_sync(md: str) -> bytes:
    """同步执行 markdown → PDF（Chrome headless），返回 PDF bytes。"""
    if not md or not md.strip():
        raise ValueError("报告内容为空，无法导出 PDF")

    chrome = _resolve_chrome_path()
    html_doc = _markdown_to_html(md)

    # 单次导出独占一个临时目录：HTML、PDF、Chrome profile 都在里面，finally 一把清干净
    workdir = tempfile.mkdtemp(prefix="rag-chrome-")
    html_path = os.path.join(workdir, "report.html")
    pdf_path = os.path.join(workdir, "report.pdf")
    profile_dir = os.path.join(workdir, "profile")
    try:
        os.makedirs(profile_dir, exist_ok=True)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_doc)

        proc = subprocess.run(
            _chrome_pdf_command(chrome, html_path, pdf_path, profile_dir),
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Chrome 退出码 {proc.returncode}: {stderr}")

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        if not pdf_bytes.startswith(b"%PDF-"):
            raise RuntimeError("Chrome 输出不是合法 PDF（文件头不是 %PDF-）")
        return pdf_bytes
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


async def markdown_to_pdf(md: str) -> bytes:
    """异步包装：把阻塞的 Chrome 渲染丢进线程池。"""
    return await asyncio.to_thread(_md_to_pdf_sync, md)


class ReportGenerateRequest(BaseModel):
    """报告生成请求"""
    topic: str = Field(..., min_length=1, max_length=500, description="调研主题")
    depth: int = Field(default=2, ge=1, le=5, description="检索深度（迭代轮数）")
    format: str = Field(default="markdown", pattern="^(markdown|pdf)$")
    # F29：与搜索接口同一套过滤模型；后台任务显式携带，最终写入 report.stats
    filters: RetrievalFilters | None = Field(
        default=None,
        description="文档/文件类型/分片元数据过滤条件（与租户边界 AND）",
    )


async def _generate_report_task(
    report_id: int,
    scope_data: dict | None = None,
    filters_data: dict | None = None,
) -> None:
    """后台任务：跑 Agentic 报告编排，回写 Report 记录。

    使用独立的数据库会话（请求会话在响应后已关闭），
    失败时把 status 置为 failed 并记录 error。
    """
    from app.graph import run_agentic_report

    async with AsyncSessionLocal() as db:
        report = await db.get(Report, report_id)
        if report is None:
            logger.warning(f"报告后台任务: report {report_id} 不存在")
            return

        # F29：后台任务显式携带过滤条件（不依赖请求对象生命周期）
        try:
            normalized_filters = coerce_filters(filters_data)
            with track_usage() as usage:
                result = await run_agentic_report(
                    report.topic,
                    report.depth,
                    db,
                    access_scope=AccessScope.from_dict(scope_data),
                    filters=normalized_filters,
                )
            usage_data = usage.to_dict()

            report.content = result["answer"]
            report.citations = result["citations"]
            report.stats = {
                "sub_queries": result["trace"]["sub_queries"],
                "chunks_used": result["trace"]["chunks_retrieved"],
                "iterations": result["trace"]["iterations"],
                "confidence": result["confidence_score"],
                "usage": usage_data,
                # F29：记录规范化后的过滤条件，便于复现同一次报告检索范围
                "filters": (
                    normalized_filters.to_state() if normalized_filters else None
                ),
            }
            report.status = "ready"
            report.completed_at = utc_now_naive()
            await db.commit()
            logger.info(f"报告 {report_id} 生成完成: "
                        f"chunks={report.stats['chunks_used']}, "
                        f"citations={len(report.citations)}")
            try:
                from app.metrics import LLM_COST_CNY, LLM_TOKENS

                LLM_TOKENS.labels("prompt", "report").inc(
                    int(usage_data["prompt_tokens"])
                )
                LLM_TOKENS.labels("completion", "report").inc(
                    int(usage_data["completion_tokens"])
                )
                LLM_COST_CNY.labels("report").inc(
                    float(usage_data["estimated_cost_cny"])
                )
            except Exception:
                pass
        except Exception as e:
            logger.exception(f"报告 {report_id} 生成失败")
            report.status = "failed"
            report.error = f"{type(e).__name__}: {e}"
            report.completed_at = utc_now_naive()
            await db.commit()


@router.post("/generate")
async def generate_report(
    request: ReportGenerateRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """
    给定主题，自动执行多步 Agentic 检索并生成带引用的结构化调研报告。

    流程：
    1. 创建报告记录（status=generating），立即返回 report_id
    2. BackgroundTasks 后台执行 Agentic 编排（planner→retrieval→critic→synthesizer）
    3. Synthesizer 报告模式按「背景/现状/技术方案/案例/趋势」输出 Markdown
    4. 前端轮询 GET /reports 直到 status=ready
    """
    # F32：报告生成同样消耗 LLM；在创建报告/进入后台任务前完成限流与配额检查
    identity = rest_rate_limit_key(http_request, scope)
    try:
        enforce_rate_limit(report_generate_limiter, identity, "报告生成请求过于频繁")
        enforce_llm_quota(identity, "报告生成")
    except RateLimitExceeded as exc:
        raise exc.to_http_exception() from exc

    report = Report(
        topic=request.topic,
        depth=request.depth,
        status="generating",
        tenant_id=scope.tenant_id,
        owner_id=scope.owner_id,
        # 创建时就落过滤条件：即使后台生成失败，也能看出这次报告限定的检索范围
        stats={"filters": request.filters.to_state() if request.filters else None},
    )
    db.add(report)
    await db.commit()
    await db.refresh(report)

    background_tasks.add_task(
        _generate_report_task,
        report.id,
        scope.to_dict(),
        request.filters.to_state() if request.filters else None,
    )

    return {
        "report_id": report.id,
        "status": report.status,
        "topic": report.topic,
        "message": "报告已进入后台生成，轮询 GET /reports 直到 status=ready 后即可下载",
    }


@router.get("")
async def list_reports(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: str | None = Query(default=None, description="按状态筛选"),
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """分页获取历史报告列表（含置信度摘要）"""
    query = select(Report).where(*scope.conditions(Report))
    if status:
        query = query.where(Report.status == status)

    count_query = select(func.count()).select_from(query.subquery())
    total = (await db.execute(count_query)).scalar() or 0

    query = query.order_by(Report.created_at.desc()).offset(
        (page - 1) * page_size
    ).limit(page_size)
    result = await db.execute(query)
    reports = result.scalars().all()

    items = []
    for r in reports:
        stats = r.stats or {}
        items.append({
            "id": r.id,
            "topic": r.topic,
            "status": r.status,
            "depth": r.depth,
            "confidence": stats.get("confidence"),
            "sub_queries": len(stats.get("sub_queries", [])),
            "chunks_used": stats.get("chunks_used", 0),
            "created_at": r.created_at.isoformat() if r.created_at else None,
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        })

    return {"total": total, "page": page, "page_size": page_size, "items": items}


@router.get("/{report_id}/download")
async def download_report(
    report_id: int,
    fmt: str = Query(default="markdown", pattern="^(markdown|pdf)$"),
    db: AsyncSession = Depends(get_db),
    scope: AccessScope = Depends(get_access_scope),
):
    """下载报告（markdown 直接返回全文；pdf 用 Chrome headless 渲染导出）"""
    scope = coerce_scope(scope)
    report = (
        await db.execute(
            select(Report).where(Report.id == report_id, *scope.conditions(Report))
        )
    ).scalar_one_or_none()
    if report is None:
        raise HTTPException(status_code=404, detail=f"报告 {report_id} 不存在")

    if fmt == "pdf":
        if report.status != "ready":
            raise HTTPException(
                status_code=409,
                detail=f"报告尚未生成完成（当前 status={report.status}）",
            )
        try:
            pdf_bytes = await markdown_to_pdf(report.content)
        except Exception as e:
            logger.exception("报告 PDF 导出失败")
            raise HTTPException(
                status_code=500,
                detail=f"PDF 生成失败：{type(e).__name__}: {e}",
            ) from e

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="report_{report_id}.pdf"'
            },
        )

    if report.status != "ready":
        raise HTTPException(
            status_code=409,
            detail=f"报告尚未生成完成（当前 status={report.status}）",
        )

    filename = f"report_{report_id}.md"
    return Response(
        content=report.content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
