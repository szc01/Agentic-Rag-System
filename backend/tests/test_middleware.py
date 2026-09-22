"""请求耗时中间件测试。

回归覆盖 2026-09-22 代码审查 P1-4：BaseHTTPMiddleware 版本在拿到响应头时就结束
计时，SSE 流式响应只记到 TTFB（实测总耗时 1076ms 只记 4.7ms）。改成纯 ASGI 中间件
后，必须在最后一个响应体帧发出时才计时。
"""
import asyncio
import logging
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse

from app.middleware import RequestTimingMiddleware

STREAM_BODY_DELAY_S = 0.3


def _build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestTimingMiddleware)

    @app.get("/stream")
    async def stream():
        async def gen():
            yield b"data: first\n\n"
            await asyncio.sleep(STREAM_BODY_DELAY_S)  # 模拟 SSE 后续帧的生成耗时
            yield b"data: last\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/plain")
    async def plain():
        return {"ok": True}

    return app


def _last_access_log(caplog) -> tuple[str, float]:
    records = [r for r in caplog.records if r.name == "access"]
    assert records, "access 日志不应为空"
    line = records[-1].getMessage()
    m = re.search(r"\((\d+(?:\.\d+)?) ms\)", line)
    assert m, f"日志缺少耗时字段: {line}"
    return line, float(m.group(1))


def test_plain_response_logs_method_path_status(caplog):
    caplog.set_level(logging.INFO, logger="access")
    client = TestClient(_build_app())
    assert client.get("/plain").status_code == 200

    line, _duration = _last_access_log(caplog)
    assert "GET /plain -> 200" in line


def test_streaming_response_logs_total_duration_not_ttfb(caplog):
    """核心断言：流式响应的日志耗时应覆盖完整响应体，而不是首字节。"""
    caplog.set_level(logging.INFO, logger="access")
    client = TestClient(_build_app())
    assert client.get("/stream").status_code == 200

    line, duration_ms = _last_access_log(caplog)
    assert "GET /stream -> 200" in line
    assert duration_ms >= STREAM_BODY_DELAY_S * 1000 * 0.8, (
        f"耗时 {duration_ms}ms 疑似只记到 TTFB，应 >= {STREAM_BODY_DELAY_S * 1000}ms"
    )


def test_only_one_log_line_per_streaming_request(caplog):
    """多帧流式响应只能记一条日志（每帧都记会把访问日志刷爆）。"""
    caplog.set_level(logging.INFO, logger="access")
    client = TestClient(_build_app())
    client.get("/stream")

    lines = [r for r in caplog.records if r.name == "access" and "/stream" in r.getMessage()]
    assert len(lines) == 1
