"""Logging setup with optional JSON output for container log collectors.

F31：所有经根 handler 输出的日志自动带上当前请求的 ``request_id``。
- 业务代码不需要逐处写 ``extra={"request_id": ...}``；
- 显式传入的 ``extra={"request_id": "..."}`` 优先，不被 contextvar 覆盖；
- 无请求上下文时 JSON 省略该字段、text 不输出该片段，保持格式稳定。
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from app.config import settings
from app.request_context import get_request_id


class RequestIdFilter(logging.Filter):
    """给没有显式 request_id 的 LogRecord 补当前上下文 id。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "method", "path", "status_code", "latency_ms"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """可读文本格式；有请求上下文时追加 ``request_id=...``。"""

    def format(self, record: logging.LogRecord) -> str:
        prefix = (
            f"{self.formatTime(record, self.datefmt)} "
            f"{record.levelname} {record.name}"
        )
        request_id = getattr(record, "request_id", None)
        if request_id:
            prefix += f" request_id={request_id}"
        message = f"{prefix}: {record.getMessage()}"
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        if record.stack_info:
            message += "\n" + self.formatStack(record.stack_info)
        return message


def configure_logging() -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(RequestIdFilter())
    if settings.log_format.lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(TextFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
