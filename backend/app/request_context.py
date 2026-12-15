"""请求级 request_id 上下文（F31）。

用 ``contextvars.ContextVar`` 而不是 threading.local：FastAPI/uvicorn 的请求在
同一个事件循环里并发交错，thread-local 会把不同请求的 id 串到一起；contextvar
在每个 asyncio Task 内独立复制，SSE 长流式请求也能在整条调用链上保持同一个 id。

生命周期严格由 ``RequestTimingMiddleware`` 管理：进入请求时 set，finally reset。
业务代码只读（``get_request_id``），不要自行 set/reset，否则会破坏中间件的配对。
"""
from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Optional

_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def get_request_id() -> Optional[str]:
    """返回当前请求的 id；不在请求上下文（后台任务/脚本）时返回 None。"""
    return _request_id.get()


def set_request_id(value: Optional[str]) -> Token:
    """设置当前上下文 id，返回用于 reset 的 token（仅供中间件使用）。"""
    return _request_id.set(value)


def reset_request_id(token: Token) -> None:
    """恢复到 set 之前的上下文（仅供中间件使用）。"""
    _request_id.reset(token)
