"""轻量可观测性：请求耗时与状态码日志中间件。

设计动机（面试口径：可观测性是 Agent 生产级的一环）：
  - 每个请求记录 方法 / 路径 / 状态码 / 总耗时(ms)，为排查「哪个环节慢」提供数据；
  - 与 /api/dashboard/metrics 的检索耗时统计互补：这里是全请求维度，那里是检索维度。

实现注意：必须用纯 ASGI 中间件而非 BaseHTTPMiddleware——后者在 call_next 返回时
（即拿到响应头、首字节）就结束计时，SSE 流式响应只会记到 TTFB（实测 1076ms 的
流式响应只记 4.7ms）。本实现在最后一个 http.response.body 帧发出时才计时，
覆盖 /api/search/chat/stream、报告生成等流式路径的完整耗时。
"""
import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.request_context import reset_request_id, set_request_id

logger = logging.getLogger("access")


class RequestTimingMiddleware:
    """纯 ASGI 中间件：记录每个请求的方法、路径、状态码与总耗时（毫秒）。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        status_code = 0
        logged = False
        request_id = str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        method = scope["method"]
        path = scope["path"]

        def log() -> None:
            elapsed_ms = (time.perf_counter() - start) * 1000
            route = scope.get("route")
            route_path = getattr(route, "path", None) or path
            logger.info(
                "%s %s -> %s  (%.1f ms) request_id=%s",
                method,
                path,
                status_code or 500,
                elapsed_ms,
                request_id,
                extra={
                    "request_id": request_id,
                    "method": method,
                    "path": path,
                    "status_code": status_code or 500,
                    "latency_ms": round(elapsed_ms, 1),
                },
            )
            try:
                from app.metrics import HTTP_LATENCY, HTTP_REQUESTS

                HTTP_REQUESTS.labels(method, route_path, str(status_code or 500)).inc()
                HTTP_LATENCY.labels(method, route_path).observe(elapsed_ms / 1000)
            except Exception:
                logger.debug("prometheus metric update failed", exc_info=True)

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, logged
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                # 最后一帧：响应体发送完毕（流式响应在此刻才计时）
                logged = True
                log()
            await send(message)

        token = set_request_id(request_id)
        try:
            try:
                await self.app(scope, receive, send_wrapper)
            finally:
                # 响应中途异常 / 客户端断连时也留痕
                if not logged:
                    log()
        finally:
            # 必须配对复位：否则下一个请求（或同进程的后台任务）会串到旧 id
            reset_request_id(token)
