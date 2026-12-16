"""通用请求限流与配额设施（F32）。

设计要点：
  - 内存后端使用有界 OrderedDict + deque 实现滑动窗口；键超容量时先清理过期键再按
    LRU 淘汰，避免攻击者用无限多用户名/IP 把内存打满。
  - 可选 Redis 后端（复用 settings.redis_url，由 rate_limit_redis_enabled 开启）：
    用 ZSET 记录窗口内事件时间戳，多实例共享同一份计数。
  - Redis 连接/读写失败时只记一次 warning，并在冷却期内完全回退内存后端，
    不打断业务；日志不打印 key 或连接串，避免泄露用户标识/凭据。
  - 限额/窗口从 settings 动态读取（provider），便于测试 monkeypatch 而不必重建对象。
"""
from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from fastapi import HTTPException, Request, status

from app.config import settings

logger = logging.getLogger(__name__)

RATE_LIMIT_KEY_PREFIX = "rag:ratelimit:"
FAILURE_COOLDOWN_SECONDS = 30.0
SOCKET_TIMEOUT_SECONDS = 0.2


@dataclass(frozen=True)
class RateLimitDecision:
    """一次限流判定：allowed=False 时 retry_after 为建议等待秒数（float）。"""

    allowed: bool
    retry_after: float = 0.0


class RateLimitExceeded(Exception):
    """限流/配额超限的通用异常，由 REST / MCP 各自转换成协议要求的错误形式。"""

    def __init__(self, detail: str, retry_after: float = 0.0) -> None:
        super().__init__(detail)
        self.detail = detail
        rounded = int(math.ceil(retry_after or 0.0))
        self.retry_after = max(1, rounded)

    def to_http_exception(self) -> HTTPException:
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=self.detail,
            headers={"Retry-After": str(self.retry_after)},
        )


def _now() -> float:
    """默认时钟；测试可 monkeypatch 模块级 _now 注入假时钟。"""
    return time.time()


class SlidingWindowLimiter:
    """滑动窗口计数器，支持内存与可选 Redis 后端。

    同时提供两套语义：
      - ``record_failure`` / ``is_blocked`` / ``retry_after``：失败计数（登录限流）；
      - ``hit``：请求计数（限流/配额；超限时不记入新事件）。
    """

    def __init__(
        self,
        max_failures: Optional[int] = None,
        window_s: Optional[float] = None,
        max_keys: Optional[int] = None,
        *,
        max_events: Optional[int] = None,
        max_events_provider: Optional[Callable[[], int]] = None,
        window_s_provider: Optional[Callable[[], float]] = None,
        max_keys_provider: Optional[Callable[[], int]] = None,
        redis_client: Any = None,
        redis_url: Optional[str] = None,
        redis_enabled: Optional[bool] = None,
        key_prefix: str = RATE_LIMIT_KEY_PREFIX,
        time_source: Optional[Callable[[], float]] = None,
        cooldown_seconds: float = FAILURE_COOLDOWN_SECONDS,
    ) -> None:
        initial_limit = max_events if max_events is not None else max_failures
        self._max_events = max(1, int(initial_limit if initial_limit is not None else 60))
        self._window_s = float(window_s if window_s is not None else 60.0)
        self._max_keys = max(1, int(max_keys if max_keys is not None else 10000))
        self._max_events_provider = max_events_provider
        self._window_s_provider = window_s_provider
        self._max_keys_provider = max_keys_provider
        self._data: "OrderedDict[str, deque[float]]" = OrderedDict()
        self._lock = threading.RLock()
        self._key_prefix = key_prefix
        self._redis_url = redis_url if redis_url is not None else settings.redis_url
        self._redis_enabled = redis_enabled
        self._initial_redis_client = redis_client
        self._client = redis_client
        self._client_ready = redis_client is not None
        self._cooldown_seconds = float(cooldown_seconds)
        self._cooldown_until = 0.0
        self._warned = False
        self._time_source = time_source

    # ── 配置值 ────────────────────────────────────────────

    @property
    def limit(self) -> int:
        if self._max_events_provider is not None:
            return max(1, int(self._max_events_provider()))
        return self._max_events

    @property
    def window_s(self) -> float:
        if self._window_s_provider is not None:
            return max(0.001, float(self._window_s_provider()))
        return max(0.001, self._window_s)

    @property
    def max_keys(self) -> int:
        if self._max_keys_provider is not None:
            return max(1, int(self._max_keys_provider()))
        return self._max_keys

    def _now_value(self) -> float:
        if self._time_source is not None:
            return float(self._time_source())
        return float(_now())

    # ── 内存后端 ──────────────────────────────────────────

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def _memory_window(self, key: str, now: float) -> Optional[deque[float]]:
        dq = self._data.get(key)
        if dq is None:
            return None
        window_s = self.window_s
        while dq and now - dq[0] > window_s:
            dq.popleft()
        if not dq:
            del self._data[key]
            return None
        return dq

    def _memory_is_blocked(self, key: str, now: float) -> bool:
        with self._lock:
            dq = self._memory_window(key, now)
            if dq is None:
                return False
            self._data.move_to_end(key)
            return len(dq) >= self.limit

    def _memory_record(self, key: str, now: float) -> None:
        with self._lock:
            dq = self._memory_window(key, now)
            if dq is None:
                dq = deque()
                self._data[key] = dq
            dq.append(now)
            self._data.move_to_end(key)
            self._evict(now)

    def _memory_hit(self, key: str, now: float) -> RateLimitDecision:
        with self._lock:
            dq = self._memory_window(key, now)
            limit = self.limit
            if dq is not None and len(dq) >= limit:
                retry = self.window_s - (now - dq[0])
                return RateLimitDecision(False, max(0.0, retry))
            if dq is None:
                dq = deque()
                self._data[key] = dq
            dq.append(now)
            self._data.move_to_end(key)
            self._evict(now)
            return RateLimitDecision(True, 0.0)

    def _memory_retry_after(self, key: str, now: float) -> float:
        with self._lock:
            dq = self._memory_window(key, now)
            if dq is None or len(dq) < self.limit:
                return 0.0
            return max(0.0, self.window_s - (now - dq[0]))

    def _evict(self, now: float) -> None:
        if len(self._data) <= self.max_keys:
            return
        for k in list(self._data):
            self._memory_window(k, now)
        while len(self._data) > self.max_keys:
            self._data.popitem(last=False)

    # ── Redis 后端 ────────────────────────────────────────

    def _redis_requested(self) -> bool:
        if self._redis_enabled is not None:
            return bool(self._redis_enabled)
        return bool(getattr(settings, "rate_limit_redis_enabled", False))

    def _get_client(self):
        if self._client_ready and self._client is not None:
            return self._client
        if not self._redis_requested():
            return None
        if time.monotonic() < self._cooldown_until:
            return None
        with self._lock:
            if self._client_ready and self._client is not None:
                return self._client
            if not self._redis_requested():
                return None
            if time.monotonic() < self._cooldown_until:
                return None
            try:
                import redis  # 延迟导入：无 Redis 依赖/未安装也不影响启动

                client = redis.Redis.from_url(
                    self._redis_url,
                    socket_connect_timeout=SOCKET_TIMEOUT_SECONDS,
                    socket_timeout=SOCKET_TIMEOUT_SECONDS,
                    decode_responses=True,
                )
                client.ping()
            except Exception as exc:  # noqa: BLE001 - 任何连接问题都按不可用处理
                self._enter_cooldown(exc)
                return None
            self._client = client
            self._client_ready = True
            return client

    def _enter_cooldown(self, exc: Exception) -> None:
        self._client = None
        self._client_ready = False
        self._cooldown_until = time.monotonic() + self._cooldown_seconds
        if not self._warned:
            self._warned = True
            # 只记录异常类型，不打印 key / URL / 凭据
            logger.warning(
                "限流器 Redis 不可用（%s），%.0f 秒内回退内存后端",
                type(exc).__name__,
                self._cooldown_seconds,
            )

    def _rkey(self, key: str) -> str:
        return f"{self._key_prefix}{key}"

    @staticmethod
    def _parse_member(value: Any) -> str:
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    def _redis_clean(self, client, rkey: str, now: float) -> None:
        client.zremrangebyscore(rkey, 0, now - self.window_s)

    def _redis_count(self, client, rkey: str, now: float) -> int:
        self._redis_clean(client, rkey, now)
        return int(client.zcard(rkey))

    def _redis_add(self, client, rkey: str, now: float) -> None:
        member = f"{now}:{uuid.uuid4().hex}"
        client.zadd(rkey, {member: now})
        ttl = max(1, int(math.ceil(self.window_s)))
        client.expire(rkey, ttl)

    def _redis_retry_after(self, client, rkey: str, now: float, count: int) -> float:
        if count < self.limit:
            return 0.0
        oldest = client.zrange(rkey, 0, 0, withscores=True)
        if not oldest:
            return 0.0
        first = oldest[0]
        score = float(first[1]) if len(first) >= 2 else 0.0
        return max(0.0, self.window_s - (now - score))

    def _redis_is_blocked(self, client, key: str, now: float) -> bool:
        rkey = self._rkey(key)
        return self._redis_count(client, rkey, now) >= self.limit

    def _redis_record(self, client, key: str, now: float) -> None:
        rkey = self._rkey(key)
        self._redis_clean(client, rkey, now)
        self._redis_add(client, rkey, now)

    def _redis_hit(self, client, key: str, now: float) -> RateLimitDecision:
        rkey = self._rkey(key)
        count = self._redis_count(client, rkey, now)
        if count >= self.limit:
            return RateLimitDecision(False, self._redis_retry_after(client, rkey, now, count))
        self._redis_add(client, rkey, now)
        return RateLimitDecision(True, 0.0)

    def _redis_retry_after_public(self, client, key: str, now: float) -> float:
        rkey = self._rkey(key)
        count = self._redis_count(client, rkey, now)
        return self._redis_retry_after(client, rkey, now, count)

    # ── 公共 API ──────────────────────────────────────────

    def is_blocked(self, key: str) -> bool:
        now = self._now_value()
        client = self._get_client()
        if client is not None:
            try:
                return self._redis_is_blocked(client, key, now)
            except Exception as exc:  # noqa: BLE001
                self._enter_cooldown(exc)
        return self._memory_is_blocked(key, now)

    def retry_after(self, key: str) -> float:
        now = self._now_value()
        client = self._get_client()
        if client is not None:
            try:
                return self._redis_retry_after_public(client, key, now)
            except Exception as exc:  # noqa: BLE001
                self._enter_cooldown(exc)
        return self._memory_retry_after(key, now)

    def record_failure(self, key: str) -> None:
        now = self._now_value()
        client = self._get_client()
        if client is not None:
            try:
                self._redis_record(client, key, now)
                return
            except Exception as exc:  # noqa: BLE001
                self._enter_cooldown(exc)
        self._memory_record(key, now)

    def hit(self, key: str) -> RateLimitDecision:
        """尝试消费一次配额：允许则记录事件并返回 allowed=True。"""
        now = self._now_value()
        client = self._get_client()
        if client is not None:
            try:
                return self._redis_hit(client, key, now)
            except Exception as exc:  # noqa: BLE001
                self._enter_cooldown(exc)
        return self._memory_hit(key, now)

    def clear(self, key: str) -> None:
        with self._lock:
            self._data.pop(key, None)
        client = self._get_client()
        if client is not None:
            try:
                client.delete(self._rkey(key))
            except Exception as exc:  # noqa: BLE001
                self._enter_cooldown(exc)

    def clear_all(self) -> None:
        """清空限流计数（测试隔离 / 运维手工解锁）。"""
        with self._lock:
            self._data.clear()
        client = self._get_client()
        if client is not None:
            try:
                keys = list(client.scan_iter(match=f"{self._key_prefix}*"))
                if keys:
                    client.delete(*keys)
            except Exception as exc:  # noqa: BLE001
                self._enter_cooldown(exc)

    def reset_redis_state(self) -> None:
        """重置 Redis 连接/冷却状态（测试夹具用）。"""
        with self._lock:
            self._client = self._initial_redis_client
            self._client_ready = self._initial_redis_client is not None
            self._cooldown_until = 0.0
            self._warned = False

    def reset(self) -> None:
        self.clear_all()
        self.reset_redis_state()


# ── 全局限流器（限额从 settings 动态读取）──────────────────


def _make_limiter(name: str, max_attr: str, window_attr: str = "rate_limit_window_seconds"):
    return SlidingWindowLimiter(
        max_events_provider=lambda: int(getattr(settings, max_attr)),
        window_s_provider=lambda: float(getattr(settings, window_attr)),
        max_keys_provider=lambda: int(getattr(settings, "rate_limit_max_tracked_keys")),
        key_prefix=f"{RATE_LIMIT_KEY_PREFIX}{name}:",
    )


search_get_limiter = _make_limiter("search.get", "search_rate_limit_max_requests")
search_chat_limiter = _make_limiter("search.chat", "search_chat_rate_limit_max_requests")
search_stream_limiter = _make_limiter(
    "search.stream", "search_stream_rate_limit_max_requests"
)
report_generate_limiter = _make_limiter(
    "report.generate", "report_generate_rate_limit_max_requests"
)

MCP_TOOL_NAMES = ("hybrid_search", "agentic_search", "generate_report", "knowledge_base_stats")
mcp_tool_limiters = {
    name: _make_limiter(f"mcp.{name}", "mcp_tool_rate_limit_max_requests")
    for name in MCP_TOOL_NAMES
}

llm_quota_limiter = SlidingWindowLimiter(
    max_events_provider=lambda: int(settings.llm_request_quota_max_requests),
    window_s_provider=lambda: float(settings.llm_request_quota_window_seconds),
    max_keys_provider=lambda: int(settings.rate_limit_max_tracked_keys),
    key_prefix=f"{RATE_LIMIT_KEY_PREFIX}llm.quota:",
)


def all_rate_limiters() -> list[SlidingWindowLimiter]:
    return [
        search_get_limiter,
        search_chat_limiter,
        search_stream_limiter,
        report_generate_limiter,
        *mcp_tool_limiters.values(),
        llm_quota_limiter,
    ]


def reset_rate_limiters() -> None:
    """测试夹具：清空所有请求限流/配额计数并重置 Redis 冷却状态。"""
    for limiter in all_rate_limiters():
        limiter.clear_all()
        limiter.reset_redis_state()


# ── 身份键与 REST/MCP 辅助 ────────────────────────────────


def client_ip_from_request(request: Request | None) -> str:
    if request is None:
        return "unknown"
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    return str(host) if host else "unknown"


def rest_rate_limit_key(
    request: Request | None,
    scope: Any = None,
    user: Any = None,
) -> str:
    """REST 身份键：登录用户按租户+用户；dev/匿名按 IP 回退。

    键仅用于内存/Redis 计数，不写入日志。
    """
    if scope is not None and not bool(getattr(scope, "demo_mode", True)):
        owner_id = getattr(scope, "owner_id", None)
        if owner_id is not None:
            tenant_id = getattr(scope, "tenant_id", None) or "default"
            return f"tenant:{tenant_id}:user:{owner_id}"
    if user is not None and getattr(settings, "auth_enabled", False):
        tenant_id = getattr(user, "tenant_id", None) or "default"
        return f"tenant:{tenant_id}:user:{getattr(user, 'id', None)}"
    if request is not None:
        return f"ip:{client_ip_from_request(request)}"
    return "anonymous"


def _header_value(headers: Any, name: str) -> str:
    if not headers:
        return ""
    try:
        value = headers.get(name)
    except Exception:  # noqa: BLE001
        value = None
    if value is None:
        try:
            for k, v in headers.items():
                if str(k).lower() == name:
                    value = v
                    break
        except Exception:  # noqa: BLE001
            value = None
    return str(value).strip() if value else ""


def mcp_rate_limit_key(ctx: Any = None, scope: Any = None) -> str:
    """MCP 身份键：鉴权用户按租户+用户；匿名按 IP；stdio 用明确回退键。"""
    if scope is not None and not bool(getattr(scope, "demo_mode", True)):
        owner_id = getattr(scope, "owner_id", None)
        if owner_id is not None:
            tenant_id = getattr(scope, "tenant_id", None) or "default"
            return f"tenant:{tenant_id}:user:{owner_id}"
    if ctx is None:
        return "mcp:stdio"
    try:
        headers = ctx.headers
    except ValueError:
        return "mcp:stdio"
    except Exception:  # noqa: BLE001
        headers = None
    if headers:
        forwarded = _header_value(headers, "x-forwarded-for")
        if forwarded:
            first = forwarded.split(",")[0].strip()
            if first:
                return f"mcp:ip:{first}"
        real_ip = _header_value(headers, "x-real-ip")
        if real_ip:
            return f"mcp:ip:{real_ip}"
    # 尽量从 MCP 请求上下文中取客户端 IP；取不到再退回匿名键
    try:
        host = ctx.request_context.request.client.host
        if host:
            return f"mcp:ip:{host}"
    except Exception:  # noqa: BLE001
        pass
    return "mcp:anonymous"


def enforce_rate_limit(
    limiter: SlidingWindowLimiter,
    identity: str,
    reason: str,
) -> None:
    """消费一次限流配额；超限抛 RateLimitExceeded（detail 含原因与等待秒数）。"""
    if not getattr(settings, "rate_limit_enabled", True):
        return
    decision = limiter.hit(identity)
    if not decision.allowed:
        wait = max(1, int(math.ceil(decision.retry_after)))
        raise RateLimitExceeded(
            f"{reason}，请在 {wait} 秒后重试",
            decision.retry_after,
        )


def enforce_llm_quota(identity: str, operation: str) -> None:
    """消费一次每用户 LLM 请求配额；超限抛 RateLimitExceeded。"""
    if not getattr(settings, "rate_limit_enabled", True):
        return
    decision = llm_quota_limiter.hit(identity)
    if not decision.allowed:
        wait = max(1, int(math.ceil(decision.retry_after)))
        raise RateLimitExceeded(
            f"LLM 请求配额已用尽（{operation}），请在 {wait} 秒后重试",
            decision.retry_after,
        )
