"""查询向量缓存（F24）。

只缓存 ``EmbeddingService.embed_query`` 的单条查询向量，不缓存检索结果 / 答案：
前者是「同一模型下纯函数」，后者会因租户、索引版本、权限不同而不一致。

设计要点：
  - 懒连接：模块导入时不连 Redis；第一次 get/set 才建客户端，且只适用于
    调用它的线程（Redis 客户端本身线程安全，``embed_query`` 经 to_thread 调用也安全）。
  - key = ``rag:embed:q:`` + SHA-256(model_name + "\\x00" + query_prefix + "\\x00" + query)，
    换模型或改指令前缀都不会串缓存。
  - 值校验：必须是「非空、元素为有限浮点数」的列表；损坏/类型不符当 miss 并覆盖。
  - 失败隔离：连接/读写异常只记一次 warning，然后 30 秒冷却，期间完全跳过 Redis；
    任何异常都不会抛给检索主链路。
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from typing import Any, Optional

from app.config import settings

logger = logging.getLogger(__name__)

# Redis key 前缀：便于运维按前缀观察/清理，也避免和其它业务 key 混在一起
CACHE_KEY_PREFIX = "rag:embed:q:"

# 失败冷却：Redis 不可用时不要每条查询都重连（无 Redis 环境下测试也不能被拖慢）
FAILURE_COOLDOWN_SECONDS = 30.0

# socket 超时：宁可当 miss，也不让检索卡在 Redis 上
SOCKET_TIMEOUT_SECONDS = 0.2


class QueryEmbeddingCache:
    """``embed_query`` 的 Redis 缓存；所有失败路径都退化为「没有缓存」。"""

    def __init__(
        self,
        redis_client: Any = None,
        enabled: Optional[bool] = None,
        ttl_seconds: Optional[int] = None,
        redis_url: Optional[str] = None,
        cooldown_seconds: float = FAILURE_COOLDOWN_SECONDS,
    ):
        self._enabled = settings.embedding_cache_enabled if enabled is None else enabled
        self._ttl = (
            settings.embedding_cache_ttl_seconds if ttl_seconds is None else ttl_seconds
        )
        self._redis_url = redis_url if redis_url is not None else settings.redis_url
        self._cooldown_seconds = cooldown_seconds
        # 测试可注入 fake 客户端：注入即视为「已就绪」，不再尝试连接
        self._client = redis_client
        self._client_ready = redis_client is not None
        self._lock = threading.Lock()
        self._cooldown_until = 0.0
        self._warned = False

    # ── key ───────────────────────────────────────────────

    def make_key(self, model_name: str, query_prefix: str, query: str) -> str:
        """缓存 key：模型 + 前缀 + 原文的 SHA-256，避免跨模型/跨字段串缓存。"""
        raw = f"{model_name}\x00{query_prefix or ''}\x00{query}".encode("utf-8")
        return CACHE_KEY_PREFIX + hashlib.sha256(raw).hexdigest()

    # ── 连接与冷却 ────────────────────────────────────────

    def _get_client(self):
        if not self._enabled:
            return None
        if self._client_ready:
            return self._client
        if time.monotonic() < self._cooldown_until:
            return None
        with self._lock:
            if self._client_ready:
                return self._client
            if time.monotonic() < self._cooldown_until:
                return None
            try:
                import redis  # 延迟导入：没装/没配 Redis 时不影响应用启动

                client = redis.Redis.from_url(
                    self._redis_url,
                    socket_connect_timeout=SOCKET_TIMEOUT_SECONDS,
                    socket_timeout=SOCKET_TIMEOUT_SECONDS,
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
            logger.warning(
                "查询向量缓存不可用（%s: %s），%.0f 秒内回退本地计算",
                type(exc).__name__,
                exc,
                self._cooldown_seconds,
            )

    # ── 读写 ──────────────────────────────────────────────

    def get(self, key: str) -> Optional[list[float]]:
        """返回有效向量；未命中/损坏/Redis 出问题一律 None。"""
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = client.get(key)
        except Exception as exc:  # noqa: BLE001
            self._enter_cooldown(exc)
            return None
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return None
        return _valid_vector(data)

    def set(self, key: str, vector: list[float]) -> bool:
        """写入缓存；返回是否写入成功（失败不影响调用方）。"""
        if not _valid_vector(vector):
            return False
        client = self._get_client()
        if client is None:
            return False
        try:
            client.set(key, json.dumps(vector), ex=self._ttl)
        except Exception as exc:  # noqa: BLE001
            self._enter_cooldown(exc)
            return False
        return True

    # 测试/运维用：重置冷却与连接状态
    def reset(self) -> None:
        with self._lock:
            self._client = None
            self._client_ready = False
            self._cooldown_until = 0.0
            self._warned = False


def _valid_vector(value: Any) -> Optional[list[float]]:
    """校验缓存值：非空列表且元素都是有限浮点数，否则视为损坏。"""
    if not isinstance(value, (list, tuple)) or not value:
        return None
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        out.append(number)
    return out


# 全局单例：应用内共享一份连接与冷却状态
query_embedding_cache = QueryEmbeddingCache()
