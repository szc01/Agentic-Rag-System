"""F24：查询向量缓存（只缓存 embed_query，不缓存检索结果）。"""
import json
import logging

import pytest

from app.services import embedding_cache as cache_mod
from app.services.embedding import EmbeddingService
from app.services.embedding_cache import QueryEmbeddingCache


class FakeRedis:
    """最小 Redis 替身：记录 get/set/ping，可切换为全部抛错。"""

    def __init__(self, fail: bool = False):
        self.store: dict[str, str] = {}
        self.fail = fail
        self.gets: list[str] = []
        self.sets: list[tuple[str, str, int | None]] = []
        self.ping_count = 0

    def ping(self):
        self.ping_count += 1
        if self.fail:
            raise ConnectionError("redis down")

    def get(self, key):
        if self.fail:
            raise ConnectionError("redis down")
        self.gets.append(key)
        return self.store.get(key)

    def set(self, key, value, ex=None):
        if self.fail:
            raise ConnectionError("redis down")
        self.sets.append((key, value, ex))
        self.store[key] = value


def _service(vector: list[float], encode_calls: list[list[str]] | None = None) -> EmbeddingService:
    """构造不加载模型的 EmbeddingService；embed_texts 返回固定向量并计数。"""
    service = EmbeddingService()
    calls = encode_calls if encode_calls is not None else []

    def fake_embed_texts(texts, normalize=True, show_progress=False):
        calls.append(list(texts))
        return [list(vector) for _ in texts]

    service.embed_texts = fake_embed_texts
    return service


def _use_cache(monkeypatch, cache: QueryEmbeddingCache) -> None:
    monkeypatch.setattr(cache_mod, "query_embedding_cache", cache)


class TestCacheKey:
    def test_key_prefix_and_determinism(self):
        cache = QueryEmbeddingCache(enabled=False)
        key1 = cache.make_key("bge", "前缀", "问题")
        key2 = cache.make_key("bge", "前缀", "问题")

        assert key1 == key2
        assert key1.startswith("rag:embed:q:")
        assert len(key1) == len("rag:embed:q:") + 64

    def test_key_differs_by_model_prefix_and_query(self):
        cache = QueryEmbeddingCache(enabled=False)
        base = cache.make_key("bge", "前缀", "问题")

        assert cache.make_key("bge-m3", "前缀", "问题") != base
        assert cache.make_key("bge", "另一前缀", "问题") != base
        assert cache.make_key("bge", "前缀", "另一个问题") != base


class TestCacheHitMiss:
    def test_hit_skips_model_encode(self, monkeypatch):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis, ttl_seconds=120)
        _use_cache(monkeypatch, cache)

        vector = [0.1] * 1024
        service = _service([0.9] * 1024)
        key = cache.make_key(service.model_name, service.query_prefix, "缓存问题")
        redis.store[key] = json.dumps(vector)

        out = service.embed_query("缓存问题")

        assert out == vector
        # embed_texts 没被调用（若调用会返回 0.9）
        assert out[0] == 0.1

    def test_miss_computes_and_writes_with_ttl(self, monkeypatch):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis, ttl_seconds=120)
        _use_cache(monkeypatch, cache)

        vector = [0.2] * 1024
        service = _service(vector)

        out = service.embed_query("未命中")

        assert out == vector
        assert len(redis.sets) == 1
        key, raw, ttl = redis.sets[0]
        assert key == cache.make_key(service.model_name, service.query_prefix, "未命中")
        assert json.loads(raw) == vector
        assert ttl == 120

    def test_corrupted_value_is_miss_and_overwritten(self, monkeypatch):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis, ttl_seconds=60)
        _use_cache(monkeypatch, cache)

        service = _service([0.3] * 1024)
        key = cache.make_key(service.model_name, service.query_prefix, "损坏")
        redis.store[key] = json.dumps({"not": "a vector"})

        out = service.embed_query("损坏")

        assert out == [0.3] * 1024
        assert json.loads(redis.store[key]) == [0.3] * 1024

    @pytest.mark.parametrize(
        "payload",
        [
            json.dumps([]),
            json.dumps(["x", 1.0]),
            json.dumps([1.0, float("nan")]),
            "not-json",
        ],
    )
    def test_invalid_payloads_are_ignored(self, monkeypatch, payload):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis)
        _use_cache(monkeypatch, cache)

        service = _service([0.4] * 1024)
        key = cache.make_key(service.model_name, service.query_prefix, "坏值")
        redis.store[key] = payload

        assert service.embed_query("坏值") == [0.4] * 1024

    def test_dimension_mismatch_is_miss(self, monkeypatch):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis)
        _use_cache(monkeypatch, cache)

        service = _service([0.5] * 1024)
        key = cache.make_key(service.model_name, service.query_prefix, "维度")
        redis.store[key] = json.dumps([0.1, 0.2, 0.3])

        assert service.embed_query("维度") == [0.5] * 1024


class TestFailureFallback:
    def test_redis_error_falls_back_and_cools_down(self, monkeypatch, caplog):
        redis = FakeRedis(fail=True)
        cache = QueryEmbeddingCache(redis_client=redis, cooldown_seconds=30.0)
        _use_cache(monkeypatch, cache)

        calls: list[list[str]] = []
        service = _service([0.6] * 1024, calls)

        with caplog.at_level(logging.WARNING):
            first = service.embed_query("第一次")
            second = service.embed_query("第二次")

        assert first == [0.6] * 1024
        assert second == [0.6] * 1024
        assert len(calls) == 2, "缓存失败必须回退本地计算"
        # 注入的 client 视为已就绪，get 两次都失败；冷却后不应再尝试连接
        assert redis.ping_count == 0
        warnings = [r for r in caplog.records if "查询向量缓存不可用" in r.message]
        assert len(warnings) == 1, "只记一次 warning"

    def test_lazy_connect_failure_cools_down(self, monkeypatch, caplog, tmp_path):
        cache = QueryEmbeddingCache(redis_url="redis://127.0.0.1:1/0", cooldown_seconds=30.0)
        _use_cache(monkeypatch, cache)

        service = _service([0.7] * 1024)
        with caplog.at_level(logging.WARNING):
            assert service.embed_query("a") == [0.7] * 1024
            assert service.embed_query("b") == [0.7] * 1024

        warnings = [r for r in caplog.records if "查询向量缓存不可用" in r.message]
        assert len(warnings) == 1

    def test_disabled_cache_never_touches_redis(self, monkeypatch):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis, enabled=False)
        _use_cache(monkeypatch, cache)

        service = _service([0.8] * 1024)
        assert service.embed_query("关闭") == [0.8] * 1024
        assert redis.gets == []
        assert redis.sets == []

    def test_document_embeddings_are_not_cached(self, monkeypatch):
        redis = FakeRedis()
        cache = QueryEmbeddingCache(redis_client=redis)
        _use_cache(monkeypatch, cache)

        service = _service([0.9] * 1024)
        service.embed_texts_records = []
        service.embed_texts(["文档一", "文档二"])

        assert redis.gets == []
        assert redis.sets == []
