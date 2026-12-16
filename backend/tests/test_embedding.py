"""F05：Embedding 配置必须真的生效（模型/设备/维度/查询前缀）。

不加载真实模型：把 ``sentence_transformers`` 换成一个假模块，只验证
「配置 → 构造参数 → encode 入参」这条链路，避免测试机联网下载 1.2GB。
"""
import sys
import types

import pytest


class _FakeVector(list):
    """模拟 numpy 数组：只需支持 .tolist()。"""

    def tolist(self):
        return list(self)


class _FakeModel:
    """假 SentenceTransformer，记录每次 encode 的入参。"""

    dimension = 1024
    last = None

    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device
        self.tokenizer = object()
        self.encoded_batches: list[list[str]] = []
        _FakeModel.last = self

    def get_sentence_embedding_dimension(self):
        return _FakeModel.dimension

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32):
        self.encoded_batches.append(list(texts))
        return [_FakeVector([0.1] * _FakeModel.dimension) for _ in texts]


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _FakeModel
    _FakeModel.dimension = 1024
    _FakeModel.last = None
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return module


class TestEmbeddingConfig:
    def test_constructor_reads_settings(self, monkeypatch):
        """构造参数默认取 settings，而不是写死的 bge-large / cpu。"""
        from app.config import settings
        from app.services.embedding import EmbeddingService

        monkeypatch.setattr(settings, "embedding_model", "BAAI/bge-m3")
        monkeypatch.setattr(settings, "embedding_device", "cuda")
        monkeypatch.setattr(settings, "embedding_dimension", 1024)
        monkeypatch.setattr(settings, "embedding_query_prefix", "指令：")

        svc = EmbeddingService()
        assert svc.model_name == "BAAI/bge-m3"
        assert svc.device == "cuda"
        assert svc.expected_dimension == 1024
        assert svc.query_prefix == "指令："

    def test_explicit_args_still_win(self):
        """显式入参优先（测试/实验路径不能被配置锁死）。"""
        from app.services.embedding import EmbeddingService

        svc = EmbeddingService(model_name="local/fake", device="cuda:1", query_prefix="")
        assert svc.model_name == "local/fake"
        assert svc.device == "cuda:1"
        assert svc.query_prefix == ""

    def test_global_singleton_follows_settings(self):
        """模块级单例也走配置：改 .env 换模型时不会仍跑旧模型。"""
        from app.config import settings
        from app.services.embedding import embedding_service

        assert embedding_service.model_name == settings.embedding_model
        assert embedding_service.device == settings.embedding_device
        assert embedding_service.expected_dimension == settings.embedding_dimension
        assert embedding_service.query_prefix == settings.embedding_query_prefix


class TestQueryPrefix:
    def test_prefix_applied_to_query_only(self, fake_sentence_transformers):
        """BGE 约定：query 加指令前缀，passage（入库）不加。"""
        from app.services.embedding import EmbeddingService

        svc = EmbeddingService(query_prefix="为这个句子生成表示：")
        svc.embed_query("什么是 RAG")

        model = _FakeModel.last
        assert model.encoded_batches[-1] == ["为这个句子生成表示：什么是 RAG"]

        svc.embed_texts(["RAG 是检索增强生成技术"])
        assert model.encoded_batches[-1] == ["RAG 是检索增强生成技术"]

    def test_empty_prefix_keeps_query_verbatim(self, fake_sentence_transformers):
        from app.services.embedding import EmbeddingService

        svc = EmbeddingService(query_prefix="")
        svc.embed_query("什么是 RAG")
        assert _FakeModel.last.encoded_batches[-1] == ["什么是 RAG"]


class TestDimensionGuard:
    def test_dimension_mismatch_fails_fast(self, fake_sentence_transformers, monkeypatch):
        """维度与配置不一致必须报错：warning 会静默产出错误的 pgvector 检索。"""
        from app.config import settings
        from app.services.embedding import EmbeddingService

        monkeypatch.setattr(settings, "embedding_dimension", 1024)
        _FakeModel.dimension = 768

        svc = EmbeddingService(model_name="BAAI/bge-base-zh-v1.5")
        with pytest.raises(RuntimeError, match="维度不一致") as exc:
            svc.embed_texts(["任意文本"])

        message = str(exc.value)
        assert "BAAI/bge-base-zh-v1.5" in message
        assert "768" in message and "1024" in message
        assert svc._loaded is False
        assert svc._model is None

    def test_dimension_match_loads_once(self, fake_sentence_transformers, monkeypatch):
        from app.config import settings
        from app.services.embedding import EmbeddingService

        monkeypatch.setattr(settings, "embedding_dimension", 1024)
        svc = EmbeddingService()
        assert svc.dimension == 1024
        svc.embed_texts(["a"])
        svc.embed_texts(["b"])
        assert svc._loaded is True
        # 两次调用各自 encode 一次，但模型只构造一次（_ensure_loaded 幂等）
        assert len(_FakeModel.last.encoded_batches) == 2