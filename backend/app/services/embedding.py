"""向量化服务：BGE 本地 Embedding 模型"""
from __future__ import annotations

import logging
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    BGE-large-zh-v1.5 本地 Embedding 服务。
    
    特点：
      - 模型本地运行，不消耗 API 费用
      - 首次调用时自动下载模型（~1.2 GB）
      - 支持批量嵌入，内部做批次切分避免 OOM
      - Lazy load：首次调用 embed_texts() 时才加载模型
      - 模型/设备/维度/查询前缀默认读 settings：配置改了必须真的生效，
        否则「.env 写 bge-m3、实际跑 bge-large」这种漂移只会表现为检索变差
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
        max_seq_length: int = 512,
        query_prefix: str | None = None,
    ):
        # 显式入参优先（测试/实验用），否则取配置；不再写死默认值绕过配置
        self.model_name = model_name if model_name is not None else settings.embedding_model
        self.device = device if device is not None else settings.embedding_device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.query_prefix = (
            query_prefix if query_prefix is not None else settings.embedding_query_prefix
        )
        self.expected_dimension = settings.embedding_dimension
        self._model = None
        self._tokenizer = None
        self._loaded = False

    def _ensure_loaded(self):
        """Lazy load：首次使用时加载模型，并校验维度与配置一致。"""
        if self._loaded:
            return

        logger.info(f"正在加载 Embedding 模型: {self.model_name} ...")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.model_name, device=self.device)
        actual = model.get_sentence_embedding_dimension()
        if actual != self.expected_dimension:
            # fail fast：维度不符时 pgvector 检索不会报错，只会静默返回垃圾结果，
            # 所以这里宁可起不来，也不能只打 warning 继续跑。
            self._model = None
            self._tokenizer = None
            self._loaded = False
            logger.error(
                "Embedding 维度不一致：模型 %s 输出 %s 维，但 EMBEDDING_DIMENSION=%s",
                self.model_name,
                actual,
                self.expected_dimension,
            )
            raise RuntimeError(
                f"Embedding 维度不一致：模型 {self.model_name} 输出 {actual} 维，"
                f"但配置 EMBEDDING_DIMENSION={self.expected_dimension}。"
                "请修正配置（或更换模型）后重启。"
            )

        self._model = model
        self._tokenizer = model.tokenizer
        self._loaded = True
        logger.info(f"Embedding 模型加载完成（{actual} 维）")

    def embed_texts(
        self,
        texts: list[str],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> list[list[float]]:
        """
        批量文本向量化。
        
        Args:
            texts: 文本列表（建议单条 < 512 字符，超长会被截断）
            normalize: 是否 L2 归一化（余弦相似度需要）
            show_progress: 是否显示进度条
            
        Returns:
            向量列表，每个向量是 float 列表
        """
        self._ensure_loaded()

        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        # 分批处理，避免 OOM
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            # 截断过长文本
            truncated = [t[:self.max_seq_length * 2] for t in batch]

            embeddings = self._model.encode(
                truncated,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress and len(texts) > self.batch_size,
                batch_size=len(batch),
            )

            for emb in embeddings:
                all_embeddings.append(emb.tolist())

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """单个查询向量化（便捷方法）。

        查询侧按模型要求加指令前缀；写入侧（embed_texts）保持不加，两边一致地
        遵守 BGE 的「query 带前缀、passage 不带」约定。

        F24：结果走 Redis 缓存（key 含 model + query_prefix + query，TTL 可配）。
        缓存不可用/值损坏时完全等价于无缓存，不影响检索。
        """
        from app.services.embedding_cache import query_embedding_cache

        key = query_embedding_cache.make_key(
            self.model_name, self.query_prefix or "", query
        )
        cached = query_embedding_cache.get(key)
        # 维度不符按 miss 处理：换模型后残留的旧值不能直接喂给 pgvector
        if cached is not None and len(cached) == self.expected_dimension:
            return cached

        text = f"{self.query_prefix}{query}" if self.query_prefix else query
        results = self.embed_texts([text])
        vector = results[0] if results else []
        if vector:
            query_embedding_cache.set(key, vector)
        return vector

    @property
    def dimension(self) -> int:
        """向量维度"""
        self._ensure_loaded()
        return self._model.get_sentence_embedding_dimension()


# 全局单例（lazy init；构造时从 settings 读配置）
embedding_service = EmbeddingService()
