"""文档入库服务：解析 → 分片 → 向量化 → 写入 pgvector

Day 1 全链路核心：把上传的原始文档变成 chunks 表里可检索的向量分片。
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.chunk import Chunk
from app.services.parser import EmptyDocumentError, parser
from app.services.chunker import chunker
from app.services.embedding import embedding_service
from app.services.retriever import retriever
from app.security_guard import detect_prompt_injection, redact_pii

logger = logging.getLogger(__name__)


class IngestionService:
    """文档入库管线。

    流程：解析文件 → 标题/段落/长度多策略分片 → BGE 批量向量化 → 写入 chunks 表。
    解析与向量化都是 CPU/IO 阻塞操作，通过 asyncio.to_thread 放进线程池，
    避免阻塞 FastAPI 事件循环。
    """

    def __init__(self):
        self.parser = parser
        self.chunker = chunker
        self.embedding = embedding_service

    async def ingest_document(self, db: AsyncSession, document_id: int) -> Document:
        """对一个已入库的 Document 记录执行完整入库管线。

        Args:
            db: 异步数据库会话
            document_id: documents 表主键

        Returns:
            更新后的 Document（total_chunks / status 已刷新）

        Raises:
            Exception: 解析/向量化失败时向上抛出（Document.status 会被置为 error）
        """
        doc = await db.get(Document, document_id)
        if doc is None:
            raise ValueError(f"文档 {document_id} 不存在")

        # 标记开始处理
        doc.status = "parsing"
        await db.commit()

        try:
            # 1. 解析 + 分片（同步阻塞，丢线程池）
            blocks, chunks = await asyncio.to_thread(
                self._parse_and_chunk, doc.file_path, doc.id
            )

            existing_chunk_ids = [
                row[0]
                for row in (
                    await db.execute(select(Chunk.id).where(Chunk.document_id == doc.id))
                ).all()
            ]

            if not chunks:
                # F23：扫描版 PDF / 纯图片文档解析不出文本时，必须是 error。
                # 旧实现置 ready + total_chunks=0，上层看到「成功」却检索不到任何内容。
                raise EmptyDocumentError(
                    f"文档 {doc.id} 未解析出任何文本内容"
                    f"（扫描版 PDF 可能需要 OCR）"
                )

            # 2. 向量化（BGE lazy load，首次调用会下载模型）
            doc.status = "embedding"
            await db.commit()
            texts = [c.content for c in chunks]
            embeddings = await asyncio.to_thread(self.embedding.embed_texts, texts)

            # 3. 写入 chunks 表（含 pgvector 向量）
            orm_chunks = []
            for chunk, vec in zip(chunks, embeddings):
                orm = Chunk(
                    document_id=doc.id,
                    tenant_id=doc.tenant_id,
                    owner_id=doc.owner_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=vec,
                    metadata_=chunk.metadata,
                    token_count=chunk.token_count,
                )
                db.add(orm)
                orm_chunks.append(orm)

            # 4. 替换旧版本分片；先完成解析/向量化，失败时旧版本仍可用
            if existing_chunk_ids:
                await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
            doc.total_chunks = len(chunks)
            doc.title = doc.title or Path(doc.filename).stem
            doc.status = "ready"
            await db.commit()

            # 5. 增量更新 BM25 索引（首次会先全量加载现有 chunks）
            # F16：删旧 + 加新合并到一次索引锁、一次快照写入，避免同一文档变更
            # 触发两次 O(索引规模) 的 JSONB 序列化与写库。
            await retriever.update_chunks(
                existing_chunk_ids,
                [
                    {
                        "chunk_id": c.id,
                        "content": c.content,
                        "tenant_id": c.tenant_id,
                        "owner_id": c.owner_id,
                        # F29：BM25 过滤属性（与向量侧 Document/metadata 条件同源）
                        "document_id": doc.id,
                        "file_type": getattr(doc, "file_type", "") or "",
                        "metadata": getattr(c, "metadata_", None) or {},
                    }
                    for c in orm_chunks
                ],
                db,
            )
            logger.info(f"文档 {doc.id} 入库完成，共 {len(chunks)} 个分片")
            return doc

        except Exception:
            # 记录失败状态后继续抛出，由调用方决定如何响应
            logger.exception(f"文档 {doc.id} 入库失败")
            try:
                doc.status = "error"
                await db.commit()
            except Exception:
                logger.exception("回写 error 状态失败")
            raise

    def _parse_and_chunk(self, file_path: str, document_id: int):
        """同步执行：解析文件 + PII 脱敏 + 注入标记 + 分片。"""
        blocks = []
        for parsed in self.parser.parse(file_path):
            redaction = redact_pii(parsed.content)
            metadata = dict(parsed.metadata)
            metadata["pii_redacted"] = redaction.redacted
            if redaction.redacted:
                metadata["pii_types"] = list(redaction.findings)
            injection_hits = detect_prompt_injection(redaction.text)
            metadata["untrusted_instructions_detected"] = bool(injection_hits)
            if injection_hits:
                metadata["injection_patterns"] = list(injection_hits)
            blocks.append({
                "content": redaction.text,
                "metadata": metadata,
            })
        chunks = self.chunker.chunk_blocks(blocks, document_id=document_id)
        return blocks, chunks


# 全局单例
ingestion_service = IngestionService()
