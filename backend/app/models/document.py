"""文档 ORM 模型"""
from sqlalchemy import String, Text, DateTime, Integer, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.database import Base

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # 仅类型检查时导入，避免 ORM 模型循环引用
    from app.models.chunk import Chunk


class Document(Base):
    """上传的原始文档（PDF / Word / Markdown 等）"""
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(
        String(64), default="default", server_default="default", index=True,
        comment="租户 ID",
    )
    owner_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True,
        comment="上传者用户 ID；NULL 表示本地演示/系统导入",
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False, comment="原始文件名")
    file_path: Mapped[str] = mapped_column(String(500), nullable=False, comment="存储路径")
    file_type: Mapped[str] = mapped_column(String(20), nullable=False, comment="文件类型: pdf/docx/md/txt")
    file_size: Mapped[int] = mapped_column(Integer, default=0, comment="文件大小(bytes)")
    title: Mapped[str] = mapped_column(String(500), default="", comment="文档标题（从内容提取）")
    summary: Mapped[str] = mapped_column(Text, default="", comment="文档摘要")
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, comment="分片总数")
    content_hash: Mapped[str] = mapped_column(
        String(64), default="", server_default="", index=True, comment="SHA-256 内容指纹"
    )
    version: Mapped[int] = mapped_column(
        Integer, default=1, server_default="1", comment="文档版本号"
    )
    status: Mapped[str] = mapped_column(
        String(20),
        default="uploaded",
        comment="状态: uploaded/parsed/embedded/ready/error",
    )
    created_at: Mapped[DateTime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[DateTime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # 关联
    chunks: Mapped[list["Chunk"]] = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Document(id={self.id}, filename='{self.filename}', status='{self.status}')>"
