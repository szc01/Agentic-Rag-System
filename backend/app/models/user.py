"""用户 ORM 模型（JWT 鉴权用）"""
from datetime import datetime

from sqlalchemy import String, Boolean, DateTime, Integer
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from app.database import Base


class User(Base):
    """系统用户（本地账号，密码只存 bcrypt 哈希，不存明文）"""
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True, comment="登录名"
    )
    tenant_id: Mapped[str] = mapped_column(
        String(64), default="default", server_default="default", index=True,
        comment="租户 ID",
    )
    password_hash: Mapped[str] = mapped_column(
        String(128), nullable=False, comment="bcrypt 哈希（hash_password 生成）"
    )
    # 默认最低权限角色：忘记显式传 role 的建用户代码不能静默产出管理员
    # server_default 让裸 SQL INSERT 也拿到 analyst（create_all 不会给既有表加默认值，
    # 由 ensure_schema 里的 ALTER ... SET DEFAULT 补齐）
    # 角色语义：superadmin = 平台级（可操作全租户运维接口 bm25_*）；
    #           admin = 租户级（仅本租户数据 + 本租户入库任务恢复）；
    #           analyst = 仅本人数据，运维接口一律 403。
    role: Mapped[str] = mapped_column(
        String(20), default="analyst", server_default="analyst",
        comment="角色: superadmin / admin / analyst",
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true",
        comment="是否启用（停用后无法登录）",
    )
    # 令牌版本号：签发时写进 JWT 的 pv 声明，改密时 +1，使旧令牌立即失效
    # （JWT 无状态，没有这个字段就只能等 24h 过期）
    token_version: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", comment="令牌版本（改密码 +1，旧令牌作废）"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    def __repr__(self):
        return f"<User(id={self.id}, username='{self.username}', role={self.role})>"
