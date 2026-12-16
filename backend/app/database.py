"""异步 SQLAlchemy 数据库引擎与 Session 管理"""
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


# 异步引擎（asyncpg 驱动）
engine = create_async_engine(
    settings.database_url,
    echo=settings.db_echo,  # 由 DB_ECHO 控制；生产必须 false（默认 false）
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)

# 异步 Session 工厂
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类"""
    pass


async def get_db() -> AsyncSession:
    """FastAPI 依赖注入：获取数据库会话"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def ensure_schema() -> None:
    """建表 + 建 pgvector HNSW 向量索引（幂等）。

    供应用启动（lifespan）与脚本复用。
    本函数自己 import app.models 把 ORM 模型注册到 Base.metadata，
    否则 create_all 不会建出 chunks / users 等表，后面的 ALTER 也会失败。
    """
    import app.models  # noqa: F401  注册全部 ORM 模型，勿删（放在函数内避免循环导入）

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # pgvector HNSW 向量索引（幂等；chunks 表由 create_all 建好后再建索引，
        # 故不放 init-db.sql——那里执行时表还不存在）
        await conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        ))
        # Day 9 Task 4: BM25 索引状态表（JSONB 快照，单行）
        await conn.execute(text(
            "CREATE TABLE IF NOT EXISTS bm25_index_state ("
            "  singleton_id VARCHAR(20) PRIMARY KEY DEFAULT 'singleton',"
            "  state JSONB NOT NULL DEFAULT '{}'::jsonb,"
            "  chunk_count INTEGER NOT NULL DEFAULT 0,"
            "  total_tokens INTEGER NOT NULL DEFAULT 0,"
            "  schema_version INTEGER NOT NULL DEFAULT 1,"
            "  saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
            ")"
        ))
        # query_logs 增量列（幂等）：早期版本的 query_logs 表可能已存在，
        # create_all 不会给既有表加列，这里用 ALTER 补上新增字段。
        await conn.execute(text(
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS "
            "use_agentic BOOLEAN NOT NULL DEFAULT FALSE"
        ))
        await conn.execute(text(
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS "
            "status VARCHAR(20) NOT NULL DEFAULT 'success'"
        ))
        await conn.execute(text(
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS error TEXT"
        ))
        # users 表增量列（幂等）：令牌版本号。改密后 +1，使旧令牌立即失效
        # （create_all 不会给既有表加列，沿用 query_logs 的同款 ALTER 补列方式）。
        await conn.execute(text(
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS "
            "token_version INTEGER NOT NULL DEFAULT 0"
        ))
        # role 的库级默认值对齐模型（最小权限：analyst），裸 SQL 插入不再需要显式给 role
        await conn.execute(text(
            "ALTER TABLE users ALTER COLUMN role SET DEFAULT 'analyst'"
        ))
        # ── tenant/owner isolation + idempotent ingestion ──────────────
        for statement in (
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(64) NOT NULL DEFAULT 'default'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(64) NOT NULL DEFAULT 'default'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS owner_id INTEGER",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash VARCHAR(64) NOT NULL DEFAULT ''",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(64) NOT NULL DEFAULT 'default'",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS owner_id INTEGER",
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(64) NOT NULL DEFAULT 'default'",
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS owner_id INTEGER",
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS prompt_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS completion_tokens INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE query_logs ADD COLUMN IF NOT EXISTS estimated_cost_cny DOUBLE PRECISION NOT NULL DEFAULT 0",
            "ALTER TABLE reports ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(64) NOT NULL DEFAULT 'default'",
            "ALTER TABLE reports ADD COLUMN IF NOT EXISTS owner_id INTEGER",
            "CREATE TABLE IF NOT EXISTS ingestion_jobs ("
            " id SERIAL PRIMARY KEY,"
            " document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,"
            " status VARCHAR(20) NOT NULL DEFAULT 'queued',"
            " attempts INTEGER NOT NULL DEFAULT 0,"
            " max_attempts INTEGER NOT NULL DEFAULT 3,"
            " error TEXT,"
            " created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,"
            " updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
            ")",
            "CREATE INDEX IF NOT EXISTS ix_users_tenant_id ON users(tenant_id)",
            "CREATE INDEX IF NOT EXISTS ix_documents_tenant_id ON documents(tenant_id)",
            "CREATE INDEX IF NOT EXISTS ix_documents_owner_id ON documents(owner_id)",
            "CREATE INDEX IF NOT EXISTS ix_documents_content_hash ON documents(content_hash)",
            "CREATE INDEX IF NOT EXISTS ix_chunks_tenant_id ON chunks(tenant_id)",
            "CREATE INDEX IF NOT EXISTS ix_chunks_owner_id ON chunks(owner_id)",
            "CREATE INDEX IF NOT EXISTS ix_query_logs_tenant_id ON query_logs(tenant_id)",
            "CREATE INDEX IF NOT EXISTS ix_query_logs_owner_id ON query_logs(owner_id)",
            "CREATE INDEX IF NOT EXISTS ix_reports_tenant_id ON reports(tenant_id)",
            "CREATE INDEX IF NOT EXISTS ix_reports_owner_id ON reports(owner_id)",
            "CREATE INDEX IF NOT EXISTS ix_ingestion_jobs_document_id ON ingestion_jobs(document_id)",
            "CREATE INDEX IF NOT EXISTS ix_ingestion_jobs_status ON ingestion_jobs(status)",
        ):
            await conn.execute(text(statement))
        await conn.execute(text(
            "UPDATE chunks c SET tenant_id = d.tenant_id, owner_id = d.owner_id "
            "FROM documents d WHERE c.document_id = d.id "
            "AND (c.tenant_id = 'default' OR c.owner_id IS NULL)"
        ))
