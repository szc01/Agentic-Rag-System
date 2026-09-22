"""Alembic 环境配置（Postgres / SQLAlchemy 2.x）

两个刻意的选择：

1. **连接串从 app.config.settings 读**，不写进 alembic.ini。
   用 `sync_database_url`（psycopg2）而不是 `database_url`（asyncpg）——迁移是
   短时的离线任务，没必要为此引入 async 引擎与事件循环。这样 .env 仍然是唯一
   的连接串来源，不会出现「ini 和 .env 各写一份、改一处忘一处」。

2. **支持离线模式**（`alembic upgrade head --sql`）。
   本机/CI 没有可连的 Postgres 时，仍能生成完整 DDL 做人工审查或交给 DBA 执行。
   `run_migrations_offline()` 里不创建引擎，只把 URL 交给 context。
"""
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# 把 app 包与 ORM 模型都导入，target_metadata 才能反映真实表结构
import app.models  # noqa: F401  注册全部 ORM 模型到 Base.metadata
from app.config import settings
from app.database import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# autogenerate 的比对基准
target_metadata = Base.metadata

# 用 settings 里的同步连接串覆盖 ini 中的占位（ini 里不写 url，避免双份配置）
config.set_main_option("sqlalchemy.url", settings.sync_database_url)


def run_migrations_offline() -> None:
    """离线模式：不连库，把迁移渲染成 SQL 输出。"""
    context.configure(
        url=settings.sync_database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """在线模式：连库执行迁移。"""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
