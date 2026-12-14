"""校验 alembic 迁移与 ORM 模型是否一致（不需要可连的 Postgres）。

## 为什么用「离线 DDL 比对」

本机没有可连的 Postgres（5432 未监听），没法真的 `alembic upgrade head`。但
`alembic upgrade head --sql` 的**离线模式**不需要连接数据库，就能把迁移渲染成
完整 DDL —— 这足以回答最关键的那个问题：**迁移写出来的表结构，和 ORM 模型
声称的表结构是不是同一份？** 迁移一旦与模型漂移，生产库和开发库就会长出不同的
表，而这正是「无 alembic 迁移」被列为未完成项的原因。

## 校验内容

1. `alembic heads` 只有一个 head（多 head 会让 `upgrade head` 直接报错）；
2. 迁移链可读（`alembic history` 非空）；
3. 离线 DDL 里的表名集合 == Base.metadata 的表名集合（多表 / 少表都算错）；
4. 每张表的列名集合一致；
5. 每张表的列类型一致（两侧都归一化到 PG 方言名后比较）；
6. metadata 里的每个索引都出现在 DDL 里，且唯一性标注正确。

用法：`python scripts/verify_alembic_schema.py`
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BACKEND = REPO / "backend"
PY = REPO / ".venv" / "Scripts" / "python.exe"

if not PY.exists():  # 换机器时的兜底
    PY = Path(sys.executable)

# alembic 自己管理的版本表，不属于业务 schema，比对时排除
_ALEMBIC_INTERNAL_TABLES = {"alembic_version"}

# 归一化目标：统一用 Postgres 方言里的类型名，抹平「SQLAlchemy 类名」与「DDL 关键字」的差异
_SA_TYPE_TO_PG = {
    "String": "VARCHAR",
    "VARCHAR": "VARCHAR",
    "Text": "TEXT",
    "TEXT": "TEXT",
    "Integer": "INTEGER",
    "INTEGER": "INTEGER",
    "Serial": "INTEGER",
    "SERIAL": "INTEGER",
    "Float": "FLOAT",
    "FLOAT": "FLOAT",
    "DOUBLE PRECISION": "FLOAT",
    "Boolean": "BOOLEAN",
    "BOOLEAN": "BOOLEAN",
    "DateTime": "TIMESTAMP",
    "TIMESTAMP": "TIMESTAMP",
    "JSONB": "JSONB",
    "JSON": "JSON",
    "Vector": "VECTOR",
    "VECTOR": "VECTOR",
}

# 注意顺序：JSONB 必须在 JSON 之前判断，否则 "JSON" in "JSONB" 会先命中
_DDL_TYPE_PATTERNS = [
    "JSONB", "VECTOR", "DOUBLE PRECISION", "SERIAL", "TIMESTAMP",
    "VARCHAR", "TEXT", "BOOLEAN", "FLOAT", "INTEGER", "JSON",
]

_ok = 0
_fail = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok, _fail
    if cond:
        _ok += 1
        print(f"  [PASS] {label}")
    else:
        _fail += 1
        print(f"  [FAIL] {label}" + (f"\n         {detail}" if detail else ""))


def alembic(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(PY), "-m", "alembic", *args],
        cwd=str(BACKEND), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180,
    )


def offline_ddl() -> str:
    proc = alembic("upgrade", "head", "--sql")
    if proc.returncode != 0:
        raise SystemExit(
            "离线 DDL 生成失败（迁移有语法/导入问题）：\n"
            + proc.stdout[-2000:] + "\n" + proc.stderr[-3000:]
        )
    return proc.stdout


# ── DDL 侧解析 ─────────────────────────────────────────────

_CREATE_TABLE = re.compile(r"CREATE TABLE (\w+) \((.*?)\n\);", re.DOTALL)
_CONSTRAINT_LINE = re.compile(
    r"^(PRIMARY KEY|FOREIGN KEY|UNIQUE|CONSTRAINT|CHECK)\b", re.IGNORECASE
)


def ddl_type_to_pg(decl: str) -> str:
    upper = decl.upper()
    for pat in _DDL_TYPE_PATTERNS:
        if pat in upper:
            return _SA_TYPE_TO_PG[pat]
    return upper.split()[0] if upper.split() else "?"


def parse_ddl_tables(ddl: str) -> tuple[dict[str, dict[str, str]], dict[str, bool]]:
    """→ ({表: {列: PG类型}}, {索引名: 是否唯一})"""
    tables: dict[str, dict[str, str]] = {}
    for name, body in _CREATE_TABLE.findall(ddl):
        if name in _ALEMBIC_INTERNAL_TABLES:
            continue
        cols: dict[str, str] = {}
        for raw in body.split("\n"):
            line = raw.strip().rstrip(",")
            if not line or _CONSTRAINT_LINE.match(line):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                cols[parts[0].strip('"')] = ddl_type_to_pg(parts[1])
        tables[name] = cols

    # Incremental Alembic revisions use ALTER TABLE ADD COLUMN.  Offline DDL
    # contains both CREATE and ALTER, so merge the latter before comparing.
    for table_name, column_name, decl in re.findall(
        r"ALTER TABLE (\w+) ADD COLUMN (?:IF NOT EXISTS )?(\w+) ([^;]+);",
        ddl,
    ):
        tables.setdefault(table_name, {})[column_name] = ddl_type_to_pg(decl)

    indexes: dict[str, bool] = {}
    for m in re.finditer(r"CREATE (UNIQUE )?INDEX (?:IF NOT EXISTS )?(\w+)", ddl):
        indexes[m.group(2)] = bool(m.group(1))
    return tables, indexes


# ── ORM 侧解析 ─────────────────────────────────────────────

def orm_schema() -> tuple[dict[str, dict[str, str]], dict[str, bool]]:
    sys.path.insert(0, str(BACKEND))
    import app.models  # noqa: F401
    from app.database import Base

    tables: dict[str, dict[str, str]] = {}
    for name, table in Base.metadata.tables.items():
        cols = {}
        for col in table.columns:
            sa_name = type(col.type).__name__
            cols[col.name] = _SA_TYPE_TO_PG.get(sa_name, sa_name.upper())
        tables[name] = cols

    indexes: dict[str, bool] = {}
    for table in Base.metadata.tables.values():
        for idx in table.indexes:
            indexes[idx.name] = bool(idx.unique)
    return tables, indexes


# ── 主流程 ─────────────────────────────────────────────────

def main() -> int:
    print("=== 1. alembic 迁移链健康度 ===")
    heads = alembic("heads")
    head_lines = [ln for ln in heads.stdout.splitlines() if ln.strip()]
    check("alembic heads 只有一个 head（多 head 会让 upgrade head 失败）",
          heads.returncode == 0 and len(head_lines) == 1,
          f"rc={heads.returncode} heads={head_lines} {heads.stderr[-400:]}")

    hist = alembic("history")
    check("alembic history 可读且含初始版本 0001",
          hist.returncode == 0 and "0001" in hist.stdout,
          f"rc={hist.returncode} out={hist.stdout[:300]}")

    print()
    print("=== 2. 离线 DDL 生成（不需要可连的 Postgres）===")
    ddl = offline_ddl()
    check("离线模式可生成完整 DDL", "CREATE TABLE" in ddl)
    check("DDL 里包含 HNSW 向量索引",
          "ix_chunks_embedding_hnsw" in ddl and "hnsw" in ddl.lower())

    print()
    print("=== 3. 表 / 列 / 类型一致性 ===")
    ddl_tables, ddl_indexes = parse_ddl_tables(ddl)
    orm_tables, orm_indexes = orm_schema()

    check(f"表集合一致（迁移 {len(ddl_tables)} 张 / 模型 {len(orm_tables)} 张）",
          set(ddl_tables) == set(orm_tables),
          f"仅迁移有: {sorted(set(ddl_tables) - set(orm_tables))}；"
          f"仅模型有: {sorted(set(orm_tables) - set(ddl_tables))}")

    for name in sorted(set(ddl_tables) & set(orm_tables)):
        ddl_cols, orm_cols = ddl_tables[name], orm_tables[name]
        check(f"{name}: 列集合一致", set(ddl_cols) == set(orm_cols),
              f"仅迁移有 {sorted(set(ddl_cols) - set(orm_cols))}；"
              f"仅模型有 {sorted(set(orm_cols) - set(ddl_cols))}")
        mismatched = {
            c: (ddl_cols[c], orm_cols[c])
            for c in set(ddl_cols) & set(orm_cols)
            if ddl_cols[c] != orm_cols[c]
        }
        check(f"{name}: 列类型一致", not mismatched, f"类型不符（迁移 vs 模型）: {mismatched}")

    print()
    print("=== 4. 索引一致性 ===")
    for idx_name in sorted(orm_indexes):
        check(f"DDL 含索引 {idx_name}", idx_name in ddl_indexes)
        if idx_name in ddl_indexes:
            check(f"{idx_name} 唯一性标注一致（模型={orm_indexes[idx_name]}）",
                  ddl_indexes[idx_name] == orm_indexes[idx_name])

    total = _ok + _fail
    print()
    print(f"结论：{_ok}/{total} 项通过")
    if _fail:
        print(f"（{_fail} 项未通过，见上方 [FAIL]）")
    return 1 if _fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
