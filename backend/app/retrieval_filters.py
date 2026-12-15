"""F29：检索元数据过滤模型（REST / SSE / Agentic / 报告 / MCP 共用）。

设计边界：
  - 过滤条件只做**收窄**：始终与 ``AccessScope`` 取 AND，任何字段都不能放宽
    租户/所有者边界；
  - ``None``、空列表、空字典都表示「不施加该维度约束」；
  - 校验失败统一抛 ``ValueError``（Pydantic 的 ``ValidationError`` 是它的子类），
    由 API 层转 422、MCP 层转 ``ToolError``；
  - 检索侧对缺失属性的 chunk 一律按「不匹配」处理（fail-closed）。
"""
from __future__ import annotations

import json
from functools import cached_property
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

# 允许的文件类型（规范化后）；markdown/htm 是 md/html 的别名，匹配时互通。
ALLOWED_FILE_TYPES = frozenset({"pdf", "docx", "md", "markdown", "txt", "html", "htm"})
FILE_TYPE_ALIASES: dict[str, frozenset[str]] = {
    "md": frozenset({"md", "markdown"}),
    "markdown": frozenset({"md", "markdown"}),
    "html": frozenset({"html", "htm"}),
    "htm": frozenset({"html", "htm"}),
}

ALLOWED_METADATA_KEYS = frozenset(
    {"source_type", "is_table", "is_code", "is_heading", "page_num", "section"}
)
BOOL_METADATA_KEYS = frozenset({"is_table", "is_code", "is_heading"})
INT_METADATA_KEYS = frozenset({"page_num"})
STRING_METADATA_KEYS = frozenset({"source_type", "section"})

MAX_DOCUMENT_IDS = 50
MAX_FILE_TYPES = 10
MAX_METADATA_KEYS = 5
MAX_METADATA_STRING_CHARS = 200


def normalize_file_type(value: str) -> str:
    """去首尾空白、转小写、去掉可选前导 ``.``。"""
    return str(value).strip().lower().lstrip(".")


def expanded_file_types(values: list[str] | None) -> frozenset[str] | None:
    """把规范化后的类型展开成数据库实际可能存储的取值集合（md/markdown 等）。"""
    if not values:
        return None
    expanded: set[str] = set()
    for item in values:
        expanded.update(FILE_TYPE_ALIASES.get(item, frozenset({item})))
    return frozenset(expanded)


def sanitize_metadata(metadata: Any) -> dict[str, Any]:
    """只保留白名单键与合法标量值，供 BM25 索引/快照存储。

    目的有两个：快照必须能 JSON 序列化；BM25 的精确匹配语义要与
    ``RetrievalFilters`` 的校验口径一致（非法/缺失值一律丢弃，fail-closed）。
    """
    if not isinstance(metadata, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if key not in ALLOWED_METADATA_KEYS:
            continue
        if key in BOOL_METADATA_KEYS:
            if isinstance(value, bool):
                cleaned[key] = value
        elif key in INT_METADATA_KEYS:
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                cleaned[key] = value
        elif isinstance(value, str) and value.strip():
            cleaned[key] = value.strip()
    return cleaned


def _validate_document_ids(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError("document_ids 必须是整数列表")
    cleaned: list[int] = []
    seen: set[int] = set()
    for item in value:
        # bool 是 int 的子类，必须显式排除，否则 True 会被当成 1
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError("document_ids 的每一项都必须是正整数")
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
    if len(cleaned) > MAX_DOCUMENT_IDS:
        raise ValueError(f"document_ids 去重后最多 {MAX_DOCUMENT_IDS} 个")
    return cleaned or None


def _validate_file_types(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError("file_types 必须是字符串列表")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise ValueError("file_types 的每一项都必须是字符串")
        normalized = normalize_file_type(item)
        if not normalized:
            raise ValueError("file_types 不能包含空字符串")
        if normalized not in ALLOWED_FILE_TYPES:
            allowed = "/".join(sorted(ALLOWED_FILE_TYPES))
            raise ValueError(f"不支持的 file_type: {normalized}（允许 {allowed}）")
        if normalized not in seen:
            seen.add(normalized)
            cleaned.append(normalized)
    if len(cleaned) > MAX_FILE_TYPES:
        raise ValueError(f"file_types 去重后最多 {MAX_FILE_TYPES} 个")
    return cleaned or None


def _validate_metadata(value: Any) -> dict[str, str | int | bool] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("metadata 必须是对象")
    cleaned: dict[str, str | int | bool] = {}
    for key, item in value.items():
        if not isinstance(key, str) or key not in ALLOWED_METADATA_KEYS:
            allowed = ", ".join(sorted(ALLOWED_METADATA_KEYS))
            raise ValueError(f"不支持的 metadata 键: {key!r}（允许 {allowed}）")
        if key in BOOL_METADATA_KEYS:
            if not isinstance(item, bool):
                raise ValueError(f"metadata.{key} 必须是布尔值")
        elif key in INT_METADATA_KEYS:
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise ValueError(f"metadata.{key} 必须是正整数")
        else:  # STRING_METADATA_KEYS
            if not isinstance(item, str):
                raise ValueError(f"metadata.{key} 必须是字符串")
            item = item.strip()
            if not item:
                raise ValueError(f"metadata.{key} 不能为空")
            if len(item) > MAX_METADATA_STRING_CHARS:
                raise ValueError(
                    f"metadata.{key} 长度不能超过 {MAX_METADATA_STRING_CHARS} 字符"
                )
        cleaned[key] = item
    if len(cleaned) > MAX_METADATA_KEYS:
        raise ValueError(f"metadata 最多 {MAX_METADATA_KEYS} 个键")
    return cleaned or None


class RetrievalFilters(BaseModel):
    """检索过滤条件：多个维度之间为 AND，单个维度内为 OR。"""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[int] | None = None
    file_types: list[str] | None = None
    metadata: dict[str, str | int | bool] | None = None

    @field_validator("document_ids", mode="before")
    @classmethod
    def _check_document_ids(cls, value: Any) -> list[int] | None:
        return _validate_document_ids(value)

    @field_validator("file_types", mode="before")
    @classmethod
    def _check_file_types(cls, value: Any) -> list[str] | None:
        return _validate_file_types(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def _check_metadata(cls, value: Any) -> dict[str, str | int | bool] | None:
        return _validate_metadata(value)

    @property
    def is_empty(self) -> bool:
        return not self.document_ids and not self.file_types and not self.metadata

    @cached_property
    def document_id_set(self) -> frozenset[int] | None:
        return frozenset(self.document_ids) if self.document_ids else None

    @cached_property
    def file_type_set(self) -> frozenset[str] | None:
        return expanded_file_types(self.file_types)

    def to_state(self) -> dict[str, Any] | None:
        """转成可放进 GraphState / Report.stats 的纯字典；空条件返回 None。"""
        if self.is_empty:
            return None
        return self.model_dump(exclude_none=True)

    def matches(
        self,
        *,
        document_id: int | None,
        file_type: str | None,
        metadata: Any,
    ) -> bool:
        """单条 chunk 是否满足全部过滤条件；属性缺失按不匹配处理（fail-closed）。"""
        document_ids = self.document_id_set
        if document_ids is not None:
            if document_id is None:
                return False
            try:
                normalized_document_id = int(document_id)
            except (TypeError, ValueError):
                return False
            if normalized_document_id not in document_ids:
                return False

        file_types = self.file_type_set
        if file_types is not None:
            if not file_type:
                return False
            if normalize_file_type(file_type) not in file_types:
                return False

        if self.metadata:
            if not isinstance(metadata, dict):
                return False
            for key, expected in self.metadata.items():
                if key not in metadata:
                    return False
                actual = metadata[key]
                if isinstance(expected, bool):
                    if not isinstance(actual, bool) or actual is not expected:
                        return False
                elif isinstance(expected, int):
                    if isinstance(actual, bool) or not isinstance(actual, int):
                        return False
                    if actual != expected:
                        return False
                else:
                    if not isinstance(actual, str) or actual != expected:
                        return False
        return True


def coerce_filters(value: RetrievalFilters | dict[str, Any] | None) -> RetrievalFilters | None:
    """把模型/字典统一成 ``RetrievalFilters``；空条件归一化成 ``None``。

    直接调用检索函数时，非法输入抛 ``ValueError``（Pydantic ValidationError 的子类）。
    """
    if value is None:
        return None
    filters = value if isinstance(value, RetrievalFilters) else RetrievalFilters.model_validate(value)
    return None if filters.is_empty else filters


def parse_filters_param(raw: str | None) -> RetrievalFilters | None:
    """解析 GET 查询参数里的 JSON 字符串；空串/``null``/``{}`` 视为无约束。"""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"filters 不是合法 JSON: {exc.msg}") from exc
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError("filters 必须是 JSON 对象")
    return coerce_filters(payload)
