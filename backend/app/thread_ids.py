"""会话 ID 的校验与命名空间拼接（REST 与 MCP 共用同一套规则）。

## 为什么必须集中在一处

`thread_id` 是客户端可以随便传的字符串，它会被直接当成 LangGraph checkpointer
的 thread key。只要两个入口各自拼前缀（或者只有一个入口拼），就会出现：

  · REST 侧裸传 → 任何已登录用户猜到别人的 thread_id 就能读到对方对话历史；
  · MCP 侧加前缀、REST 侧不加 → 同一会话在两个入口下变成两个 key，多轮断裂；
  · 前缀里混入 `:` → `"tenant:u1:x"` 与 `"tenant:u1:x:y"` 这类拼接可被构造歧义。

因此规则只有这样一份：**key = 租户 + 用户 + 原始 thread_id**，且原始 id 不允许
出现分隔符 `:`。校验放在入口（Pydantic pattern / MCP ToolError），拼接放在
graph 层（唯一写 checkpointer 的地方）。
"""
from __future__ import annotations

import re

# 只允许字母、数字、点、下划线、连字符；长度上限与 MCP 工具入参一致
THREAD_ID_PATTERN = r"^[A-Za-z0-9._-]{1,128}$"
MAX_THREAD_ID_CHARS = 128

# 匿名主体（本地演示 / stdio 传输 / 无法确认身份时的演示态）
ANONYMOUS_PRINCIPAL = "anonymous"

_THREAD_ID_RE = re.compile(THREAD_ID_PATTERN)
_UNSAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]")

# 错误信息保持固定文案：调用方（尤其是模型）读到后能直接自我修正
_VALIDATION_MESSAGE = "thread_id 仅允许字母、数字、点、下划线、连字符，长度 1-128"


def validate_thread_id(thread_id: str) -> None:
    """校验原始 thread_id，不合法抛 ValueError（信息固定，不泄露内部结构）。"""
    if not isinstance(thread_id, str) or _THREAD_ID_RE.fullmatch(thread_id) is None:
        raise ValueError(_VALIDATION_MESSAGE)


def _scope_field(access_scope, name: str, default=None):
    """兼容 dict / AccessScope（有 to_dict）/ None 三种入参形态。"""
    if access_scope is None:
        return default
    if isinstance(access_scope, dict):
        return access_scope.get(name, default)
    if hasattr(access_scope, "to_dict"):
        return access_scope.to_dict().get(name, default)
    return getattr(access_scope, name, default)


def scoped_thread_id(thread_id: str, access_scope) -> str:
    """校验并拼接 checkpointer 的 thread key：``<principal>:<raw_id>``。

    principal 的两种形态：
      · ``anonymous``                    —— demo_mode（鉴权关闭）或拿不到 owner_id；
      · ``<tenant>:u<owner_id>``         —— 已认证主体，租户段做字符净化。

    **这里会做 validate**，不是可选的「入口已经校验过了所以跳过」：
    拼接结果就是最终写进 checkpointer 的 key，而 graph 是唯一写 checkpointer 的地方。
    直接调用 `run_agentic_query` / `_invoke_graph` / `run_agentic_query_stream` 的路径
    （脚本、内部编排、将来新增的入口）没有任何别的闸门，一旦这里不校验，含 `:` 或
    换行的字符串会原样变成 key —— 既破坏命名空间结构，又能靠构造分隔符去撞别人的
    会话。入口层（REST pattern → 422 / MCP validate → ToolError）是"更早、更友好"的
    提示，不是唯一防线。

    Raises:
        ValueError: thread_id 不是 1-128 位 [A-Za-z0-9._-]。
    """
    validate_thread_id(thread_id)

    demo_mode = bool(_scope_field(access_scope, "demo_mode", False))
    owner_id = _scope_field(access_scope, "owner_id", None)

    if demo_mode or owner_id is None:
        principal = ANONYMOUS_PRINCIPAL
    else:
        tenant = str(_scope_field(access_scope, "tenant_id", "default") or "default")
        tenant = _UNSAFE_SEGMENT_RE.sub("_", tenant)
        principal = f"{tenant}:u{int(owner_id)}"

    return f"{principal}:{thread_id}"
