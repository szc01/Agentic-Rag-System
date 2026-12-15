"""多轮对话历史：脱敏清洗、裁剪、格式化"""
from __future__ import annotations

from typing import Optional
from app.security_guard import detect_prompt_injection, redact_pii


def _int_setting(name: str, default: int) -> int:
    """读取配置里的整数上限（调用时读，便于测试 monkeypatch settings）。"""
    from app.config import settings

    try:
        return int(getattr(settings, name, default))
    except (TypeError, ValueError):
        return default


def trim_history(
    history,
    *,
    max_messages: int | None = None,
    max_chars_per_message: int | None = None,
    max_total_chars: int | None = None,
) -> list[dict]:
    """把任意历史裁剪成有界列表，保证 checkpointer 与 prompt 都不会无界增长。

    规则（顺序固定）：
      1. 只保留 user/assistant，统一成 ``{"role", "content"}``；
      2. 单条 content 截断到 ``max_chars_per_message``；
      3. 只保留最后 ``max_messages`` 条（最新优先）；
      4. 从最新往最旧按 ``max_total_chars`` 预算收束：预算不足时截断边界消息
         的**尾部**（离当前最近的部分）或直接停止加入更旧消息；
      5. 输出保持时间顺序（旧 → 新）。

    不做脱敏/注入清洗——那是 ``normalize_history`` 的职责；checkpointer 写回时
    用本函数，避免把已存储的问答内容再改写一遍。
    """
    if max_messages is None:
        max_messages = _int_setting("history_max_messages", 8)
    if max_chars_per_message is None:
        max_chars_per_message = _int_setting("history_max_chars_per_message", 2000)
    if max_total_chars is None:
        max_total_chars = _int_setting("history_max_total_chars", 8000)

    items: list[dict] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
        else:
            role = getattr(item, "role", "user")
            content = getattr(item, "content", "")
        if role not in ("user", "assistant"):
            continue
        text = str(content)
        if max_chars_per_message > 0 and len(text) > max_chars_per_message:
            text = text[:max_chars_per_message]
        if text:
            items.append({"role": role, "content": text})

    # 只保留最近 N 条
    if max_messages > 0:
        items = items[-max_messages:]
    elif max_messages == 0:
        return []

    if max_total_chars <= 0:
        return []

    kept: list[dict] = []
    used = 0
    for item in reversed(items):  # 最新 → 最旧
        remaining = max_total_chars - used
        if remaining <= 0:
            break
        text = item["content"]
        if len(text) > remaining:
            # 预算不够：保留这条消息离当前最近的尾部，然后停止（更旧的全部丢弃）
            kept.append({"role": item["role"], "content": text[-remaining:]})
            break
        kept.append(item)
        used += len(text)

    kept.reverse()
    return kept


def normalize_history(history) -> list[dict]:
    """把 Pydantic ChatMessage / dict / 任意带 role+content 的对象统一为 [{"role", "content"}]。

    兼容 API 层传下来的 ChatMessage 列表，也兼容图状态里的纯 dict 列表。
    先做 PII 脱敏与注入清洗，再按配置裁剪到有界长度。
    """
    if not history:
        return []

    normalized = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
        else:
            role = getattr(item, "role", "user")
            content = getattr(item, "content", "")
        if role not in ("user", "assistant"):
            continue
        content = redact_pii(str(content)).text
        if detect_prompt_injection(content):
            content = "[已移除可疑指令内容]"
        if content:
            normalized.append({"role": role, "content": content})
    return trim_history(normalized)


def format_history(history, max_turns: int = 4) -> str:
    """把历史对话格式化为 prompt 上下文片段（仅取最近 max_turns 轮）。

    Returns:
        空字符串（无历史）或形如「用户: xxx\n助手: yyy」的文本。
    """
    turns = normalize_history(history)
    if not turns:
        return ""

    # 一轮 = 用户提问 + 助手回答，保留最近 max_turns 轮（2 * max_turns 条消息）
    recent = turns[-(max_turns * 2):]

    lines = []
    for item in recent:
        role = item["role"]
        label = {"user": "用户", "assistant": "助手", "system": "系统"}.get(role, role)
        lines.append(f"{label}: {item['content']}")
    return "\n".join(lines)
