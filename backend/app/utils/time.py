"""统一时间工具。

数据库里所有 `DateTime` / `TIMESTAMP` 列都是 naive（无时区）列，历史代码里
「当前 UTC」与「本地当前时间」两种取法混用，导致同一列里存了不同口径的时间。
项目约定：**一律按 UTC naive 存取**——写库前用 :func:`utc_now_naive`，
比较窗口也从它派生。

不要用它生成对外展示的本地时间，也不要替换 logging / JWT 里已有的 aware 时间
（那些需要真实时区信息）。
"""
from datetime import datetime, timezone

__all__ = ["utc_now_naive"]


def utc_now_naive() -> datetime:
    """当前 UTC 时间，去掉 tzinfo，可直接写入 naive TIMESTAMP 列。"""
    return datetime.now(timezone.utc).replace(tzinfo=None)
