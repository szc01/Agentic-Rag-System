"""Per-request LLM usage and RMB cost tracking.

LangChain responses expose provider token usage in ``usage_metadata``.  We keep
the accumulator in a ContextVar so every agent invoked inside one request can
record usage without threading a mutable object through GraphState.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator

from app.config import settings


@dataclass
class UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    models: dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost_cny(self) -> float:
        input_cost = (
            self.prompt_tokens / 1_000_000
            * settings.llm_input_price_cny_per_million
        )
        output_cost = (
            self.completion_tokens / 1_000_000
            * settings.llm_output_price_cny_per_million
        )
        return round(input_cost + output_cost, 8)

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_requests": self.requests,
            "estimated_cost_cny": self.estimated_cost_cny,
            "models": dict(self.models),
        }


_current_usage: ContextVar[UsageTotals | None] = ContextVar("llm_usage", default=None)


def current_usage_cost_cny() -> float:
    """当前请求上下文已累计的估算成本（人民币）；无跟踪上下文时为 0。"""
    totals = _current_usage.get()
    if totals is None:
        return 0.0
    return totals.estimated_cost_cny


def record_llm_usage(response_or_chunk, model: str | None = None) -> None:
    """Record usage metadata from a LangChain message/chunk, if present."""
    totals = _current_usage.get()
    if totals is None:
        return

    metadata = getattr(response_or_chunk, "usage_metadata", None)
    if not metadata and hasattr(response_or_chunk, "response_metadata"):
        response_metadata = getattr(response_or_chunk, "response_metadata", {}) or {}
        metadata = response_metadata.get("token_usage") or response_metadata.get("usage")
    if not metadata:
        return

    prompt = int(
        metadata.get("input_tokens")
        or metadata.get("prompt_tokens")
        or metadata.get("input_token_count")
        or 0
    )
    completion = int(
        metadata.get("output_tokens")
        or metadata.get("completion_tokens")
        or metadata.get("output_token_count")
        or 0
    )
    if prompt == 0 and completion == 0:
        return

    totals.prompt_tokens += prompt
    totals.completion_tokens += completion
    totals.requests += 1
    model_name = model or settings.llm_model
    totals.models[model_name] = totals.models.get(model_name, 0) + prompt + completion


@contextmanager
def track_usage() -> Iterator[UsageTotals]:
    """Create a fresh usage accumulator for one user request."""
    totals = UsageTotals()
    token = _current_usage.set(totals)
    try:
        yield totals
    finally:
        _current_usage.reset(token)
