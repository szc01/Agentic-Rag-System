"""LLM 客户端统一构造 + 进程内熔断保护（F09）。

为什么需要这一层：

- 四个 Agent 各自 ``ChatOpenAI(...)``，超时从未设置（SDK 默认无超时）、重试用 SDK 默认值，
  上游一挂就把 ``/api/search/chat`` 打成 500，SSE 则变成半截答案 + error；
- 连续失败时没有熔断，每个请求都要重新白等一次超时；
- 降级逻辑散落在各 Agent，没有统一的可观测计数。

边界（审查要点，写在这里以免后续被"顺手"改掉）：

- 封装**不吞异常**：只记录失败/成功并原样抛出，降级由 Agent 自己决定；
- ``asyncio.CancelledError``（3.8+ 属 BaseException）既不被吞，也**不计入失败**
  ——客户端断开不是 LLM 故障，不能把熔断器打开；
- 流式封装只有「迭代正常结束」才记成功；中途异常记一次失败后继续抛出；
  消费者提前 ``break``（GeneratorExit）既不记成功也不记失败；
- 阈值 / 冷却 / 超时 / 重试全部在**调用时**从 settings 读，便于测试 monkeypatch。
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Callable, Optional

from langchain_openai import ChatOpenAI

from app.config import settings
from app.metrics import LLM_FALLBACKS, LLM_REQUESTS
from app.usage import current_usage_cost_cny

logger = logging.getLogger(__name__)

# 熔断原因（低基数 label，只允许这三值）
REASON_CIRCUIT_OPEN = "circuit_open"
REASON_TIMEOUT = "timeout"
REASON_ERROR = "error"
_VALID_REASONS = (REASON_CIRCUIT_OPEN, REASON_TIMEOUT, REASON_ERROR)

# F31：LLM 调用结果指标只允许固定 role/result，未知角色不计数，避免高基数。
_VALID_LLM_ROLES = ("planner", "critic", "synthesizer", "enhancer")
_VALID_LLM_RESULTS = ("success", "failure", "circuit_open")


def _record_llm_request(role: str, result: str) -> None:
    """记录一次 LLM 调用结果；非法 label 静默跳过（观察失败不能影响业务）。"""
    if role not in _VALID_LLM_ROLES or result not in _VALID_LLM_RESULTS:
        return
    try:
        LLM_REQUESTS.labels(role=role, result=result).inc()
    except Exception:
        logger.debug("llm request metric update failed", exc_info=True)


class LLMCircuitOpenError(RuntimeError):
    """熔断器处于打开状态：本次调用被短路，**没有**真正请求 LLM。"""


class LLMCostLimitError(RuntimeError):
    """单次请求累计 LLM 成本达到预算上限：本次调用被短路，未请求底层 LLM。

    预算异常不是供应商故障：不计入 LLM failure 指标、不触发熔断器，
    Agent 的宽泛降级 except 必须显式重新抛出，不能吞掉后继续调用 LLM。
    """

    def __init__(self, message: str, *, spent_cny: float, limit_cny: float) -> None:
        super().__init__(message)
        self.spent_cny = spent_cny
        self.limit_cny = limit_cny


def _enforce_cost_budget() -> None:
    """每次真正调用 LLM 前检查当前请求累计成本；超限直接抛预算异常。"""
    if not bool(getattr(settings, "llm_cost_limit_enabled", True)):
        return
    limit = float(getattr(settings, "llm_max_request_cost_cny", 0.0) or 0.0)
    if limit <= 0:
        return
    spent = float(current_usage_cost_cny())
    if spent >= limit:
        raise LLMCostLimitError(
            f"LLM 单次请求成本预算超限（已累计约 ¥{spent:.6f}，上限 ¥{limit:.6f}），"
            "本次调用未发出",
            spent_cny=spent,
            limit_cny=limit,
        )


class CircuitBreaker:
    """进程内熔断器（连续失败计数 + 冷却后单次探测）。

    状态机：
      closed  —— 正常放行；连续失败数达到阈值 → open
      open    —— 直接短路（抛 ``LLMCircuitOpenError``）；冷却期满 → 允许探测（半开）
      半开探测 —— 成功一次 → 清零并回到 closed；失败 → 继续 open 并**重置冷却计时**

    时间源默认 ``time.monotonic()``，可注入（测试用假时钟，不 sleep 真实 30 秒）。
    """

    def __init__(
        self,
        failure_threshold: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
        time_source: Callable[[], float] = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._time_source = time_source
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None

    # ── 配置（调用时读 settings，测试可 monkeypatch）──
    @property
    def failure_threshold(self) -> int:
        if self._failure_threshold is not None:
            return int(self._failure_threshold)
        return int(settings.llm_circuit_failure_threshold)

    @property
    def cooldown_seconds(self) -> float:
        if self._cooldown_seconds is not None:
            return float(self._cooldown_seconds)
        return float(settings.llm_circuit_cooldown_seconds)

    # ── 只读状态 ──
    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        return (self._time_source() - self._opened_at) < self.cooldown_seconds

    # ── 状态迁移 ──
    def before_call(self, role: str = "") -> None:
        """调用前闸门：打开期间直接短路，不触碰底层客户端。"""
        if self.is_open:
            remaining = self.cooldown_seconds - (self._time_source() - self._opened_at)
            raise LLMCircuitOpenError(
                f"LLM 熔断器打开（连续失败 {self._consecutive_failures} 次），"
                f"剩余冷却 {remaining:.1f}s；本次调用未发出"
                + (f" [role={role}]" if role else "")
            )

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            was_open = self._opened_at is not None
            # 首次达到阈值 → 打开；半开探测失败 → 继续打开并重置冷却计时
            self._opened_at = self._time_source()
            if not was_open:
                logger.warning(
                    "LLM 熔断器打开：连续失败 %d 次（阈值 %d，冷却 %.1fs）",
                    self._consecutive_failures,
                    self.failure_threshold,
                    self.cooldown_seconds,
                )

    def reset(self) -> None:
        """清零计数并关闭（测试隔离 / 运维手动恢复）。"""
        self._consecutive_failures = 0
        self._opened_at = None


# 进程内单例；测试在 conftest 里逐用例 reset()，保证用例顺序无关
llm_circuit_breaker = CircuitBreaker()


# ── 模型构造 ─────────────────────────────────────

def _timeout_for_role(role: str) -> float:
    """各角色超时：planner/critic 用默认，synthesizer 更长，enhancer 更短。"""
    if role in ("planner", "critic"):
        return float(settings.llm_timeout_seconds)
    if role == "synthesizer":
        return float(settings.llm_synthesizer_timeout_seconds)
    if role == "enhancer":
        return float(settings.llm_enhancer_timeout_seconds)
    raise ValueError(f"未知的 LLM 角色: {role!r}")


def build_chat_model(role: str, **kwargs: Any) -> ChatOpenAI:
    """统一构造 ``ChatOpenAI``，补上超时与有限重试。

    保留各 Agent 原有的 temperature / max_tokens / streaming / stream_usage 等参数；
    model / base_url / api_key 默认取 settings，**显式传入可覆盖**（用 setdefault
    合并，避免"显式关键字 + **kwargs"造成的 multiple values TypeError）。

    字段名以**已安装的 langchain-openai** 为准：本仓库装的是 1.6.2，
    超时字段是 ``request_timeout``（alias ``timeout``）、重试是 ``max_retries``；
    两者都会透传到底层 openai 客户端（``model.root_client.timeout`` /
    ``model.root_client.max_retries``）。
    """
    if "request_timeout" not in kwargs and "timeout" not in kwargs:
        kwargs["request_timeout"] = _timeout_for_role(role)
    if "max_retries" not in kwargs:
        kwargs["max_retries"] = int(settings.llm_max_retries)

    kwargs.setdefault("model", settings.llm_model)
    kwargs.setdefault("base_url", settings.openai_base_url)
    kwargs.setdefault("api_key", settings.openai_api_key)

    return ChatOpenAI(**kwargs)


# ── 带熔断保护的调用封装 ─────────────────────────

async def guarded_ainvoke(
    llm: Any,
    messages: Any,
    *,
    role: str,
    breaker: Optional[CircuitBreaker] = None,
) -> Any:
    """``await llm.ainvoke(messages)`` + 熔断记账。

    异常（含超时、连接错误）记一次失败后**原样抛出**，由 Agent 决定降级；
    ``asyncio.CancelledError`` 原样抛出且不记账。
    """
    breaker = breaker or llm_circuit_breaker
    # 成本预算检查在熔断之前：预算超限不属于供应商故障，不记指标/不改变熔断状态
    _enforce_cost_budget()
    try:
        breaker.before_call(role)
    except LLMCircuitOpenError:
        _record_llm_request(role, REASON_CIRCUIT_OPEN)
        raise
    try:
        response = await llm.ainvoke(messages)
    except asyncio.CancelledError:
        raise
    except Exception:
        _record_llm_request(role, "failure")
        breaker.record_failure()
        raise
    breaker.record_success()
    _record_llm_request(role, "success")
    return response


async def guarded_astream(
    llm: Any,
    messages: Any,
    *,
    role: str,
    breaker: Optional[CircuitBreaker] = None,
) -> AsyncIterator[Any]:
    """``llm.astream(messages)`` + 熔断记账（异步生成器）。

    只有**迭代正常结束**才记成功；中途异常记一次失败并继续抛出。
    熔断检查发生在第一次取 chunk 之前（早于任何真实请求）。
    """
    breaker = breaker or llm_circuit_breaker
    _enforce_cost_budget()
    try:
        breaker.before_call(role)
    except LLMCircuitOpenError:
        _record_llm_request(role, REASON_CIRCUIT_OPEN)
        raise

    try:
        iterator = llm.astream(messages)
    except asyncio.CancelledError:
        raise
    except Exception:
        _record_llm_request(role, "failure")
        breaker.record_failure()
        raise

    completed = False
    try:
        async for chunk in iterator:
            yield chunk
        completed = True
    except asyncio.CancelledError:
        raise
    except Exception:
        _record_llm_request(role, "failure")
        breaker.record_failure()
        raise
    finally:
        if completed:
            breaker.record_success()
            _record_llm_request(role, "success")


# ── 降级可观测 ───────────────────────────────────

def classify_failure(exc: BaseException) -> str:
    """把异常映射成低基数原因：circuit_open / timeout / error。"""
    if isinstance(exc, LLMCircuitOpenError):
        return REASON_CIRCUIT_OPEN
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return REASON_TIMEOUT
    if "timeout" in type(exc).__name__.lower():
        return REASON_TIMEOUT
    return REASON_ERROR


def record_llm_fallback(role: str, exc: BaseException) -> str:
    """记录一次 LLM 降级，返回归一化后的 reason（便于日志与测试断言）。"""
    reason = classify_failure(exc)
    if reason not in _VALID_REASONS:  # 兜底：绝不产生高基数 label
        reason = REASON_ERROR
    LLM_FALLBACKS.labels(role=role, reason=reason).inc()
    return reason
