"""鉴权 API：登录换取 JWT + 当前用户信息 + 修改密码。

路由（前缀 /api/auth）：
  POST /api/auth/login            用户名密码 → { access_token, token_type, expires_in, username, role }
  GET  /api/auth/me               返回当前用户（前端用它校验令牌有效性 / 展示登录态）
  POST /api/auth/change-password  修改当前用户密码（校验旧密码）
"""
import asyncio
import time
from collections import OrderedDict, deque

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.user import User
from app.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password_async,
)

router = APIRouter()


class LoginRequest(BaseModel):
    """登录请求体（密码上限 72 与 bcrypt 的 72 字节截断对齐）"""
    username: str = Field(..., min_length=1, max_length=64, description="用户名")
    password: str = Field(..., min_length=1, max_length=72, description="密码（超过 72 字节部分不参与哈希）")


class ChangePasswordRequest(BaseModel):
    """修改密码请求体"""
    old_password: str = Field(..., min_length=1, max_length=72, description="原密码")
    new_password: str = Field(..., min_length=8, max_length=72, description="新密码（至少 8 位）")


class TokenResponse(BaseModel):
    """登录成功返回的令牌信息"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # 秒
    username: str
    role: str


class UserOut(BaseModel):
    """当前用户信息"""
    username: str
    tenant_id: str
    role: str
    is_active: bool


# ── 登录失败限流（内存滑动窗口，容量有界）──────────────────
# 两个维度同时计数，缺一不可：
#   • user 维度（IP+用户名）：拦住针对单账号的口令爆破；
#   • ip   维度（仅 IP）    ：拦住换用户名的密码喷洒——只按 IP+用户名分键时，
#     攻击者用同一 IP 对 N 个账号各试 4 次即可完全绕过限流。
# 单机方案：重启即清零；多实例部署应换 Redis 计数。


class SlidingWindowLimiter:
    """失败次数滑动窗口计数器（OrderedDict 实现，容量有上界）。

    容量保护是必要的：键里含用户名，若不设上限，攻击者用 `victim0001…` 无限
    刷不同用户名就能让字典无限增长（每个键都要占内存），形成内存耗尽 DoS。
    """

    def __init__(self, max_failures: int, window_s: float, max_keys: int) -> None:
        self._max_failures = max(1, int(max_failures))
        self._window_s = float(window_s)
        self._max_keys = max(1, int(max_keys))
        self._data: "OrderedDict[str, deque[float]]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._data)

    def _window(self, key: str, now: float) -> deque[float] | None:
        """取出未过期窗口；窗口清空则连同键一起删掉（这是内存回收的主路径）。"""
        dq = self._data.get(key)
        if dq is None:
            return None
        while dq and now - dq[0] > self._window_s:
            dq.popleft()
        if not dq:
            del self._data[key]
            return None
        return dq

    def is_blocked(self, key: str) -> bool:
        dq = self._window(key, time.monotonic())
        if dq is None:
            return False
        self._data.move_to_end(key)
        return len(dq) >= self._max_failures

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        dq = self._window(key, now)
        if dq is None:
            dq = deque()
            self._data[key] = dq
        dq.append(now)
        self._data.move_to_end(key)
        self._evict(now)

    def clear(self, key: str) -> None:
        self._data.pop(key, None)

    def _evict(self, now: float) -> None:
        """超容量时：先清过期窗口，仍超则按 LRU 淘汰最早的键。"""
        if len(self._data) <= self._max_keys:
            return
        for k in list(self._data):
            self._window(k, now)
        while len(self._data) > self._max_keys:
            self._data.popitem(last=False)


_LOGIN_FAILURES = SlidingWindowLimiter(
    max_failures=settings.login_max_failures,
    window_s=settings.login_window_seconds,
    max_keys=settings.login_max_tracked_keys,
)
_IP_FAILURES = SlidingWindowLimiter(
    max_failures=settings.login_max_ip_failures,
    window_s=settings.login_window_seconds,
    max_keys=settings.login_max_tracked_keys,
)


def reset_login_rate_limits() -> None:
    """清空两个限流器（测试用；也便于运维在误锁时手工解锁）。"""
    _LOGIN_FAILURES._data.clear()
    _IP_FAILURES._data.clear()


def _client_ip(http_request: Request) -> str:
    return http_request.client.host if http_request.client else "unknown"


def _login_keys(http_request: Request, username: str) -> tuple[str, str]:
    ip = _client_ip(http_request)
    return f"{ip}:{username}", ip


@router.post("/login", response_model=TokenResponse, summary="登录获取 JWT")
async def login(request: LoginRequest, http_request: Request, db: AsyncSession = Depends(get_db)):
    """用户名密码登录 → JWT。

    安全细节：
      - 用户不存在与密码错误返回同一条 401；且用户不存在时也跑一次等价耗时的
        bcrypt 校验，避免用响应时间枚举用户名；
      - 密码校验用 bcrypt 恒定时间比较；单次约 0.2s（cost 12，本机实测），放线程池执行，
        避免阻塞事件循环拖垮并发请求；
      - 同 IP+用户名 1 分钟内失败 5 次、或同 IP 失败 20 次后返回 429
        （两个维度同时限流，换用户名喷洒同样会被拦）；
      - 停用账号返回 403。
    """
    user_key, ip_key = _login_keys(http_request, request.username)
    if _LOGIN_FAILURES.is_blocked(user_key) or _IP_FAILURES.is_blocked(ip_key):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="登录失败次数过多，请 1 分钟后再试",
        )

    user = (
        await db.execute(select(User).where(User.username == request.username))
    ).scalar_one_or_none()

    # user 为 None 时 verify_password_async 会校验占位哈希，耗时与真实校验同量级
    password_ok = await verify_password_async(
        request.password, user.password_hash if user is not None else None
    )
    if user is None or not password_ok:
        _LOGIN_FAILURES.record_failure(user_key)
        _IP_FAILURES.record_failure(ip_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")

    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="账号已停用，请联系管理员")

    token = create_access_token(user.username, user.role, token_version=user.token_version or 0)
    _LOGIN_FAILURES.clear(user_key)
    return TokenResponse(
        access_token=token,
        expires_in=settings.jwt_expire_minutes * 60,
        username=user.username,
        role=user.role,
    )


@router.post("/change-password", summary="修改当前用户密码")
async def change_password(
    request: ChangePasswordRequest,
    user: User | None = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """修改当前登录用户的密码（需提供原密码，防令牌泄露后被人顺手改密）。

    改密成功后 users.token_version +1，该用户**已签发的全部旧令牌立即失效**
    （否则令牌是无状态的，泄露的旧令牌还能继续用满 24 小时）。

    另注：修改 ADMIN_PASSWORD 环境变量对已存在用户无效（种子逻辑幂等），
    所以本接口是运维的补救通道，也可以直接 `UPDATE users SET password_hash=...`。
    """
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="开发模式（鉴权未开启）下无当前用户，请先设置 AUTH_ENABLED=true",
        )
    if not await verify_password_async(request.old_password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="原密码错误")
    user.password_hash = await asyncio.to_thread(hash_password, request.new_password)
    user.token_version = int(user.token_version or 0) + 1
    await db.commit()
    return {"status": "ok", "message": "密码已更新，旧令牌已全部失效，请使用新密码重新登录"}


@router.get("/me", response_model=UserOut, summary="当前登录用户")
async def me(user: User | None = Depends(get_current_user)):
    """返回当前登录用户信息。

    auth_enabled=False（开发模式）时返回 dev 占位用户，前端不会误判为未登录。
    """
    if user is None:
        return UserOut(
            username="dev", tenant_id="default", role="dev", is_active=True
        )
    return UserOut(
        username=user.username,
        tenant_id=user.tenant_id or "default",
        role=user.role,
        is_active=user.is_active,
    )
