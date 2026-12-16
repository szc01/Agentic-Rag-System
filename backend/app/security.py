"""JWT 鉴权核心：bcrypt 密码哈希 + python-jose JWT + FastAPI 依赖注入。

设计要点（面试口径）：
  - 密码用 bcrypt 直接哈希（绕开 passlib 1.7.4 与 bcrypt>=4.1 的兼容崩溃），
    哈希不可逆，库表被拖也无法还原明文。
  - Token 用 HS256 对称签名，payload 只放 sub（用户名）+ role + exp，
    不放敏感字段；校验时先验签名再验过期（jose 的 decode 同时完成）。
  - auth_enabled=False 时依赖直接放行（开发演示零改动）；置 True 后除
    /api/health 与 /api/auth/login（换取令牌入口）外的全部接口都需要 Bearer Token，
    含 /mcp 端点（路由级接线见 app/__init__.py 的 PROTECTED / ADMIN_ONLY 与
    mcp_server.MCPAuthMiddleware）。
"""
import asyncio
import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.user import User

logger = logging.getLogger(__name__)

# HTTPBearer(auto_error=False)：无凭证时不自动 403，而是交给我们统一抛 401
bearer_scheme = HTTPBearer(auto_error=False)

# bcrypt 5.x 对 >72 字节口令直接抛 ValueError；哈希/校验统一截断到 72 字节
_BCRYPT_MAX_BYTES = 72

# 角色常量：superadmin 是平台级（跨租户运维），admin 是租户级
SUPERADMIN_ROLE = "superadmin"
ADMIN_ROLES = ("admin", SUPERADMIN_ROLE)

# 「用户不存在」时用来跑一次等价耗时校验的占位口令（永远匹配不上任何真实口令）
_DUMMY_PASSWORD = "timing-equalization-placeholder"


# ── 密码哈希（bcrypt 直用，不依赖 passlib）────────────────

def _bcrypt_bytes(plain: str) -> bytes:
    """口令编码后截断到 bcrypt 的 72 字节上限（中文口令约 24 字即触顶）。"""
    return plain.encode("utf-8")[:_BCRYPT_MAX_BYTES]


def hash_password(plain: str, rounds: Optional[int] = None) -> str:
    """生成 bcrypt 哈希（自动加随机盐；cost 取 settings.bcrypt_rounds，默认 12）。"""
    return bcrypt.hashpw(
        _bcrypt_bytes(plain), bcrypt.gensalt(rounds=rounds or settings.bcrypt_rounds)
    ).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """校验密码；哈希格式异常时返回 False 而非抛错。"""
    try:
        return bcrypt.checkpw(_bcrypt_bytes(plain), hashed.encode("utf-8"))
    except ValueError:
        return False


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """一个合法但永不匹配的 bcrypt 哈希（懒计算 + 缓存，进程内只算一次）。

    用途：用户不存在时仍执行一次等价耗时的 bcrypt 校验。否则「存在 → 1 次
    bcrypt / 不存在 → 0 次」的耗时差（实测 cost 12 下单次约 0.2s）可以直接被
    用来枚举用户名，与「不泄露用户名是否存在」的设计目标自相矛盾。
    """
    return hash_password(_DUMMY_PASSWORD)


async def verify_password_async(plain: str, hashed: Optional[str]) -> bool:
    """在线程池里校验口令；hashed 为 None（用户不存在）时校验占位哈希以抹平时序差。"""
    target = hashed if hashed is not None else await asyncio.to_thread(_dummy_password_hash)
    return await asyncio.to_thread(verify_password, plain, target)


# ── JWT 签发 / 校验 ───────────────────────────────────────

def create_access_token(
    subject: str,
    role: str,
    expires_minutes: Optional[int] = None,
    token_version: int = 0,
) -> str:
    """签发 JWT：sub=用户名，role=角色，pv=令牌版本，exp=过期时间。

    pv 与 users.token_version 比对：改密后 +1，旧令牌立即作废（否则只能等自然过期）。
    """
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=expires_minutes if expires_minutes is not None else settings.jwt_expire_minutes
    )
    payload = {"sub": subject, "role": role, "pv": int(token_version), "exp": expire}
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(token: str) -> dict:
    """解码并校验 JWT（签名 + 过期），失败抛 401。

    对外统一返回"无效或过期的令牌"，jose 内部异常文本只写 debug 日志，
    避免向未认证调用方泄露库内部信息。
    """
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except JWTError as e:
        logger.debug("JWT 解码失败: %s", e)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效或过期的令牌",
            headers={"WWW-Authenticate": "Bearer"},
        ) from e


# ── FastAPI 依赖 ──────────────────────────────────────────

async def user_from_token(token: str, db: AsyncSession) -> User:
    """校验令牌并返回对应 User：签名/过期 + 用户存在 + 启用中 + 令牌版本一致。

    抽出成独立函数是为了让 /mcp 的 ASGI 中间件也能复用同一套判定——
    那里同样能自取 DB 会话，从而把「停用/删除用户的令牌在过期前仍可调用 MCP」
    这个已知缺口一并补上。
    """
    payload = decode_token(token)
    username = payload.get("sub")
    if not username:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="令牌缺少用户名")

    user = (
        await db.execute(select(User).where(User.username == username))
    ).scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户不存在或已停用")

    token_version = int(payload.get("pv", 0))
    if token_version != int(user.token_version or 0):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="令牌已失效，请重新登录"
        )

    return user


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """依赖注入：校验 Bearer Token 并返回当前用户。

    - auth_enabled=False：开发模式，直接返回 None（接口调用方无需改代码）。
    - auth_enabled=True：缺凭证 / 签名错误 / 过期 / 用户不存在或停用 / 版本不符 → 401。
    """
    if not settings.auth_enabled:
        return None

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 Authorization: Bearer <token>，请先登录 /api/auth/login",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return await user_from_token(credentials.credentials, db)


async def require_admin(user: Optional[User] = Depends(get_current_user)) -> Optional[User]:
    """依赖注入：管理员可访问（租户管理员 admin 与平台超管 superadmin 都算）。

    注意：auth_enabled=False 时 get_current_user 返回 None，本依赖直接放行——
    这是开发模式的约定。若把本依赖挂到线上路由，必须先开启鉴权，否则
    "auth 关闭 = 全员管理员"，与最小权限原则相悖。
    """
    if user is not None and user.role not in ADMIN_ROLES:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
    return user


async def require_authenticated_admin(
    user: Optional[User] = Depends(get_current_user),
) -> User:
    """用户管理接口专用：必须已登录且是管理员，开发模式不再放行。

    与 ``require_admin`` 的区别：``auth_enabled=False`` 时 ``get_current_user``
    返回 None，``require_admin`` 会把它当“开发模式管理员”放行；用户管理能创建
    账号、改角色、重置密码，绝不能在未鉴权模式下匿名可用，因此这里显式拒绝 None。
    """
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="用户管理接口要求开启鉴权并登录管理员账号",
        )
    if user.role not in ADMIN_ROLES:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
    return user


async def require_superadmin(
    user: Optional[User] = Depends(get_current_user),
) -> Optional[User]:
    """依赖注入：仅**平台级**超管可访问（运维接口：BM25 索引重建等）。

    与 `require_admin` 的区别不是"更严格一点"，而是租户边界：
    租户管理员（admin）只能管自己租户的数据，而 bm25_* 操作的是进程内全局索引 /
    全库快照，一旦放开就等于让 A 租户重建时把 B 租户的索引一起换掉。
    """
    if user is None:  # auth_enabled=False：本地演示直接放行
        return None
    if user.role != SUPERADMIN_ROLE:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="需要平台超级管理员权限"
        )
    return user


# ── 启动护栏（fail-fast，见 lifespan 调用处）──────────────

# 已知的模板占位密钥（config.py 默认值 + .env.example 示例值），
# 只有长度下限拦不住"照抄 .env.example 直接上线"
_INSECURE_JWT_SECRETS = frozenset({
    "dev-placeholder-secret-change-before-production",
    "change-this-to-a-random-secret-at-least-32-chars",
})
_MIN_JWT_SECRET_LEN = 32


def validate_security_settings() -> None:
    """auth_enabled=True 时拒绝带占位符密钥 / 默认口令启动（warning 不是护栏）。

    在应用 lifespan 中调用；auth_enabled=False 时直接返回，不影响本地演示。
    """
    if not settings.auth_enabled:
        return
    if settings.jwt_secret in _INSECURE_JWT_SECRETS or len(settings.jwt_secret) < _MIN_JWT_SECRET_LEN:
        raise RuntimeError(
            f"AUTH_ENABLED=true 但 JWT_SECRET 是占位符或短于 {_MIN_JWT_SECRET_LEN} 字符，"
            "请先在环境变量中设置强随机密钥（如 openssl rand -hex 32 生成）"
        )
    if settings.admin_password == "admin123":
        raise RuntimeError(
            "AUTH_ENABLED=true 但 ADMIN_PASSWORD 仍是默认值 admin123，"
            "请先通过环境变量修改后再启动"
        )


# ── 启动时种子管理员 ──────────────────────────────────────

async def ensure_admin_user(db: AsyncSession) -> None:
    """幂等创建默认管理员（用户名/密码来自环境变量，生产必须改默认密码）。

    在应用 lifespan 中、auth_enabled=True 时调用；auth_enabled=False 时不建表不种子，
    保持开发演示行为不变。

    已存在的管理员只做**单向升级**：ADMIN_ROLE=superadmin 且当前是 analyst/admin 时
    升为 superadmin（老库升级上来的账号不会因缺少新角色而永远进不了运维接口）。
    反向不成立——把 ADMIN_ROLE 配成 admin 不会把既有超管降级，否则改一个环境变量
    就能把平台锁死在没有超管的门外。
    """
    username = settings.admin_username
    exists = (
        await db.execute(select(User).where(User.username == username))
    ).scalar_one_or_none()
    if exists is not None:
        if settings.admin_role == SUPERADMIN_ROLE and exists.role in ("analyst", "admin"):
            previous = exists.role
            exists.role = SUPERADMIN_ROLE
            await db.commit()
            logger.warning(
                "已将管理员 '%s' 的角色由 %s 升级为 %s（ADMIN_ROLE=%s）",
                username, previous, SUPERADMIN_ROLE, settings.admin_role,
            )
        return
    user = User(
        username=username,
        # 单次哈希约 0.2s（cost 12，本机实测），放线程池避免阻塞事件循环
        password_hash=await asyncio.to_thread(hash_password, settings.admin_password),
        role=settings.admin_role,
    )
    db.add(user)
    await db.commit()
    logger.warning(
        "已创建默认管理员 '%s'（角色 %s，密码来自 ADMIN_PASSWORD 配置，生产环境请务必修改）",
        username, settings.admin_role,
    )
