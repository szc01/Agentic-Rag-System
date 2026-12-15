"""用户 / 租户管理业务逻辑（F28）。

不新增 tenants 表：租户是 users.tenant_id 的命名空间，租户摘要由用户表聚合。
所有入口都只接受已鉴权的管理员（auth 关闭时由 API 层直接 403）。
"""
import asyncio

from fastapi import HTTPException, status
from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.access import DEFAULT_TENANT_ID
from app.models.user import User
from app.schemas.user_management import (
    ResetPasswordRequest,
    TenantSummary,
    UserCreateRequest,
    UserUpdateRequest,
)
from app.security import ADMIN_ROLES, SUPERADMIN_ROLE, hash_password


def _ensure_actor_admin(actor: User) -> None:
    """服务层兜底：即使有人绕过路由依赖直接调用，也拒绝非管理员。"""
    if actor.role not in ADMIN_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限"
        )


def _tenant(user: User) -> str:
    return user.tenant_id or DEFAULT_TENANT_ID


def _ensure_tenant_scope(actor: User, tenant_id: str | None) -> str:
    """返回本次操作实际生效的 tenant_id，并做租户边界判定。"""
    own = _tenant(actor)
    if actor.role == SUPERADMIN_ROLE:
        return tenant_id or own
    if tenant_id is not None and tenant_id != own:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="无权管理其他租户的用户",
        )
    return own


def _ensure_target_manageable(actor: User, target: User) -> None:
    if actor.role == SUPERADMIN_ROLE:
        return
    if _tenant(target) != _tenant(actor):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="无权管理其他租户的用户",
        )
    if target.role == SUPERADMIN_ROLE:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="租户管理员不能修改超级管理员",
        )


async def _get_user(db: AsyncSession, username: str) -> User:
    user = (
        await db.execute(select(User).where(User.username == username))
    ).scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在"
        )
    return user


async def list_users(
    db: AsyncSession,
    actor: User,
    *,
    tenant_id: str | None = None,
    role: str | None = None,
    is_active: bool | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[int, list[User]]:
    _ensure_actor_admin(actor)
    conditions = []
    if actor.role == SUPERADMIN_ROLE:
        if tenant_id is not None:
            conditions.append(User.tenant_id == tenant_id)
    else:
        own = _tenant(actor)
        if tenant_id is not None and tenant_id != own:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="无权查看其他租户的用户",
            )
        conditions.append(User.tenant_id == own)

    if role is not None:
        conditions.append(User.role == role)
    if is_active is not None:
        conditions.append(User.is_active.is_(is_active))

    count_stmt = select(func.count()).select_from(User)
    if conditions:
        count_stmt = count_stmt.where(*conditions)
    total = int((await db.execute(count_stmt)).scalar_one() or 0)

    stmt = select(User)
    if conditions:
        stmt = stmt.where(*conditions)
    stmt = stmt.order_by(User.username).offset(offset).limit(limit)
    rows = list((await db.execute(stmt)).scalars().all())
    return total, rows


async def create_user(
    db: AsyncSession,
    actor: User,
    payload: UserCreateRequest,
) -> User:
    _ensure_actor_admin(actor)
    target_tenant = _ensure_tenant_scope(actor, payload.tenant_id)
    if actor.role != SUPERADMIN_ROLE and payload.role == SUPERADMIN_ROLE:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="租户管理员不能创建超级管理员",
        )

    exists = (
        await db.execute(select(User).where(User.username == payload.username))
    ).scalar_one_or_none()
    if exists is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="用户名已存在"
        )

    user = User(
        username=payload.username,
        tenant_id=target_tenant,
        password_hash=await asyncio.to_thread(hash_password, payload.password),
        role=payload.role,
        is_active=True,
        token_version=0,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="用户名已存在"
        ) from exc
    return user


async def update_user(
    db: AsyncSession,
    actor: User,
    username: str,
    payload: UserUpdateRequest,
) -> User:
    _ensure_actor_admin(actor)
    target = await _get_user(db, username)
    _ensure_target_manageable(actor, target)

    if actor.role != SUPERADMIN_ROLE:
        if payload.tenant_id is not None and payload.tenant_id != _tenant(actor):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="租户管理员不能把用户移出自己的租户",
            )
        if payload.role == SUPERADMIN_ROLE:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="租户管理员不能把角色设为超级管理员",
            )

    if target.username == actor.username:
        if payload.is_active is False:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="不能停用自己"
            )
        if payload.role is not None and payload.role != target.role:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="不能降级自己"
            )
        if payload.tenant_id is not None and payload.tenant_id != _tenant(target):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="不能把自己移出租户"
            )

    changed = False
    if payload.tenant_id is not None and payload.tenant_id != _tenant(target):
        target.tenant_id = payload.tenant_id
        changed = True
    if payload.role is not None and payload.role != target.role:
        target.role = payload.role
        changed = True
    if payload.is_active is not None and payload.is_active != bool(target.is_active):
        target.is_active = payload.is_active
        changed = True

    if changed:
        target.token_version = int(target.token_version or 0) + 1
        await db.commit()
    return target


async def reset_password(
    db: AsyncSession,
    actor: User,
    username: str,
    payload: ResetPasswordRequest,
) -> User:
    _ensure_actor_admin(actor)
    target = await _get_user(db, username)
    _ensure_target_manageable(actor, target)
    target.password_hash = await asyncio.to_thread(
        hash_password, payload.new_password
    )
    target.token_version = int(target.token_version or 0) + 1
    await db.commit()
    return target


async def list_tenants(db: AsyncSession, actor: User) -> list[TenantSummary]:
    _ensure_actor_admin(actor)
    stmt = select(
        User.tenant_id,
        func.count(User.id),
        func.sum(case((User.is_active.is_(True), 1), else_=0)),
    ).group_by(User.tenant_id).order_by(User.tenant_id)
    if actor.role != SUPERADMIN_ROLE:
        stmt = stmt.where(User.tenant_id == _tenant(actor))

    rows = (await db.execute(stmt)).all()
    return [
        TenantSummary(
            tenant_id=row[0] or DEFAULT_TENANT_ID,
            user_count=int(row[1] or 0),
            active_user_count=int(row[2] or 0),
        )
        for row in rows
    ]
