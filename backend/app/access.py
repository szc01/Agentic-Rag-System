"""Tenant/owner access scope shared by API, retrieval and graph layers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import Depends

from app.models.user import User
from app.security import get_current_user

DEFAULT_TENANT_ID = "default"


@dataclass(frozen=True)
class AccessScope:
    """The data boundary for one request.

    Analysts can only read rows owned by themselves inside their tenant.
    Admins can read all rows in the tenant. Demo mode (auth disabled) behaves
    like an admin in the default tenant so existing local data stays visible.
    """

    tenant_id: str = DEFAULT_TENANT_ID
    owner_id: int | None = None
    is_admin: bool = True
    demo_mode: bool = True

    def conditions(self, model: Any) -> list[Any]:
        """Return SQLAlchemy predicates for a model with tenant/owner columns."""
        clauses = [model.tenant_id == self.tenant_id]
        if not self.is_admin:
            clauses.append(model.owner_id == self.owner_id)
        return clauses

    def can_access(self, tenant_id: str | None, owner_id: int | None) -> bool:
        if (tenant_id or DEFAULT_TENANT_ID) != self.tenant_id:
            return False
        return self.is_admin or owner_id == self.owner_id

    def to_dict(self) -> dict:
        return {
            "tenant_id": self.tenant_id,
            "owner_id": self.owner_id,
            "is_admin": self.is_admin,
            "demo_mode": self.demo_mode,
        }

    @classmethod
    def from_dict(cls, value: dict | None) -> "AccessScope | None":
        if not value:
            return None
        return cls(
            tenant_id=value.get("tenant_id", DEFAULT_TENANT_ID),
            owner_id=value.get("owner_id"),
            is_admin=bool(value.get("is_admin", False)),
            demo_mode=bool(value.get("demo_mode", False)),
        )


async def get_access_scope(
    user: User | None = Depends(get_current_user),
) -> AccessScope:
    """FastAPI dependency converting an authenticated user into a data scope."""
    if user is None:
        return AccessScope()
    return AccessScope(
        tenant_id=user.tenant_id or DEFAULT_TENANT_ID,
        owner_id=user.id,
        # 租户管理员与平台超管都能读本租户全量；超管身份不在这里越过租户边界
        is_admin=user.role in ("admin", "superadmin"),
        demo_mode=False,
    )


def coerce_scope(scope: AccessScope | object | None) -> AccessScope:
    """Normalize direct-call defaults (FastAPI ``Depends``) in unit tests."""
    return scope if isinstance(scope, AccessScope) else AccessScope()
