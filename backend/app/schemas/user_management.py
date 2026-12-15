"""用户 / 租户管理接口的请求与响应模型（F28）。

校验边界：
  - username / tenant_id 只允许字母、数字、下划线、点、连字符；
  - 密码长度按字符计（8–72，与 bcrypt 的 72 字节截断上限对齐）；
  - 角色只接受 analyst / admin / superadmin；
  - 写请求禁止未知字段，避免“看似改成功、实际字段被忽略”。
"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Role = Literal["analyst", "admin", "superadmin"]

USERNAME_PATTERN = r"^[A-Za-z0-9_.-]{3,64}$"
TENANT_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"


class UserCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., pattern=USERNAME_PATTERN)
    password: str = Field(..., min_length=8, max_length=72)
    tenant_id: str | None = Field(default=None, pattern=TENANT_PATTERN)
    role: Role = "analyst"


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str | None = Field(default=None, pattern=TENANT_PATTERN)
    role: Role | None = None
    is_active: bool | None = None

    @model_validator(mode="after")
    def _require_at_least_one_field(self) -> "UserUpdateRequest":
        if self.tenant_id is None and self.role is None and self.is_active is None:
            raise ValueError("至少提供一个要修改的字段")
        return self


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_password: str = Field(..., min_length=8, max_length=72)


class UserAdminOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    username: str
    tenant_id: str
    role: Role
    is_active: bool
    created_at: datetime | None = None


class UserListResponse(BaseModel):
    total: int
    items: list[UserAdminOut]


class TenantSummary(BaseModel):
    tenant_id: str
    user_count: int
    active_user_count: int
