"""F28：用户 / 租户管理接口的权限、校验与令牌失效回归。"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from app.api import auth as auth_api
from app.config import settings
from app.schemas.user_management import (
    ResetPasswordRequest,
    UserAdminOut,
    UserCreateRequest,
    UserUpdateRequest,
)
from app.security import create_access_token, hash_password, user_from_token, verify_password
from app.services import user_management
from tests.fakes import FakeResult, FakeSession, make_user


class QueueSession:
    """按顺序返回预置结果，并记录 SQL / add / commit。"""

    def __init__(self, *results):
        self.results = list(results)
        self.statements = []
        self.added = []
        self.committed = 0
        self.rolled_back = 0

    async def execute(self, stmt):
        self.statements.append(stmt)
        assert self.results, f"意外的额外查询：{stmt}"
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def add(self, obj):
        self.added.append(obj)

    async def commit(self):
        self.committed += 1

    async def rollback(self):
        self.rolled_back += 1


def _http_request():
    return SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))


def _actor(role="superadmin", tenant="platform", username="root"):
    return make_user(
        username=username,
        role=role,
        tenant_id=tenant,
        password_hash=hash_password("root-pass-1"),
    )


class TestValidation:
    @pytest.mark.parametrize(
        "payload",
        [
            {"username": "ab", "password": "12345678"},
            {"username": "bad name", "password": "12345678"},
            {"username": "good-name", "password": "1234567"},
            {"username": "good-name", "password": "x" * 73},
            {"username": "good-name", "password": "12345678", "role": "owner"},
            {"username": "good-name", "password": "12345678", "tenant_id": "bad tenant"},
            {"username": "good-name", "password": "12345678", "unexpected": 1},
        ],
    )
    def test_create_payload_rejects_invalid_values(self, payload):
        with pytest.raises(ValidationError):
            UserCreateRequest(**payload)

    def test_update_requires_at_least_one_field(self):
        with pytest.raises(ValidationError):
            UserUpdateRequest()

    def test_response_excludes_password_hash_and_token_version(self):
        user = make_user(username="alice", tenant_id="tenant-a", role="admin")
        dumped = UserAdminOut.model_validate(user).model_dump()
        assert dumped["tenant_id"] == "tenant-a"
        assert "password_hash" not in dumped
        assert "token_version" not in dumped


class TestSuperadminFlow:
    @pytest.mark.asyncio
    async def test_create_then_login_and_me(self):
        actor = _actor()
        db = QueueSession(FakeResult(one=None))
        created = await user_management.create_user(
            db,
            actor,
            UserCreateRequest(
                username="new.user",
                password="new-pass-1",
                tenant_id="tenant-a",
                role="admin",
            ),
        )

        assert created.tenant_id == "tenant-a"
        assert created.role == "admin"
        assert db.added == [created]
        assert db.committed == 1
        assert verify_password("new-pass-1", created.password_hash)

        login = await auth_api.login(
            auth_api.LoginRequest(username="new.user", password="new-pass-1"),
            http_request=_http_request(),
            db=FakeSession(one=created),
        )
        assert login.username == "new.user"

        me = await auth_api.me(user=created)
        assert me.tenant_id == "tenant-a"
        assert me.username == "new.user"
        assert me.role == "admin"

    @pytest.mark.asyncio
    async def test_tenant_summary_contains_created_tenant(self):
        actor = _actor()
        db = QueueSession(FakeResult(rows=[("tenant-a", 1, 1), ("platform", 1, 1)]))
        summaries = await user_management.list_tenants(db, actor)
        assert [(s.tenant_id, s.user_count, s.active_user_count) for s in summaries] == [
            ("tenant-a", 1, 1),
            ("platform", 1, 1),
        ]

    @pytest.mark.asyncio
    async def test_duplicate_username_409(self):
        actor = _actor()
        other = make_user(username="dup", tenant_id="tenant-a")
        db = QueueSession(FakeResult(one=other))
        with pytest.raises(HTTPException) as exc:
            await user_management.create_user(
                db,
                actor,
                UserCreateRequest(username="dup", password="new-pass-1"),
            )
        assert exc.value.status_code == 409
        assert db.committed == 0

    @pytest.mark.asyncio
    async def test_superadmin_list_filters_and_pagination_sql(self):
        actor = _actor()
        db = QueueSession(FakeResult(one=0), FakeResult(rows=[]))
        total, rows = await user_management.list_users(
            db,
            actor,
            tenant_id="tenant-a",
            role="analyst",
            is_active=True,
            limit=5,
            offset=10,
        )
        assert (total, rows) == (0, [])
        sql = str(db.statements[1].compile(compile_kwargs={"literal_binds": True}))
        assert "users.tenant_id = 'tenant-a'" in sql
        assert "users.role = 'analyst'" in sql
        assert "users.is_active IS true" in sql
        assert "LIMIT 5 OFFSET 10" in sql

    @pytest.mark.asyncio
    async def test_missing_user_404(self):
        actor = _actor()
        with pytest.raises(HTTPException) as exc:
            await user_management.update_user(
                QueueSession(FakeResult(one=None)),
                actor,
                "ghost",
                UserUpdateRequest(is_active=False),
            )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_commit_integrity_error_maps_to_409(self):
        actor = _actor()

        class IntegritySession(QueueSession):
            async def commit(self):
                self.committed += 1
                raise IntegrityError("insert", {}, Exception("duplicate"))

        db = IntegritySession(FakeResult(one=None))
        with pytest.raises(HTTPException) as exc:
            await user_management.create_user(
                db,
                actor,
                UserCreateRequest(username="race", password="new-pass-1"),
            )
        assert exc.value.status_code == 409
        assert db.rolled_back == 1


class TestTenantAdminMatrix:
    @pytest.mark.asyncio
    async def test_create_allowed_in_own_tenant(self):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")
        db = QueueSession(FakeResult(one=None))
        created = await user_management.create_user(
            db,
            actor,
            UserCreateRequest(username="analyst1", password="new-pass-1"),
        )
        assert created.tenant_id == "tenant-a"
        assert created.role == "analyst"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            UserCreateRequest(username="other1", password="new-pass-1", tenant_id="tenant-b"),
            UserCreateRequest(username="root2", password="new-pass-1", role="superadmin"),
        ],
    )
    async def test_create_denied_cross_tenant_or_superadmin(self, payload):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")
        db = QueueSession()
        with pytest.raises(HTTPException) as exc:
            await user_management.create_user(db, actor, payload)
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_list_forces_own_tenant_and_rejects_cross_tenant(self):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")
        db = QueueSession(FakeResult(one=0), FakeResult(rows=[]))
        total, rows = await user_management.list_users(db, actor)
        assert (total, rows) == (0, [])
        sql = str(db.statements[1].compile(compile_kwargs={"literal_binds": True}))
        assert "users.tenant_id = 'tenant-a'" in sql

        with pytest.raises(HTTPException) as exc:
            await user_management.list_users(db, actor, tenant_id="tenant-b")
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_update_denied_other_tenant_superadmin_and_superadmin_role(self):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")

        with pytest.raises(HTTPException) as exc:
            await user_management.update_user(
                QueueSession(FakeResult(one=make_user(username="bob", tenant_id="tenant-b"))),
                actor,
                "bob",
                UserUpdateRequest(role="admin"),
            )
        assert exc.value.status_code == 403

        with pytest.raises(HTTPException) as exc:
            await user_management.update_user(
                QueueSession(FakeResult(one=make_user(username="root", tenant_id="tenant-a", role="superadmin"))),
                actor,
                "root",
                UserUpdateRequest(is_active=False),
            )
        assert exc.value.status_code == 403

        target = make_user(username="bob", tenant_id="tenant-a", role="analyst")
        with pytest.raises(HTTPException) as exc:
            await user_management.update_user(
                QueueSession(FakeResult(one=target)),
                actor,
                "bob",
                UserUpdateRequest(role="superadmin"),
            )
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_update_allowed_role_and_bumps_token_version(self):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")
        target = make_user(username="bob", tenant_id="tenant-a", role="analyst", token_version=2)
        db = QueueSession(FakeResult(one=target))
        updated = await user_management.update_user(
            db,
            actor,
            "bob",
            UserUpdateRequest(role="admin"),
        )
        assert updated.role == "admin"
        assert updated.token_version == 3
        assert db.committed == 1

    @pytest.mark.asyncio
    async def test_reset_allowed_own_tenant_denied_other(self):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")
        target = make_user(username="bob", tenant_id="tenant-a", password_hash=hash_password("old-pass-1"))
        db = QueueSession(FakeResult(one=target))
        await user_management.reset_password(
            db, actor, "bob", ResetPasswordRequest(new_password="new-pass-12")
        )
        assert verify_password("new-pass-12", target.password_hash)
        assert target.token_version == 1

        with pytest.raises(HTTPException) as exc:
            await user_management.reset_password(
                QueueSession(FakeResult(one=make_user(username="eve", tenant_id="tenant-b"))),
                actor,
                "eve",
                ResetPasswordRequest(new_password="new-pass-12"),
            )
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_tenants_for_tenant_admin_is_scoped(self):
        actor = _actor(role="admin", tenant="tenant-a", username="ta")
        db = QueueSession(FakeResult(rows=[("tenant-a", 2, 1)]))
        summaries = await user_management.list_tenants(db, actor)
        assert summaries[0].tenant_id == "tenant-a"
        sql = str(db.statements[0].compile(compile_kwargs={"literal_binds": True}))
        assert "users.tenant_id = 'tenant-a'" in sql

    @pytest.mark.asyncio
    async def test_analyst_denied_at_service_layer(self):
        actor = _actor(role="analyst", tenant="tenant-a", username="an")
        with pytest.raises(HTTPException) as exc:
            await user_management.list_users(QueueSession(), actor)
        assert exc.value.status_code == 403


class TestSelfProtection:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            UserUpdateRequest(is_active=False),
            UserUpdateRequest(role="admin"),
            UserUpdateRequest(tenant_id="tenant-b"),
        ],
    )
    async def test_admin_cannot_lock_self_out(self, payload):
        actor = _actor(role="superadmin", tenant="platform", username="root")
        with pytest.raises(HTTPException) as exc:
            await user_management.update_user(
                QueueSession(FakeResult(one=actor)),
                actor,
                "root",
                payload,
            )
        assert exc.value.status_code == 400


class TestTokenInvalidation:
    @pytest.mark.asyncio
    async def test_deactivate_invalidates_old_token_and_login_403(self):
        actor = _actor()
        target = make_user(
            username="bob",
            tenant_id="tenant-a",
            password_hash=hash_password("bob-pass-1"),
            token_version=0,
        )
        old_token = create_access_token("bob", "analyst", token_version=0)

        await user_management.update_user(
            QueueSession(FakeResult(one=target)),
            actor,
            "bob",
            UserUpdateRequest(is_active=False),
        )
        assert target.token_version == 1

        with pytest.raises(HTTPException) as exc:
            await user_from_token(old_token, FakeSession(one=target))
        assert exc.value.status_code == 401

        with pytest.raises(HTTPException) as exc:
            await auth_api.login(
                auth_api.LoginRequest(username="bob", password="bob-pass-1"),
                http_request=_http_request(),
                db=FakeSession(one=target),
            )
        assert exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_reset_password_invalidates_old_token_and_accepts_new(self):
        actor = _actor()
        target = make_user(
            username="bob",
            tenant_id="tenant-a",
            password_hash=hash_password("old-pass-1"),
            token_version=0,
        )
        old_token = create_access_token("bob", "analyst", token_version=0)

        await user_management.reset_password(
            QueueSession(FakeResult(one=target)),
            actor,
            "bob",
            ResetPasswordRequest(new_password="new-pass-12"),
        )
        assert target.token_version == 1

        with pytest.raises(HTTPException) as exc:
            await user_from_token(old_token, FakeSession(one=target))
        assert exc.value.status_code == 401

        login = await auth_api.login(
            auth_api.LoginRequest(username="bob", password="new-pass-12"),
            http_request=_http_request(),
            db=FakeSession(one=target),
        )
        assert login.username == "bob"

        with pytest.raises(HTTPException) as exc:
            await auth_api.login(
                auth_api.LoginRequest(username="bob", password="old-pass-1"),
                http_request=_http_request(),
                db=FakeSession(one=target),
            )
        assert exc.value.status_code == 401


class _RouteSession:
    """供 TestClient 用：识别鉴权查询、count、列表查询与创建前重名查询。"""

    def __init__(self, actor, rows=None):
        self.actor = actor
        self.rows = rows or []
        self.added = []
        self.committed = 0

    async def execute(self, stmt):
        sql = str(stmt)
        if "count(" in sql and "FROM users" in sql:
            return FakeResult(one=0)
        if "ORDER BY users.username" in sql:
            return FakeResult(rows=self.rows)
        if "GROUP BY users.tenant_id" in sql:
            return FakeResult(rows=[])
        params = stmt.compile().params
        if self.actor is not None and self.actor.username in params.values():
            return FakeResult(one=self.actor)
        return FakeResult(one=None)

    def add(self, obj):
        self.added.append(obj)

    async def commit(self):
        self.committed += 1

    async def rollback(self):
        return None


def _client_with_db(actor):
    from fastapi.testclient import TestClient
    from app import app as fastapi_app
    from app.database import get_db

    session = _RouteSession(actor)

    async def override():
        yield session

    fastapi_app.dependency_overrides[get_db] = override
    return TestClient(fastapi_app), fastapi_app, session


class TestRoutes:
    def test_auth_disabled_returns_403(self):
        from fastapi.testclient import TestClient
        from app import app as fastapi_app

        settings.auth_enabled = False
        client = TestClient(fastapi_app)
        assert client.get("/api/admin/users").status_code == 403
        assert client.get("/api/admin/tenants").status_code == 403

    def test_analyst_returns_403(self):
        settings.auth_enabled = True
        actor = _actor(role="analyst", tenant="tenant-a", username="analyst")
        client, app_ref, _ = _client_with_db(actor)
        try:
            token = create_access_token(actor.username, actor.role)
            resp = client.get(
                "/api/admin/users",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 403
        finally:
            app_ref.dependency_overrides.clear()

    def test_create_returns_201_without_password_hash(self):
        settings.auth_enabled = True
        actor = _actor()
        client, app_ref, session = _client_with_db(actor)
        try:
            token = create_access_token(actor.username, actor.role)
            resp = client.post(
                "/api/admin/users",
                json={
                    "username": "new.user",
                    "password": "new-pass-1",
                    "tenant_id": "tenant-a",
                    "role": "admin",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 201, resp.text
            body = resp.json()
            assert body["tenant_id"] == "tenant-a"
            assert "password_hash" not in body
            assert "token_version" not in body
            assert session.committed == 1
        finally:
            app_ref.dependency_overrides.clear()

    @pytest.mark.parametrize(
        "query",
        ["limit=0", "limit=201", "offset=-1"],
    )
    def test_list_pagination_bounds_return_422(self, query):
        settings.auth_enabled = True
        actor = _actor()
        client, app_ref, _ = _client_with_db(actor)
        try:
            token = create_access_token(actor.username, actor.role)
            resp = client.get(
                f"/api/admin/users?{query}",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 422
        finally:
            app_ref.dependency_overrides.clear()

    def test_list_returns_envelope(self):
        settings.auth_enabled = True
        actor = _actor()
        client, app_ref, _ = _client_with_db(actor)
        try:
            token = create_access_token(actor.username, actor.role)
            resp = client.get(
                "/api/admin/users?limit=10&offset=0",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 200
            assert resp.json() == {"total": 0, "items": []}
        finally:
            app_ref.dependency_overrides.clear()
