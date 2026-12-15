"""JWT 鉴权测试（单元 + TestClient 集成，不依赖真实 DB / LLM）。

集成用例（TestProtectedRoutesWiring / TestLoginRateLimit / TestMCPAuth）覆盖
2026-09-22 代码审查的 P0 回归：鉴权开关必须真的拦住业务路由，而不是空转。
第二轮（同日）补上四个残留回归：限流器容量有界、跨用户名喷洒、时序抹平、
改密后旧令牌失效。

bcrypt 成本由 conftest.py 的 autouse 夹具降到 4（≈0.8ms/次，生产 cost 12 实测约
0.2s/次），整套用例因此从分钟级回到秒级。
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app import settings
from app.security import (
    create_access_token,
    decode_token,
    ensure_admin_user,
    get_current_user,
    hash_password,
    validate_security_settings,
    verify_password,
    verify_password_async,
)
from tests.fakes import FakeSession, fake_db_override, make_user


class TestPasswordHashing:
    def test_hash_verify_roundtrip(self):
        hashed = hash_password("s3cret-pass")
        assert hashed != "s3cret-pass"  # 存的是哈希不是明文
        assert verify_password("s3cret-pass", hashed) is True
        assert verify_password("wrong-pass", hashed) is False

    def test_hash_has_random_salt(self):
        assert hash_password("same") != hash_password("same")  # 同密码不同盐

    def test_verify_bad_hash_returns_false(self):
        assert verify_password("x", "not-a-valid-hash") is False

    def test_hash_long_password_truncated_not_crash(self):
        # bcrypt 5.x 对 >72 字节口令抛 ValueError，hash/verify 必须截断而非崩溃
        hashed = hash_password("a" * 100)
        assert verify_password("a" * 100, hashed) is True

    def test_hash_multibyte_long_password(self):
        # 中文口令 24 字即到 72 字节上限
        hashed = hash_password("密" * 30)  # 90 字节
        assert verify_password("密" * 30, hashed) is True

    def test_truncation_matches_bcrypt_semantics(self):
        # 72 字节之后的部分不参与哈希（截断语义与 bcrypt 一致）
        hashed = hash_password("a" * 72 + "DIFFERENT-TAIL")
        assert verify_password("a" * 72 + "OTHER-TAIL", hashed) is True

    def test_bcrypt_rounds_default_is_strong(self):
        """conftest 把 cost 降到 4 提速，但**生产默认值必须是 12**，别把测试优化带进线上。"""
        assert settings.__class__.model_fields["bcrypt_rounds"].default == 12
        assert hash_password("x", rounds=4).count("$") == 3  # $2b$04$... 成本字段可解析


class TestJWT:
    def test_token_roundtrip(self):
        token = create_access_token("alice", "admin")
        payload = decode_token(token)
        assert payload["sub"] == "alice"
        assert payload["role"] == "admin"
        assert payload["pv"] == 0  # 令牌版本声明，默认 0

    def test_expired_token_rejected(self):
        # 真正生成一个已过期的令牌（exp 在过去），过期路径必须被拒
        token = create_access_token("alice", "admin", expires_minutes=-1)
        with pytest.raises(HTTPException) as exc:
            decode_token(token)
        assert exc.value.status_code == 401

    def test_decode_garbage_raises_401_generic_detail(self):
        with pytest.raises(HTTPException) as exc:
            decode_token("garbage.token.value")
        assert exc.value.status_code == 401
        # 对外信息统一，不回传 jose 内部异常文本（避免信息泄露）
        assert exc.value.detail == "无效或过期的令牌"


class TestLoginFlow:
    """登录接口逻辑（fake DB）"""

    def _http_request(self):
        return SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))

    @pytest.mark.asyncio
    async def test_login_success(self):
        from app.api.auth import LoginRequest, login

        user = make_user(username="alice", role="admin",
                         password_hash=hash_password("pw"), is_active=True)
        resp = await login(
            LoginRequest(username="alice", password="pw"),
            http_request=self._http_request(),
            db=FakeSession(one=user),
        )
        assert resp.token_type == "bearer"
        assert resp.username == "alice"
        assert decode_token(resp.access_token)["sub"] == "alice"

    @pytest.mark.asyncio
    async def test_login_wrong_password(self):
        from app.api.auth import LoginRequest, login

        user = make_user(password_hash=hash_password("pw"))
        with pytest.raises(HTTPException) as exc:
            await login(
                LoginRequest(username="alice", password="wrong"),
                http_request=self._http_request(),
                db=FakeSession(one=user),
            )
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_login_unknown_user(self):
        from app.api.auth import LoginRequest, login

        with pytest.raises(HTTPException) as exc:
            await login(
                LoginRequest(username="nobody", password="pw"),
                http_request=self._http_request(),
                db=FakeSession(one=None),  # 用户不存在
            )
        assert exc.value.status_code == 401  # 与密码错误返回一致，不泄露用户名

    @pytest.mark.asyncio
    async def test_login_disabled_user_403(self):
        from app.api.auth import LoginRequest, login

        user = make_user(password_hash=hash_password("pw"), is_active=False)
        with pytest.raises(HTTPException) as exc:
            await login(
                LoginRequest(username="alice", password="pw"),
                http_request=self._http_request(),
                db=FakeSession(one=user),
            )
        assert exc.value.status_code == 403  # 账号停用分支

    @pytest.mark.asyncio
    async def test_missing_user_still_performs_bcrypt_check(self, monkeypatch):
        """用户不存在时不能短路跳过 bcrypt，否则 804ms vs 28ms 的耗时差可枚举用户名。"""
        import app.security as security
        from app.api.auth import LoginRequest, login

        seen = []
        real_verify = security.verify_password

        def spy(plain, hashed):
            seen.append(hashed)
            return real_verify(plain, hashed)

        monkeypatch.setattr(security, "verify_password", spy)

        with pytest.raises(HTTPException):
            await login(
                LoginRequest(username="ghost", password="whatever"),
                http_request=self._http_request(),
                db=FakeSession(one=None),
            )
        assert seen, "用户不存在时也必须执行一次 bcrypt 校验（抹平时序差）"
        assert seen[0] == security._dummy_password_hash()

    @pytest.mark.asyncio
    async def test_verify_password_async_handles_none_hash(self):
        assert await verify_password_async("anything", None) is False


class TestGetCurrentUser:
    @pytest.mark.asyncio
    async def test_disabled_auth_returns_none(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", False)
        user = await get_current_user(credentials=None, db=AsyncMock())
        assert user is None

    @pytest.mark.asyncio
    async def test_enabled_auth_missing_credentials(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", True)
        with pytest.raises(HTTPException) as exc:
            await get_current_user(credentials=None, db=AsyncMock())
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_enabled_auth_valid_token(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", True)
        user = make_user(username="alice", role="admin")
        creds = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials=create_access_token("alice", "admin")
        )
        got = await get_current_user(credentials=creds, db=FakeSession(one=user))
        assert got is user

    @pytest.mark.asyncio
    async def test_stale_token_version_rejected(self, monkeypatch):
        """改密后 token_version 增大，旧令牌（pv 落后）必须立刻 401。"""
        monkeypatch.setattr(settings, "auth_enabled", True)
        user = make_user(username="alice", role="admin", token_version=3)
        creds = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials=create_access_token("alice", "admin", token_version=0)
        )
        with pytest.raises(HTTPException) as exc:
            await get_current_user(credentials=creds, db=FakeSession(one=user))
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_matching_token_version_accepted(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", True)
        user = make_user(username="alice", role="admin", token_version=3)
        creds = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials=create_access_token("alice", "admin", token_version=3)
        )
        assert await get_current_user(credentials=creds, db=FakeSession(one=user)) is user


class TestEnsureAdminUser:
    @pytest.mark.asyncio
    async def test_seed_when_missing(self, monkeypatch):
        monkeypatch.setattr(settings, "admin_username", "admin")
        monkeypatch.setattr(settings, "admin_password", "admin123")

        class FakeResult:
            def scalar_one_or_none(self):
                return None  # 不存在 → 创建

        db = AsyncMock()
        db.execute = AsyncMock(return_value=FakeResult())
        db.add = MagicMock()  # AsyncSession.add 是同步方法

        await ensure_admin_user(db)

        db.add.assert_called_once()
        seeded = db.add.call_args[0][0]
        assert seeded.username == "admin"
        assert seeded.role == settings.admin_role
        assert verify_password("admin123", seeded.password_hash)
        db.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_skip_when_exists(self):
        class FakeResult:
            def scalar_one_or_none(self):
                return make_user(username="admin")

        db = AsyncMock()
        db.execute = AsyncMock(return_value=FakeResult())

        await ensure_admin_user(db)
        db.add.assert_not_called()


class TestValidateSecuritySettings:
    """启动护栏：占位密钥 / 默认口令在 auth_enabled=true 时必须拒绝启动"""

    def test_pass_when_auth_disabled(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", False)
        monkeypatch.setattr(settings, "jwt_secret", "dev-placeholder-secret-change-before-production")
        monkeypatch.setattr(settings, "admin_password", "admin123")
        validate_security_settings()  # 不应抛错

    def test_reject_placeholder_secret(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "jwt_secret", "dev-placeholder-secret-change-before-production")
        monkeypatch.setattr(settings, "admin_password", "strong-pass")
        with pytest.raises(RuntimeError, match="JWT_SECRET"):
            validate_security_settings()

    def test_reject_env_example_template_secret(self, monkeypatch):
        # 照抄 .env.example 的示例值上线，同样必须被拦住
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "jwt_secret", "change-this-to-a-random-secret-at-least-32-chars")
        monkeypatch.setattr(settings, "admin_password", "strong-pass")
        with pytest.raises(RuntimeError, match="JWT_SECRET"):
            validate_security_settings()

    def test_reject_short_secret(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "jwt_secret", "abc123")
        monkeypatch.setattr(settings, "admin_password", "strong-pass")
        with pytest.raises(RuntimeError, match="JWT_SECRET"):
            validate_security_settings()

    def test_reject_default_password(self, monkeypatch):
        monkeypatch.setattr(settings, "auth_enabled", True)
        monkeypatch.setattr(settings, "jwt_secret", "x" * 48)
        monkeypatch.setattr(settings, "admin_password", "admin123")
        with pytest.raises(RuntimeError, match="ADMIN_PASSWORD"):
            validate_security_settings()


class TestChangePassword:
    @pytest.mark.asyncio
    async def test_change_password_success(self):
        from app.api.auth import ChangePasswordRequest, change_password

        user = make_user(password_hash=hash_password("old-pass-1"), role="analyst")
        db = FakeSession(one=user)
        resp = await change_password(
            ChangePasswordRequest(old_password="old-pass-1", new_password="new-pass-12"),
            user=user,
            db=db,
        )
        assert resp["status"] == "ok"
        assert verify_password("new-pass-12", user.password_hash)
        assert db.committed == 1

    @pytest.mark.asyncio
    async def test_change_password_wrong_old(self):
        from app.api.auth import ChangePasswordRequest, change_password

        user = make_user(password_hash=hash_password("old-pass-1"), role="analyst")
        with pytest.raises(HTTPException) as exc:
            await change_password(
                ChangePasswordRequest(old_password="WRONG", new_password="new-pass-12"),
                user=user,
                db=FakeSession(one=user),
            )
        assert exc.value.status_code == 401
        assert verify_password("old-pass-1", user.password_hash)  # 未被改动

    @pytest.mark.asyncio
    async def test_change_password_bumps_token_version(self):
        """改密必须让 token_version 前进，否则泄露的旧令牌还能用满有效期。"""
        from app.api.auth import ChangePasswordRequest, change_password
        from app.security import user_from_token

        user = make_user(username="alice", password_hash=hash_password("old-pass-1"),
                         token_version=0)
        old_token = create_access_token("alice", "analyst", token_version=0)

        await change_password(
            ChangePasswordRequest(old_password="old-pass-1", new_password="new-pass-12"),
            user=user,
            db=FakeSession(one=user),
        )
        assert user.token_version == 1

        with pytest.raises(HTTPException) as exc:
            await user_from_token(old_token, FakeSession(one=user))
        assert exc.value.status_code == 401


def _enable_auth(monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)


class TestProtectedRoutesWiring:
    """P0-1 回归：auth_enabled=true 时业务路由必须 401，公共路由放行。

    TestClient 不用 with 上下文 → 不触发 lifespan（不连库、不起 MCP session）。
    """

    @pytest.fixture(autouse=True)
    def _auth(self, monkeypatch):
        _enable_auth(monkeypatch)

    def _client(self):
        from fastapi.testclient import TestClient

        from app import app as fastapi_app

        return TestClient(fastapi_app)

    def test_business_routes_reject_missing_token(self):
        client = self._client()
        cases = [
            ("get", "/api/documents"),
            ("post", "/api/search/chat"),
            ("post", "/api/search/feedback"),
            ("get", "/api/reports"),
            ("post", "/api/reports/generate"),
            ("get", "/api/dashboard/stats"),
            ("get", "/api/admin/bm25_status"),
            ("delete", "/api/documents/1"),
        ]
        for method, path in cases:
            resp = getattr(client, method)(path)
            assert resp.status_code == 401, (
                f"{method.upper()} {path} 无 Token 应返回 401，实际 {resp.status_code}（鉴权接线失效）"
            )

    def test_business_routes_accept_valid_token(self, fake_db):
        """正向路径：带合法 Token 必须真的放行到处理器（只测拒绝会漏掉“拦太狠”）。"""
        client = self._client()
        fake_db(make_user(username="admin", role="admin"))
        token = create_access_token("admin", "admin")
        for method, path in [("get", "/api/documents"), ("get", "/api/reports")]:
            resp = getattr(client, method)(path, headers={"Authorization": f"Bearer {token}"})
            assert resp.status_code == 200, f"{method.upper()} {path} -> {resp.status_code}"

    def test_admin_routes_require_admin_role(self, fake_db):
        """角色隔离：analyst 令牌访问 /api/admin/* 必须 403，而不是 401 或放行。"""
        client = self._client()
        fake_db(make_user(username="bob", role="analyst"))
        token = create_access_token("bob", "analyst")
        resp = client.get("/api/admin/bm25_status", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 403
        assert resp.json()["detail"] == "需要管理员权限"

    def test_health_and_login_remain_public(self, fake_db):
        client = self._client()
        assert client.get("/api/health").status_code == 200
        # 登录接口不受 Bearer 依赖拦截：进到处理器后按凭证错误返回 401
        resp = client.post("/api/auth/login", json={"username": "x", "password": "y"})
        assert resp.status_code == 401
        assert resp.json()["detail"] == "用户名或密码错误"
        assert client.get("/api/auth/me").status_code == 401  # me 受保护

    def test_valid_token_accepted(self):
        from fastapi.testclient import TestClient

        from app import app as fastapi_app
        from app.database import get_db

        user = make_user(username="alice", role="analyst")
        fastapi_app.dependency_overrides[get_db] = fake_db_override(user)
        try:
            client = TestClient(fastapi_app)
            token = create_access_token("alice", "analyst")
            resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
            assert resp.status_code == 200
            assert resp.json() == {
                "username": "alice",
                "tenant_id": "default",
                "role": "analyst",
                "is_active": True,
            }
        finally:
            fastapi_app.dependency_overrides.pop(get_db, None)


class TestLoginRateLimit:
    """P0-4 + 第二轮残留回归：限流必须同时覆盖 user 维度与 ip 维度，且容量有上界。"""

    def _client(self):
        from fastapi.testclient import TestClient

        from app import app as fastapi_app

        return TestClient(fastapi_app)

    def test_blocked_after_repeated_failures(self, fake_db):
        from app.api.auth import settings as auth_settings

        fake_db(None)
        client = self._client()
        limit = auth_settings.login_max_failures
        body = {"username": "bruteforcer", "password": "wrong"}
        for _ in range(limit):
            assert client.post("/api/auth/login", json=body).status_code == 401
        assert client.post("/api/auth/login", json=body).status_code == 429

    def test_password_spraying_across_usernames_blocked(self, fake_db):
        """换用户名的密码喷洒：单靠 IP+用户名 分键会被完全绕过，必须靠 ip 维度拦住。"""
        from app.api.auth import settings as auth_settings

        fake_db(None)
        client = self._client()
        limit = auth_settings.login_max_ip_failures
        codes = [
            client.post("/api/auth/login", json={"username": f"user{i}", "password": "P@ssw0rd"})
            .status_code
            for i in range(limit + 1)
        ]
        assert codes[:limit] == [401] * limit
        assert codes[limit] == 429, f"同 IP 换用户名喷洒未被拦截：{codes}"

    def test_failure_store_is_bounded(self):
        """键里含用户名，容量必须有上界，否则刷不同用户名可把内存打满。"""
        from app.api.auth import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(max_failures=5, window_s=60.0, max_keys=50)
        for i in range(500):
            limiter.record_failure(f"10.0.0.1:victim{i:04d}")
        assert len(limiter) <= 50, f"限流器键数 {len(limiter)} 超出容量上限"

    def test_successful_login_clears_counter(self, fake_db):
        from app.api.auth import _LOGIN_FAILURES, _client_ip

        user = make_user(username="alice", password_hash=hash_password("pw"))
        fake_db(user)
        client = self._client()
        key = "testclient:alice"
        assert _client_ip(SimpleNamespace(client=SimpleNamespace(host="testclient"))) == "testclient"

        assert client.post("/api/auth/login", json={"username": "alice", "password": "bad"}).status_code == 401
        assert len(_LOGIN_FAILURES) == 1
        assert client.post("/api/auth/login", json={"username": "alice", "password": "pw"}).status_code == 200
        assert len(_LOGIN_FAILURES) == 0, f"登录成功后应清空该键：{key} 仍残留"


class TestMCPAuth:
    """P0-3 回归：auth_enabled=true 时 MCP 端点必须要求 Bearer Token。

    base_url 显式用 localhost：MCP SDK 的 DNS rebinding 防护会拒绝非 localhost Host。
    """

    @pytest.fixture(autouse=True)
    def _auth(self, monkeypatch):
        _enable_auth(monkeypatch)

    def _client(self):
        from fastapi.testclient import TestClient

        from app import app as fastapi_app

        return TestClient(fastapi_app, base_url="http://localhost:8000")

    def test_mcp_requires_token(self):
        resp = self._client().post(
            "/mcp/",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2025-03-26"}},
        )
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"

    def test_mcp_rejects_invalid_token(self):
        resp = self._client().post(
            "/mcp/",
            headers={"Authorization": "Bearer not-a-real-token"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2025-03-26"}},
        )
        assert resp.status_code == 401

    def test_mcp_rejects_deactivated_user(self, monkeypatch):
        """MCP 中间件改成查库后，停用用户的令牌也必须被拒（原实现只验签名）。"""
        import app.mcp_server as mcp_server

        monkeypatch.setattr(mcp_server, "AsyncSessionLocal", _FakeSessionFactory(
            make_user(username="alice", is_active=False)
        ))
        resp = self._client().post(
            "/mcp/",
            headers={"Authorization": f"Bearer {create_access_token('alice', 'admin')}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2025-03-26"}},
        )
        assert resp.status_code == 401

    def test_mcp_rejects_stale_token_version(self, monkeypatch):
        import app.mcp_server as mcp_server

        monkeypatch.setattr(mcp_server, "AsyncSessionLocal", _FakeSessionFactory(
            make_user(username="alice", token_version=7)
        ))
        resp = self._client().post(
            "/mcp/",
            headers={"Authorization": f"Bearer {create_access_token('alice', 'admin')}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2025-03-26"}},
        )
        assert resp.status_code == 401


class _FakeSessionFactory:
    """冒充 async_sessionmaker：`async with AsyncSessionLocal() as db` 可用。"""

    def __init__(self, user):
        self._user = user

    def __call__(self):
        return _FakeSessionCtx(self._user)


class _FakeSessionCtx:
    def __init__(self, user):
        self._session = FakeSession(one=user)

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *exc):
        return False


# ── F02：管理员租户边界 ───────────────────────────────────


class TestEnsureAdminUserRole:
    """种子管理员的角色由 ADMIN_ROLE 决定，且升级单向、不降级。"""

    class _OneResult:
        def __init__(self, user):
            self._user = user

        def scalar_one_or_none(self):
            return self._user

    def _db(self, user):
        db = AsyncMock()
        db.execute = AsyncMock(return_value=self._OneResult(user))
        db.add = MagicMock()
        return db

    @pytest.mark.asyncio
    async def test_existing_admin_is_upgraded_to_superadmin(self, monkeypatch):
        monkeypatch.setattr(settings, "admin_role", "superadmin")
        user = make_user(username="admin", role="admin")
        db = self._db(user)

        await ensure_admin_user(db)

        assert user.role == "superadmin"
        db.add.assert_not_called()  # 只升级，不重建
        db.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_existing_analyst_is_upgraded_to_superadmin(self, monkeypatch):
        monkeypatch.setattr(settings, "admin_role", "superadmin")
        user = make_user(username="admin", role="analyst")
        db = self._db(user)

        await ensure_admin_user(db)

        assert user.role == "superadmin"
        db.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_existing_superadmin_is_not_committed_again(self, monkeypatch):
        monkeypatch.setattr(settings, "admin_role", "superadmin")
        user = make_user(username="admin", role="superadmin")
        db = self._db(user)

        await ensure_admin_user(db)

        assert user.role == "superadmin"
        db.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_configured_admin_never_downgrades_existing_superadmin(self, monkeypatch):
        """把 ADMIN_ROLE 配成 admin 时，已存在的超管不能被自动降级（否则会锁死运维接口）。"""
        monkeypatch.setattr(settings, "admin_role", "admin")
        user = make_user(username="admin", role="superadmin")
        db = self._db(user)

        await ensure_admin_user(db)

        assert user.role == "superadmin"
        db.commit.assert_not_awaited()


class TestAdminRoleMatrix:
    """角色矩阵：bm25 运维接口只对平台超管开放（租户管理员也是 403）。"""

    @pytest.fixture(autouse=True)
    def _auth(self, monkeypatch):
        _enable_auth(monkeypatch)

    def _client(self):
        from fastapi.testclient import TestClient

        from app import app as fastapi_app

        return TestClient(fastapi_app)

    def _headers(self, role, username="who"):
        return {"Authorization": f"Bearer {create_access_token(username, role)}"}

    def test_analyst_cannot_reach_bm25(self, fake_db):
        fake_db(make_user(username="bob", role="analyst"))
        resp = self._client().get("/api/admin/bm25_status", headers=self._headers("analyst", "bob"))
        assert resp.status_code == 403

    @pytest.mark.parametrize("method, path", [
        ("get", "/api/admin/bm25_status"),
        ("post", "/api/admin/bm25_rebuild"),
    ])
    def test_tenant_admin_cannot_touch_platform_bm25(self, fake_db, method, path):
        fake_db(make_user(username="ta", role="admin", tenant_id="tenant-a"))
        resp = getattr(self._client(), method)(path, headers=self._headers("admin", "ta"))
        assert resp.status_code == 403, f"租户管理员不应能调用平台级 {path}"
        assert resp.json()["detail"] == "需要平台超级管理员权限"

    def _bm25_db(self, user):
        """按 SQL 形态分派的会话替身：users 查询回当前用户，其余查询回空/0。

        不能用通用的 FakeSession：它把同一个 `one` 返回给所有查询，`bm25_status`
        会把 User 当成 BM25IndexState 行去读 `saved_at`。
        """
        from app import app as fastapi_app
        from app.database import get_db

        class _Result:
            def __init__(self, one=None, count=0):
                self._one, self._count = one, count

            def scalar_one_or_none(self):
                return self._one

            def scalar_one(self):
                return self._count

            def scalar(self):
                return self._count

            def scalars(self):
                return self

            def all(self):
                return []

        class _Session:
            async def execute(self, stmt):
                sql = str(stmt).lower()
                if "users" in sql:
                    return _Result(one=user)
                if "bm25_index_state" in sql:
                    return _Result(one=None)
                return _Result(count=0)

            async def commit(self):
                return None

            async def close(self):
                return None

        async def _override():
            yield _Session()

        fastapi_app.dependency_overrides[get_db] = _override

    def test_superadmin_can_inspect_bm25(self, monkeypatch):
        from app.api import admin as admin_mod

        user = make_user(username="root", role="superadmin")
        self._bm25_db(user)

        async def fake_load_snapshot(_db):
            return None

        monkeypatch.setattr(admin_mod, "load_snapshot", fake_load_snapshot)
        resp = self._client().get(
            "/api/admin/bm25_status", headers=self._headers("superadmin", "root")
        )
        assert resp.status_code == 200, resp.text
        assert "pg_snapshot" in resp.json()

    def test_bm25_open_when_auth_disabled(self, monkeypatch):
        from app.api import admin as admin_mod

        monkeypatch.setattr(settings, "auth_enabled", False)
        self._bm25_db(None)

        async def fake_load_snapshot(_db):
            return None

        monkeypatch.setattr(admin_mod, "load_snapshot", fake_load_snapshot)
        resp = self._client().get("/api/admin/bm25_status")
        assert resp.status_code == 200, resp.text


class _RowsResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


class _RecordingSession:
    """记录 execute 收到的语句，用于断言租户过滤真的拼进了 SQL。"""

    def __init__(self, rows=None, documents=None):
        self.statements: list = []
        self._rows = rows or []
        self.commits = 0
        # F15：僵尸任务收敛时会 db.get(Document, ...) 修文档状态
        self.documents = documents or {}
        self.gets: list = []

    async def execute(self, stmt):
        self.statements.append(stmt)
        return _RowsResult(self._rows)

    async def get(self, _model, pk):
        self.gets.append(pk)
        return self.documents.get(pk)

    async def commit(self):
        self.commits += 1


def _compiled(stmt) -> tuple[str, dict]:
    from sqlalchemy.dialects import postgresql

    compiled = stmt.compile(dialect=postgresql.dialect())
    return str(compiled), dict(compiled.params)


class TestRecoverIngestionJobsTenantBoundary:
    """F02：恢复入库任务必须按租户过滤；租户管理员无法恢复其他租户的任务。"""

    @staticmethod
    def _job(job_id=7):
        return SimpleNamespace(id=job_id, status="running", attempts=0, max_attempts=3)

    @pytest.fixture(autouse=True)
    def _noop_job(self, monkeypatch):
        """BackgroundTasks 只入队不执行，但把执行体换成 no-op 以免真连库。"""
        from app.api import admin as admin_mod

        async def noop(_job_id):
            return None

        monkeypatch.setattr(admin_mod, "run_ingestion_job", noop)

    @pytest.mark.asyncio
    async def test_tenant_admin_statement_is_filtered_to_own_tenant(self, monkeypatch):
        from fastapi import BackgroundTasks

        from app.api import admin as admin_mod

        monkeypatch.setattr(settings, "auth_enabled", True)
        job = self._job()
        db = _RecordingSession([job])
        user = make_user(username="ta", role="admin", user_id=1, tenant_id="tenant-a")

        result = await admin_mod.recover_ingestion_jobs(BackgroundTasks(), None, db, user)

        sql, params = _compiled(db.statements[0])
        assert "JOIN documents" in sql or "join documents" in sql
        assert "documents.tenant_id" in sql, f"缺少租户过滤：{sql}"
        assert "tenant-a" in [str(v) for v in params.values()]
        assert result == {"recovered": 1, "job_ids": [job.id]}
        assert job.status == "queued"
        assert db.commits == 1

    @pytest.mark.asyncio
    async def test_tenant_admin_cannot_recover_other_tenant(self, monkeypatch):
        from fastapi import BackgroundTasks

        from app.api import admin as admin_mod

        monkeypatch.setattr(settings, "auth_enabled", True)
        user = make_user(username="ta", role="admin", user_id=1, tenant_id="tenant-a")
        db = _RecordingSession()

        with pytest.raises(HTTPException) as exc:
            await admin_mod.recover_ingestion_jobs(BackgroundTasks(), "tenant-b", db, user)
        assert exc.value.status_code == 403
        assert db.statements == []  # 拦在建查询之前

    @pytest.mark.asyncio
    async def test_superadmin_can_filter_by_tenant(self, monkeypatch):
        from fastapi import BackgroundTasks

        from app.api import admin as admin_mod

        monkeypatch.setattr(settings, "auth_enabled", True)
        user = make_user(username="root", role="superadmin", user_id=9, tenant_id="default")
        db = _RecordingSession()

        await admin_mod.recover_ingestion_jobs(BackgroundTasks(), "tenant-b", db, user)

        sql, params = _compiled(db.statements[0])
        assert "documents.tenant_id" in sql
        assert "tenant-b" in [str(v) for v in params.values()]

    @pytest.mark.asyncio
    async def test_auth_disabled_recovers_across_all_tenants(self, monkeypatch):
        from fastapi import BackgroundTasks

        from app.api import admin as admin_mod

        monkeypatch.setattr(settings, "auth_enabled", False)
        db = _RecordingSession()

        await admin_mod.recover_ingestion_jobs(BackgroundTasks(), None, db, None)

        sql, _ = _compiled(db.statements[0])
        assert "documents.tenant_id" not in sql, f"演示模式不应被租户过滤：{sql}"

    @pytest.mark.asyncio
    async def test_zombie_job_is_failed_instead_of_recovered(self, monkeypatch):
        """F15：尝试次数耗尽的僵尸任务此前被 `attempts < max_attempts` 静默跳过、
        永远卡在 running；现在必须收敛为 failed 且不出现在 job_ids 里。"""
        from fastapi import BackgroundTasks

        from app.api import admin as admin_mod

        monkeypatch.setattr(settings, "auth_enabled", False)
        zombie = SimpleNamespace(
            id=8, status="running", attempts=3, max_attempts=3, document_id=42, error=None
        )
        document = SimpleNamespace(id=42, status="parsing")
        db = _RecordingSession([zombie], documents={42: document})

        result = await admin_mod.recover_ingestion_jobs(BackgroundTasks(), None, db, None)

        assert result == {"recovered": 0, "job_ids": []}
        assert zombie.status == "failed"
        assert "最大重试次数" in zombie.error
        assert document.status == "error"
        assert db.gets == [42]
        assert db.commits == 1
