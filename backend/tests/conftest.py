"""pytest 全局夹具。

两件事集中在这里，避免每个用例各写一遍：

1. **测试提速**：bcrypt 默认 cost 12（本机实测单次 ≈ 0.2s），鉴权用例里几十次
   哈希/校验会把整套测试拖慢数倍。autouse 夹具把 `settings.bcrypt_rounds` 调到 4
   （≈0.8ms），整套用例回到秒级。生产默认值仍由 config.py 保证为 12，
   并有 `test_bcrypt_rounds_default_is_strong` 守住这一点。
2. **状态隔离**：登录限流器是模块级内存对象，鉴权相关用例必须互相隔离；
   `dependency_overrides` 是全局可变状态，用例挂了也要能还原。
"""
import pytest

from app import settings


@pytest.fixture(autouse=True)
def fast_bcrypt(monkeypatch):
    """全测试统一使用低成本 bcrypt（仅测试进程内生效）。"""
    from app.security import _dummy_password_hash

    monkeypatch.setattr(settings, "bcrypt_rounds", 4)
    _dummy_password_hash.cache_clear()  # 占位哈希也随 cost 一起重建
    yield
    _dummy_password_hash.cache_clear()


@pytest.fixture(autouse=True)
def clean_login_rate_limits():
    """每个用例前后都清空登录限流器，避免跨用例串味。"""
    from app.api.auth import reset_login_rate_limits

    reset_login_rate_limits()
    yield
    reset_login_rate_limits()


@pytest.fixture(autouse=True)
def clean_request_rate_limiters():
    """F32：请求限流/每用户 LLM 配额也是进程内单例，逐用例清空避免计数累积。"""
    from app.rate_limit import reset_rate_limiters

    reset_rate_limiters()
    yield
    reset_rate_limiters()


@pytest.fixture(autouse=True)
def isolate_query_embedding_cache(monkeypatch):
    """测试不依赖本机 Redis 里上一轮跑测残留的查询向量缓存。

    ``TestQueryPrefix`` 会断言模型确实被 encode；若该查询命中上次写入 Redis 的
    缓存向量，模型不会加载，断言会随本机是否运行 Redis 而波动。需要验证缓存的
    用例（test_embedding_cache.py）会自行注入 fake 缓存实例。
    """
    from app.services import embedding_cache

    monkeypatch.setattr(embedding_cache.query_embedding_cache, "_enabled", False)


@pytest.fixture(autouse=True)
def restore_app_state():
    """用例结束后还原 app 的全局可变状态（dependency_overrides / auth_enabled）。"""
    from app import app as fastapi_app

    original_auth = settings.auth_enabled
    yield
    fastapi_app.dependency_overrides.clear()
    settings.auth_enabled = original_auth


@pytest.fixture(autouse=True)
def reset_llm_circuit_breaker():
    """F09：熔断器是**进程内单例**，必须逐用例复位。

    否则「某个用例先把熔断打开」会让后续用例一进来就被短路，结果取决于用例顺序。
    """
    from app.services.llm import llm_circuit_breaker

    llm_circuit_breaker.reset()
    yield
    llm_circuit_breaker.reset()


@pytest.fixture
def fake_db():
    """覆盖 get_db：所有查询恒返回指定用户（默认 None），使测试不依赖 Postgres。

    用法：`fake_db.set(User(...))` / 直接 `fake_db(None)`。
    """
    from app import app as fastapi_app
    from app.database import get_db
    from tests.fakes import fake_db_override

    def install(user=None):
        override = fake_db_override(user)
        fastapi_app.dependency_overrides[get_db] = override
        return override

    install()
    yield install
    fastapi_app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def auth_on(monkeypatch):
    """开启鉴权（默认关闭，与 .env 现状一致）。"""
    monkeypatch.setattr(settings, "auth_enabled", True)
    return True


@pytest.fixture
def fresh_app(monkeypatch):
    """新建一个 FastAPI 实例（不复用模块级单例 `app`），并把建库副作用打桩掉。

    为什么必须每次新建，而不是复用 `from app import app`：

    `StreamableHTTPSessionManager.run()` **每个实例只允许进入一次**。SDK 的
    `streamable_http_manager.py` 里有 `_has_started` 标志，第二次进入直接抛
    `RuntimeError: StreamableHTTPSessionManager .run() can only be called once per
    instance`。模块级 `app` 的 lifespan 一旦被某个用例进入过，**之后任何**再进入
    它的用例都会炸——而且失败点取决于用例执行顺序，极难排查。

    所以凡是「真正要走 lifespan」的用例（`with TestClient(...)` 这种上下文管理器
    写法、或手工 `async with lifespan(app)`），一律用本夹具拿新实例；只是发请求、
    不进入 lifespan 的用例（例如断言 401 的 MCP 鉴权用例）继续用单例即可。

    生产的 uvicorn 只会启动一次，不受这条约束影响。
    """
    import app as app_pkg

    async def _noop_ensure_schema():
        return None  # 不连真实 Postgres

    monkeypatch.setattr(app_pkg, "ensure_schema", _noop_ensure_schema)
    monkeypatch.setattr(app_pkg.settings, "auth_enabled", False)
    # F15：默认关闭启动恢复——否则每条走 lifespan 的用例都会尝试连真实数据库。
    # 需要验证启动恢复本身的用例（tests/test_job_recovery.py）自行把它改回 True。
    monkeypatch.setattr(app_pkg.settings, "startup_recovery_enabled", False)
    return app_pkg.create_app()
