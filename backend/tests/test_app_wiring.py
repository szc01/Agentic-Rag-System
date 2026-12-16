"""应用接线回归测试：CORS 白名单与中间件顺序。

覆盖 2026-09-22 代码审查 P0-2（allow_origins=["*"] + allow_credentials=True 会回显
任意 Origin 并允许凭证，等于全放行）与 P3-2（add_middleware 是 insert(0)，
后添加的位于最外层，此前实际顺序与文档相反）。
"""
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from app import app as fastapi_app
from app.middleware import RequestTimingMiddleware


@pytest.fixture
def client():
    return TestClient(fastapi_app)


class TestCORSHardening:
    def test_foreign_origin_not_echoed(self, client):
        resp = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") is None, (
            "任意来源不应拿到 ACAO 回显（* + credentials 等于全放行）"
        )
        assert resp.headers.get("access-control-allow-credentials") != "true"

    def test_allowed_dev_origin_echoed(self, client):
        resp = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    def test_wildcard_not_in_allow_origins(self):
        cors = next(m for m in fastapi_app.user_middleware if m.cls is CORSMiddleware)
        assert "*" not in cors.kwargs["allow_origins"]
        assert cors.kwargs["allow_credentials"] is False


class TestMiddlewareOrder:
    def test_cors_is_outermost(self):
        """CORS 必须包在最外层：预检请求不应进入业务中间件。"""
        stack = [m.cls for m in fastapi_app.user_middleware]
        assert stack[0] is CORSMiddleware
        assert stack[1] is RequestTimingMiddleware

    def test_request_id_header_is_present(self, client):
        response = client.get("/api/health")
        assert response.headers.get("x-request-id")

    def test_prometheus_metrics_endpoint(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "# HELP" in response.text


class TestLifespanWiring:
    """lifespan 守门用例：真正进入并退出一次。

    MCP 子应用是 mount，框架不会自动跑它的 lifespan，主应用要手动进入其
    router.lifespan_context（否则 session manager 的 task group 未初始化）。
    因此传给 mount 的对象与传给 lifespan 的对象不是同一个——一旦把鉴权中间件
    包装对象直接当内层应用用，应用会在启动瞬间 AttributeError。这条用例
    （以及 MCP 401 用例走的是未启动 lifespan 的 TestClient）就是那类改动的守门人。

    用 `fresh_app` 而非模块级单例：`StreamableHTTPSessionManager.run()` 每个实例
    只能进入一次（SDK 有 `_has_started` 标志），复用单例会让后续用例随机炸。
    """

    @pytest.mark.asyncio
    async def test_lifespan_starts_and_stops(self, fresh_app):
        import app as app_pkg

        async with app_pkg.lifespan(fresh_app):
            # 内层应用必须仍可取到 router（供 lifespan_context），挂载的才是鉴权包装
            assert hasattr(app_pkg.mcp_starlette_app, "router")
            assert not isinstance(app_pkg.mcp_starlette_app, app_pkg.MCPAuthMiddleware)
            assert isinstance(app_pkg.mcp_mount_app, app_pkg.MCPAuthMiddleware)
