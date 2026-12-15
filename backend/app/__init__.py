"""Agentic RAG 企业智能搜索与自动调研系统 - FastAPI 应用入口。

## 为什么是「工厂 + 模块级 __getattr__」而不是顶层直接建 app

`python -m app.mcp_server`（MCP stdio 模式）只需要 MCP Server 单例，但 Python 在
执行 `app.mcp_server` 之前必然先执行包初始化 `app/__init__.py`。若这里就构造
FastAPI 应用，会连带发生三件对 stdio 完全无意义的事：

1. 导入全部业务 router、挂载 `/static` 与 `/mcp` 子应用、打印 `[mcp] 已挂载 ...`；
2. `app.mcp_server` 会被本文件先 import 一次（`sys.modules` 里留下记录），随后
   runpy 又把它当 `__main__` 执行一遍，于是触发
   `RuntimeWarning: 'app.mcp_server' found in sys.modules after import of package
   'app', but prior to execution of 'app.mcp_server'; this may result in
   unpredictable behaviour`；
3. 整个进程白跑一遍 FastAPI 构造与建库引擎（asyncpg 引擎创建虽不连库，但也不必要）。

改成惰性构造后，`import app` 不再有任何副作用，`app.mcp_server` 也不会被提前导入。

## 兼容性（重要）

uvicorn 的 `import_from_string` 走的是 `importlib.import_module` + `getattr`，
而模块级 `__getattr__`（PEP 562）对 `getattr` 同样生效，因此以下写法全部保持不变：

    uvicorn app:app --port 8000          # README / docs 里的既有命令，无需改
    python -m uvicorn app:app --port 8000
    from app import app                  # 测试与脚本里的既有写法

需要「显式构造一个干净实例」时（例如要断言中间件栈或依赖覆盖的测试）用
`create_app()`；`app` 这个模块属性始终是「首次访问时构造并缓存的单例」。
"""
import sys
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.config import settings
from app.database import AsyncSessionLocal, engine, ensure_schema
from app.middleware import RequestTimingMiddleware
from app.logging_config import configure_logging
from app.security import get_current_user, require_admin
from app.security_guard import PromptInjectionError

logger = logging.getLogger(__name__)

# 纯静态前端目录（backend/static/）
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

# MCP 相关对象：由 create_app() 在构造应用时填充（惰性，避免 import app 的副作用）。
# 保留为模块属性是为了兼容既有测试/脚本对 app.mcp_starlette_app 的访问。
mcp_starlette_app = None
mcp_mount_app = None
MCPAuthMiddleware = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：建表 + 种子管理员 + 后台任务恢复 + MCP session manager 初始化，关闭时释放。"""
    configure_logging()
    await ensure_schema()

    # 鉴权开启时：先过启动护栏（拒绝占位密钥/默认口令），再幂等创建默认管理员
    if settings.auth_enabled:
        from app.security import ensure_admin_user, validate_security_settings

        validate_security_settings()
        async with AsyncSessionLocal() as session:
            await ensure_admin_user(session)

    # F15：进程被杀后，后台入库任务与报告会永远停在 queued/running/generating。
    # 启动时收敛它们（僵尸任务 → failed，可恢复任务 → 重新排队并调度）。
    # 恢复失败只记日志，不阻塞启动——否则一次脏数据就能让服务起不来。
    if settings.startup_recovery_enabled:
        try:
            from app.services.job_recovery import run_startup_recovery

            await run_startup_recovery()
        except Exception:
            logger.exception("启动恢复失败（不阻塞启动）")
    else:
        logger.info("启动恢复已关闭（STARTUP_RECOVERY_ENABLED=false）")

    # MCP 子应用是 Starlette mount，框架不会自动执行其 lifespan；
    # 这里手动进入（内部会初始化 session manager 的 task group，否则请求报
    # "Task group is not initialized"）。优先取 app.state（构造时写入），
    # 退化到模块全局，保证即使有人手工拼 FastAPI 也不会静默跳过初始化。
    inner_mcp_app = getattr(app.state, "mcp_starlette_app", None) or mcp_starlette_app
    if inner_mcp_app is not None:
        async with inner_mcp_app.router.lifespan_context(inner_mcp_app):
            yield
    else:
        yield

    # 关闭：先取消启动恢复派生的后台任务（不等它们跑完，否则一次长入库会堵死退出），
    # 再释放引擎。被取消的任务停在 running，下次启动会按同一套规则再次恢复。
    try:
        from app.services.job_recovery import cancel_background_tasks

        await cancel_background_tasks()
    except Exception:
        logger.exception("回收启动恢复后台任务失败")

    await engine.dispose()


def create_app() -> FastAPI:
    """构造 FastAPI 应用（每次调用返回新实例；模块级 `app` 是对它的单例缓存）。

    **为什么需要能反复新建实例**（不只是为了惰性）：MCP 的
    `StreamableHTTPSessionManager.run()` 每个实例只允许进入一次——SDK 用
    `_has_started` 标志守着，第二次进入 lifespan 直接抛
    `RuntimeError: StreamableHTTPSessionManager .run() can only be called once per
    instance`。所以任何需要"再启动一次"的场景（测试里反复 `with TestClient(...)`、
    多次进入 lifespan）都必须拿一个新实例，不能复用模块级单例。
    测试侧对应 `tests/conftest.py` 的 `fresh_app` 夹具。

    生产的 uvicorn 只启动一次进程，不受这条约束影响。
    """
    global mcp_starlette_app, mcp_mount_app, MCPAuthMiddleware

    # 业务 router 的导入放在函数内：stdio 模式只跑 MCP，不需要这些模块
    from app import models  # noqa: F401  确保 ORM 模型注册到 metadata（建表）
    from app.api import admin, auth, dashboard, documents, report, search

    # MCP Server（Streamable HTTP，远程客户端直连）：暴露混合检索 / Agentic 问答 /
    # 调研报告 / 知识库统计四个工具。mcp_starlette_app 保持内层 Starlette 应用
    # （lifespan 要用它的 router）；对外挂载时再包一层 Bearer 鉴权（mcp_mount_app）。
    if settings.mcp_enabled:
        from app.mcp_server import MCPAuthMiddleware as _MCPAuthMiddleware
        from app.mcp_server import get_mcp_app

        MCPAuthMiddleware = _MCPAuthMiddleware
        mcp_starlette_app = get_mcp_app()
        mcp_mount_app = _MCPAuthMiddleware(mcp_starlette_app)

    app = FastAPI(
        title="Agentic RAG 企业智能搜索系统",
        description="基于多步检索规划 + 混合检索 + 引用溯源的企业知识管理平台",
        version="1.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(PromptInjectionError)
    async def prompt_injection_handler(_request, exc: PromptInjectionError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    app.state.mcp_starlette_app = mcp_starlette_app

    # 先注册 Timing 再注册 CORS：add_middleware 是 insert(0)，后添加的位于最外层，
    # 这样 CORS 真正包在最外面（预检请求不进入业务中间件）
    app.add_middleware(RequestTimingMiddleware)

    # CORS 白名单：只放行明确的本地开发来源（不能写 "*"——配合凭证会被浏览器拒绝，
    # 且 Starlette 会回显任意 Origin，等于全放行）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://localhost:3000"],
        allow_credentials=False,  # 纯 Bearer Token 方案，无需 Cookie 凭证
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由（先于静态挂载，避免 /static 挂载吞掉 /api 路由）
    # 鉴权接线：业务路由统一挂 get_current_user（auth_enabled=False 时依赖直接放行，
    # 开发演示零改动；置 True 后除 /api/health 与 /api/auth/login 外全部需 Bearer Token，
    # /api/admin/* 额外要求 admin 角色）
    protected = [Depends(get_current_user)]
    admin_only = [Depends(require_admin)]
    app.include_router(auth.router, prefix="/api/auth", tags=["鉴权"])
    app.include_router(documents.router, prefix="/api/documents", tags=["文档管理"], dependencies=protected)
    app.include_router(search.router, prefix="/api/search", tags=["搜索问答"], dependencies=protected)
    app.include_router(report.router, prefix="/api/reports", tags=["调研报告"], dependencies=protected)
    app.include_router(dashboard.router, prefix="/api/dashboard", tags=["运营看板"], dependencies=protected)
    app.include_router(admin.router, prefix="/api/admin", tags=["运维管理"], dependencies=admin_only)

    @app.get("/", include_in_schema=False)
    async def index():
        """首页：返回前端单页应用"""
        return FileResponse(STATIC_DIR / "index.html")

    # 静态资源（CSS/JS 等），挂在 /static 下
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/api/health")
    async def health_check():
        return {"status": "ok", "version": "1.1.0"}

    @app.get("/api/ready")
    async def readiness_check():
        try:
            async with AsyncSessionLocal() as session:
                await session.execute(text("SELECT 1"))
        except Exception as exc:
            logger.exception("readiness database check failed")
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "database": "unavailable"},
            )
        return {"status": "ready", "database": "ok"}

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(request: Request):
        if not settings.metrics_enabled:
            return JSONResponse(status_code=404, content={"detail": "metrics disabled"})
        if settings.metrics_token and request.headers.get("x-metrics-token") != settings.metrics_token:
            return JSONResponse(status_code=401, content={"detail": "invalid metrics token"})
        try:
            from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
        except ImportError:
            return JSONResponse(status_code=503, content={"detail": "prometheus-client not installed"})
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # MCP Server 挂载（放最后，避免路径冲突）。挂的是包了一层 Bearer 鉴权的
    # mcp_mount_app。stdio 模式下 stdout 是 JSON-RPC 通道，因此启动信息一律走 stderr
    if mcp_mount_app is not None:
        app.mount("/mcp", mcp_mount_app, name="mcp")
        print(
            f"[mcp] MCP Server 已挂载: http://localhost:{settings.port}/mcp/ (Streamable HTTP)",
            file=sys.stderr,
        )

    return app


# 惰性单例：首次访问 app 属性时才构造（PEP 562 模块级 __getattr__）
_app: Optional[FastAPI] = None


def __getattr__(name: str):
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
