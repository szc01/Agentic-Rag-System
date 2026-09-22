"""`python -m app.mcp_server`（stdio 模式）的回归守门用例。

## 背景（2026-09-22 优化）

`app/__init__.py` 原先在**模块顶层**构造 FastAPI 应用，并 `from app.mcp_server
import MCPAuthMiddleware, get_mcp_app`。于是 `python -m app.mcp_server` 启动 stdio
服务器时会发生两件不该发生的事：

1. **RuntimeWarning**：包初始化已经 import 过 `app.mcp_server`，runpy 随后又把它
   当 `__main__` 执行一遍 —— `'app.mcp_server' found in sys.modules after import
   of package 'app', but prior to execution of 'app.mcp_server'`。
2. **白跑一遍 FastAPI 构造**：导入全部业务 router、挂载 `/static` 与 `/mcp`、
   往 stderr 打印 `[mcp] MCP Server 已挂载 ...`。对只跑 stdio 的进程纯属浪费，
   而且 stderr 里混入无关注册信息会干扰本地调试。

改成「`create_app()` 工厂 + 模块级 `__getattr__` 惰性单例」后两条都消失，同时
`uvicorn app:app` / `from app import app` 的既有写法**完全不受影响**（uvicorn 的
`import_from_string` 走 `getattr`，PEP 562 模块 `__getattr__` 同样生效）。

## 为什么必须起真子进程

这两个不变量都是「模块首次导入时的行为」，而 pytest 进程里 `app` 与
`app.mcp_server` 早被其它用例导入过，进程内断言恒为假阳性/假阴性。

## 握手用例为什么必须「逐条等响应」

原来的写法是一次把三条消息灌进 stdin 再关（pipelining），遇到 EOF 取消竞态
而 flaky。原因与修法见 `tests/stdio_session.py` 的模块说明，这里不再重复。
"""
import subprocess
import sys

import pytest

from tests.stdio_session import BACKEND_DIR, StdioSession

# 子进程里的 MCP stdio 握手脚本：断言包导入无副作用
_IMPORT_PROBE = (
    "import sys, app;"
    " print(app._app is None and 'app.mcp_server' not in sys.modules,"
    " 'app.mcp_server' in sys.modules, app._app is not None)"
)

_INIT_REQUEST = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "pytest-stdio-guard", "version": "0.1"},
    },
}
_INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
_TOOLS_LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def _run(payload_or_code, args):
    """起一个子进程（cwd=backend，继承环境与 .env），统一超时与解码。

    只适合「把 stdin 一次性灌完就关」且**只关心内联方法响应**的场景（如纯
    `import` 探针）。需要逐条交互握手时用 `StdioSession`（见 tests/stdio_session.py）。
    """
    return subprocess.run(
        args,
        cwd=str(BACKEND_DIR),
        input=payload_or_code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )


class TestStdioEntry:
    """stdio 入口的两个不变量：包导入无副作用 + 协议握手无告警。"""

    @pytest.mark.subprocess
    def test_import_app_package_is_side_effect_free(self):
        """`import app` 不应构造 FastAPI，也不应提前导入 app.mcp_server。

        这是消除 RuntimeWarning 的**根因**：只有包初始化不再碰 app.mcp_server，
        runpy 执行时 sys.modules 里才不会有重复条目。
        """
        proc = _run(None, [sys.executable, "-c", _IMPORT_PROBE])
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "True False False", (
            "import app 有副作用：期望 (惰性 True, 未导入 mcp_server False, 未构造 app False)，"
            f"实际 {proc.stdout.strip()!r}\nstderr:\n{proc.stderr}"
        )

    @pytest.mark.subprocess
    def test_stdio_handshake_has_no_runtime_warning_and_lists_tools(self):
        """真实子进程跑完整握手：initialize → initialized → tools/list。

        同时守住三件事：
          1. stderr 无 RuntimeWarning（本题的核心）；
          2. stdout 是**纯** JSON-RPC 通道（逐行可解析，无启动信息污染）；
          3. 四个工具确实注册并可被外部客户端发现。

        逐条交互而非一次性灌 stdin —— 原因见 tests/stdio_session.py 的模块说明。
        """
        with StdioSession([sys.executable, "-m", "app.mcp_server"]) as session:
            session.send(_INIT_REQUEST)
            init_response = session.wait_for_id(1)
            # initialize 的响应拿到后才发后续 —— 真实客户端的顺序，也避开 EOF 取消竞态。
            session.send(_INITIALIZED)
            session.send(_TOOLS_LIST)
            tools_response = session.wait_for_id(2)

        stderr = session.stderr_text
        assert session.proc.returncode == 0, f"stdio 进程异常退出\nstderr:\n{stderr}"
        assert "RuntimeWarning" not in stderr, (
            "app/__init__.py 又变成在导入期构造应用 / 导入 app.mcp_server 了：\n" + stderr
        )
        assert "'app.mcp_server' found in sys.modules" not in stderr
        assert session.unparsable == [], f"stdout 混入非 JSON-RPC 行：{session.unparsable}"

        server_info = init_response["result"]["serverInfo"]
        assert server_info["name"], "serverInfo.name 不能为空"
        assert init_response["result"]["protocolVersion"]

        names = {t["name"] for t in tools_response["result"]["tools"]}
        assert {"hybrid_search", "agentic_search", "generate_report", "knowledge_base_stats"} <= names, (
            f"工具注册缺失，实际 {sorted(names)}"
        )


class TestCreateAppFactory:
    """工厂本身的接线（进程内、无子进程开销）。"""

    def test_create_app_returns_fresh_instances(self):
        """create_app() 每次返回新实例 —— 测试里要一个干净应用时不能拿到共享单例。"""
        import app as app_pkg

        first = app_pkg.create_app()
        second = app_pkg.create_app()
        assert first is not second
        assert first is not app_pkg.app

    def test_lazy_singleton_is_cached(self):
        """模块属性 app 是单例：多次访问返回同一对象（uvicorn/测试都依赖这一点）。"""
        import app as app_pkg

        assert app_pkg.app is app_pkg.app
