"""对照 2026-09-22 代码审查报告的证据表逐项复现验证（只读，不改仓库状态）。

覆盖三轮：
  · 第一轮 P0/P1/P2/P3 修复项；
  · 第二轮（同日）4 个残留项：限流器容量有界、跨用户名喷洒、时序枚举抹平、改密后旧令牌失效；
  · 第三轮（同日优化）本轮新发现：MCP 校验异常语义（ValueError → ToolError）、
    stdio 与 FastAPI 构造解耦、DNS rebinding 白名单可配置、thread_id 归属前缀、
    bm25 快照列类型统一为 JSONB、以及「SDK 只内联 initialize」这一前提的防复发守卫
    （它决定了 stdio 握手用例必须逐条等响应，见 backend/tests/stdio_session.py）。

用法：cd backend && ../.venv/Scripts/python.exe ../scripts/verify_review_fixes.py
退出码 0 = 全部通过；任一 FAIL 返回 1。
"""
import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app import app as fastapi_app  # noqa: E402
from app.config import settings  # noqa: E402
from app.database import get_db  # noqa: E402
from app.models.user import User  # noqa: E402
from app.security import create_access_token  # noqa: E402

PASS, FAIL, SKIP = "\033[32mPASS\033[0m", "\033[31mFAIL\033[0m", "\033[33mSKIP\033[0m"
results = []
skipped = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{PASS if ok else FAIL}] {name} {detail}")


def skip(name, why):
    skipped.append(name)
    print(f"  [{SKIP}] {name} {why}")


# 让 /api/auth/* 等能查到用户，避免依赖真实 Postgres
class _R:
    def __init__(self, user):
        self._user = user

    def scalar_one_or_none(self):
        return self._user

    def scalar(self):
        return 0

    def scalars(self):
        return self

    def all(self):
        return []


class _S:
    def __init__(self, user):
        self._user = user
        self.commits = 0

    async def execute(self, _q):
        return _R(self._user)

    async def commit(self):
        self.commits += 1

    def add(self, _obj):  # AsyncSession.add 是同步方法
        return None


_state = {"user": None}


async def _override():
    yield _S(_state["user"])


def use_user(user):
    _state["user"] = user


fastapi_app.dependency_overrides[get_db] = _override
settings.auth_enabled = True
# 提速：cost 12 单次 ≈0.2s（本机实测），本脚本要跑几十次；时序那一节会临时调回 12
settings.bcrypt_rounds = 4
from app.security import _dummy_password_hash  # noqa: E402

_dummy_password_hash.cache_clear()

from app.api.auth import reset_login_rate_limits  # noqa: E402

reset_login_rate_limits()

ADMIN = User(id=1, username="alice", password_hash="x", role="admin", is_active=True,
             token_version=0)
ANALYST = User(id=2, username="bob", password_hash="x", role="analyst", is_active=True,
               token_version=0)
client = TestClient(fastapi_app, base_url="http://localhost:8000")

print("\n=== P0-1 鉴权接线：业务路由的红/绿灯 ===")
use_user(ADMIN)
for method, path, expect in [
    ("GET", "/api/documents", 401),
    ("GET", "/api/dashboard/stats", 401),
    ("DELETE", "/api/documents/1", 401),
    ("POST", "/api/search/chat", 401),
    ("GET", "/api/admin/bm25_status", 401),
]:
    r = getattr(client, method.lower())(path)
    check(f"{method} {path}", r.status_code == expect, f"-> {r.status_code}（期望 {expect}）")

r = client.get("/api/health")
check("GET /api/health 仍公开", r.status_code == 200, f"-> {r.status_code}")

token = create_access_token("alice", "admin", token_version=0)
r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
check("GET /api/auth/me 带 token 放行", r.status_code == 200, f"-> {r.status_code} {r.text[:60]}")

r = client.get("/api/documents", headers={"Authorization": f"Bearer {token}"})
check("GET /api/documents 带 token 放行（正向路径）", r.status_code == 200, f"-> {r.status_code}")

use_user(ANALYST)
r = client.get("/api/admin/bm25_status",
               headers={"Authorization": f"Bearer {create_access_token('bob', 'analyst')}"})
check("analyst 访问 /api/admin/* 得 403（角色隔离）", r.status_code == 403, f"-> {r.status_code}")

print("\n=== P0-2 CORS：任意来源不应回显 + 带凭证 ===")
use_user(ADMIN)
evil = {"Origin": "https://evil.example.com"}
r = client.get("/api/health", headers=evil)
acao, acac = r.headers.get("access-control-allow-origin"), r.headers.get("access-control-allow-credentials")
check("evil.example.com 无 ACAO 回显", acao is None, f"-> ACAO={acao!r} ACAC={acac!r}")
check("不回显 credentials=true", acac != "true", f"-> ACAC={acac!r}")
pre = client.options("/api/documents", headers={**evil, "Access-Control-Request-Method": "GET"})
check("evil 预检不放行", pre.headers.get("access-control-allow-origin") is None, f"-> {pre.status_code}")
good = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
check("localhost:5173 正常放行", good.headers.get("access-control-allow-origin") == "http://localhost:5173")

print("\n=== P0-3 MCP 端点鉴权：伪造 Host 也不应匿名可用 ===")
init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
r = client.post("/mcp/", json=init, headers={"Host": "localhost:8000"})
check("Host=localhost 无 token -> 401", r.status_code == 401, f"-> {r.status_code}")
r = client.post("/mcp/", json=init, headers={"Host": "localhost:8000", "Authorization": "Bearer forged"})
check("伪造 token -> 401", r.status_code == 401, f"-> {r.status_code}")
r = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers={"Host": "localhost:8000"})
check("tools/list 无 token -> 401", r.status_code == 401, f"-> {r.status_code}")

use_user(User(id=3, username="alice", password_hash="x", role="admin", is_active=False))

# MCP 中间件自己开 session（不走 get_db 依赖），这里把一个假 sessionmaker 换进去，
# 让「停用用户 / 令牌版本落后」两条判定也能脱离 Postgres 验证。
import app.mcp_server as _mcp_server  # noqa: E402


class _SessCtx:
    def __init__(self, user):
        self._s = _S(user)

    async def __aenter__(self):
        return self._s

    async def __aexit__(self, *exc):
        return False


def _fake_sessionmaker(user):
    return lambda: _SessCtx(user)


_real_sessionmaker = _mcp_server.AsyncSessionLocal
_mcp_server.AsyncSessionLocal = _fake_sessionmaker(_state["user"])
try:
    r = client.post("/mcp/", json=init,
                    headers={"Host": "localhost:8000", "Authorization": f"Bearer {token}"})
    check("停用用户的令牌 -> 401（MCP 也查库了）", r.status_code == 401, f"-> {r.status_code}")

    _mcp_server.AsyncSessionLocal = _fake_sessionmaker(
        User(id=1, username="alice", password_hash="x", role="admin", is_active=True,
             token_version=9)
    )
    r = client.post("/mcp/", json=init,
                    headers={"Host": "localhost:8000", "Authorization": f"Bearer {token}"})
    check("令牌版本落后的令牌 -> 401", r.status_code == 401, f"-> {r.status_code}")

    use_user(None)
    _mcp_server.AsyncSessionLocal = _fake_sessionmaker(None)
    r = client.post("/mcp/", json=init,
                    headers={"Host": "localhost:8000", "Authorization": f"Bearer {token}"})
    check("已删除用户的令牌 -> 401", r.status_code == 401, f"-> {r.status_code}")
finally:
    _mcp_server.AsyncSessionLocal = _real_sessionmaker

print("\n=== P1-2 启动护栏 ===")
from app.security import validate_security_settings  # noqa: E402

use_user(ADMIN)
settings.jwt_secret = "dev-placeholder-secret-change-before-production"
try:
    validate_security_settings()
    check("占位符 JWT_SECRET 被拒", False, "-> 未抛错")
except RuntimeError as e:
    check("占位符 JWT_SECRET 被拒", True, f"-> RuntimeError: {str(e)[:36]}…")
settings.jwt_secret = "x" * 48
settings.admin_password = "admin123"
try:
    validate_security_settings()
    check("默认口令 admin123 被拒", False, "-> 未抛错")
except RuntimeError as e:
    check("默认口令 admin123 被拒", True, f"-> RuntimeError: {str(e)[:36]}…")

print("\n=== P3-2 中间件顺序（index 0 = 最外层）===")
from app.middleware import RequestTimingMiddleware  # noqa: E402

stack = [m.cls.__name__ for m in fastapi_app.user_middleware]
check("CORS 位于最外层", bool(stack) and stack[0] == "CORSMiddleware", f"-> {stack}")
check("Timing 在其内", len(stack) > 1 and stack[1] == "RequestTimingMiddleware", f"-> {stack}")

print("\n=== P1-4 SSE 耗时记全程（非 TTFB）===")
logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s", stream=sys.stdout)
from fastapi import FastAPI  # noqa: E402
from starlette.responses import StreamingResponse  # noqa: E402

DELAY_S = 0.5
probe = FastAPI()
probe.add_middleware(RequestTimingMiddleware)


@probe.get("/stream")
async def _stream():
    async def gen():
        yield b"data: a\n\n"
        await asyncio.sleep(DELAY_S)
        yield b"data: b\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


cap = _Capture()
access_logger = logging.getLogger("access")
access_logger.addHandler(cap)
t0 = time.perf_counter()
TestClient(probe).get("/stream")
wall_ms = (time.perf_counter() - t0) * 1000
access_logger.removeHandler(cap)

import re  # noqa: E402

stream_lines = [m for m in cap.lines if "/stream" in m]
logged_ms = float(re.search(r"\((\d+(?:\.\d+)?) ms\)", stream_lines[-1]).group(1)) if stream_lines else 0.0
# 断言而非打印：日志耗时必须覆盖完整响应体（旧实现只记到 TTFB ≈ 个位数毫秒）
check(
    "流式响应日志耗时覆盖全程",
    logged_ms >= DELAY_S * 1000 * 0.8 and logged_ms <= wall_ms * 1.5,
    f"-> 日志 {logged_ms:.0f}ms / 墙钟 {wall_ms:.0f}ms",
)

print("\n=== P1-1 bcrypt 72 字节 ===")
from app.security import hash_password, verify_password  # noqa: E402

try:
    h = hash_password("a" * 100)
    check("100 字节口令不再抛 ValueError", True, f"-> 哈希长度 {len(h)}")
    check("截断语义一致", verify_password("a" * 72 + "tail1", h) and verify_password("a" * 72 + "tail2", h))
except ValueError as e:
    check("100 字节口令不再抛 ValueError", False, f"-> {e}")

print("\n=== P0-4 登录限流 ===")
from app.api.auth import _LOGIN_FAILURES, _IP_FAILURES  # noqa: E402

use_user(None)
codes = [
    client.post("/api/auth/login", json={"username": "bob", "password": "bad"}).status_code
    for _ in range(settings.login_max_failures + 1)
]
check(
    f"同 IP+用户名 前 {settings.login_max_failures} 次 401、随后 429",
    codes == [401] * settings.login_max_failures + [429],
    f"-> {codes}",
)

reset_login_rate_limits()
codes = [
    client.post("/api/auth/login", json={"username": f"spray{i}", "password": "P@ss"}).status_code
    for i in range(settings.login_max_ip_failures + 1)
]
check(
    "同 IP 换用户名喷洒被 ip 维度拦住（第二轮新增）",
    codes[-1] == 429 and codes[0] == 401,
    f"-> 第 {settings.login_max_ip_failures + 1} 次={codes[-1]}",
)

reset_login_rate_limits()
for i in range(500):
    _LOGIN_FAILURES.record_failure(f"10.0.0.9:victim{i:04d}")
check(
    "限流器键空间有上界（第二轮新增）",
    len(_LOGIN_FAILURES) <= settings.login_max_tracked_keys,
    f"-> 写 500 个键后剩 {len(_LOGIN_FAILURES)}（上限 {settings.login_max_tracked_keys}）",
)
reset_login_rate_limits()

print("\n=== 第二轮残留：时序枚举抹平 ===")
settings.bcrypt_rounds = 12          # 用生产成本量一次真实耗时差
_dummy_password_hash.cache_clear()
real_user = User(id=1, username="admin", password_hash=hash_password("correct-horse"),
                 role="admin", is_active=True, token_version=0)
use_user(real_user)
t0 = time.perf_counter()
client.post("/api/auth/login", json={"username": "admin", "password": "wrong-password"})
exists_ms = (time.perf_counter() - t0) * 1000
reset_login_rate_limits()
use_user(None)
t0 = time.perf_counter()
client.post("/api/auth/login", json={"username": "no-such-user", "password": "wrong-password"})
missing_ms = (time.perf_counter() - t0) * 1000
reset_login_rate_limits()
settings.bcrypt_rounds = 4
_dummy_password_hash.cache_clear()
ratio = max(exists_ms, missing_ms) / max(min(exists_ms, missing_ms), 1)
check(
    "用户存在/不存在耗时同量级（<3x）",
    ratio < 3,
    f"-> 存在 {exists_ms:.0f}ms vs 不存在 {missing_ms:.0f}ms（{ratio:.2f}x）",
)

print("\n=== 第二轮残留：改密后旧令牌立即失效 ===")
pw_user = User(id=4, username="carol", password_hash=hash_password("old-pass-1"),
               role="analyst", is_active=True, token_version=0)
old_token = create_access_token("carol", "analyst", token_version=0)
use_user(pw_user)
from app.api.auth import ChangePasswordRequest, change_password  # noqa: E402


async def _change():
    return await change_password(
        ChangePasswordRequest(old_password="old-pass-1", new_password="new-pass-12"),
        user=pw_user,
        db=_S(pw_user),
    )


asyncio.run(_change())
check("改密后 token_version +1", pw_user.token_version == 1, f"-> {pw_user.token_version}")
r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {old_token}"})
check("旧令牌立即 401", r.status_code == 401, f"-> {r.status_code} {r.text[:50]}")
r = client.get("/api/auth/me", headers={
    "Authorization": f"Bearer {create_access_token('carol', 'analyst', token_version=1)}"
})
check("新令牌可用", r.status_code == 200, f"-> {r.status_code}")

print("\n=== 第二轮残留：DB_ECHO 默认关闭 ===")
check(
    "db_echo 默认 False",
    settings.__class__.model_fields["db_echo"].default is False,
    f"-> 默认值 {settings.__class__.model_fields['db_echo'].default}",
)

print("\n=== 第二轮残留：Markdown 链接协议白名单（node 驱动 md.js）===")
node = shutil.which("node") or r"C:\Users\27809\.workbuddy\binaries\node\versions\22.22.2-3\node.exe"
md_js = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "backend", "static", "js", "md.js")
if not os.path.exists(node) or not os.path.exists(md_js):
    skip("md.js 链接协议白名单", f"（未找到 node={node!r} 或 md.js）")
else:
    script = """
const fs = require('fs');
const w = {};
new Function('window', fs.readFileSync(process.argv[2], 'utf8'))(w);
const md = w.renderMarkdown;
const has = (s) => /<a\\b/i.test(s);
const out = {
  js: has(md('[x](javascript:location=1)')),
  data: has(md('[x](data:text/html,<b>y</b>)')),
  proto_rel: has(md('[x](//evil.example/a)')),
  rel: has(md('[x](./doc.md)')),
  anchor: has(md('[x](#section)')),
  http: has(md('[x](https://ok.example/a?b=1&c=2)')),
  raw_tag: /<script/i.test(md('<script>alert(1)</script>')),
};
process.stdout.write(JSON.stringify(out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
        fh.write(script)
        probe_js = fh.name
    try:
        proc = subprocess.run([node, probe_js, md_js], capture_output=True, text=True, timeout=60)
        import json  # noqa: E402

        got = json.loads(proc.stdout.strip().splitlines()[-1])
        check("javascript: 被降级", got["js"] is False, f"-> {got['js']}")
        check("data: 被降级", got["data"] is False, f"-> {got['data']}")
        check("协议相对 //host 被降级", got["proto_rel"] is False, f"-> {got['proto_rel']}")
        check("相对路径可用（第二轮放宽）", got["rel"] is True, f"-> {got['rel']}")
        check("页内锚点可用（第二轮放宽）", got["anchor"] is True, f"-> {got['anchor']}")
        check("https 外链放行", got["http"] is True, f"-> {got['http']}")
        check("原始 <script> 被转义", got["raw_tag"] is False, f"-> {got['raw_tag']}")
    except Exception as e:  # noqa: BLE001
        check("md.js 链接协议白名单", False, f"-> node 探针失败: {e}")
    finally:
        os.unlink(probe_js)

print("\n=== 第三轮：本轮新发现（MCP 异常语义 / stdio 解耦 / 白名单 / 会话归属）===")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND = os.path.join(_REPO, "backend")

import app.mcp_server as mcp_mod  # noqa: E402

# 1) stdio 入口：不得再触发 RuntimeWarning，也不得被包初始化提前导入
_probe = (
    "import sys, app;"
    " print(app._app is None and 'app.mcp_server' not in sys.modules)"
)
proc = subprocess.run([sys.executable, "-c", _probe], cwd=_BACKEND,
                      capture_output=True, text=True, timeout=180)
check(
    "import app 无副作用（不构造 FastAPI、不提前导入 app.mcp_server）",
    proc.returncode == 0 and proc.stdout.strip() == "True",
    f"-> rc={proc.returncode} out={proc.stdout.strip()!r} err={proc.stderr[-200:]!r}",
)

# 逐条交互握手，**不要**改成「三条一次性灌进 stdin 再关」：
# 非内联方法（tools/call）在 EOF 关停时会被取消，响应可能不落盘 → 偶发假 FAIL。
# 详见 backend/tests/stdio_session.py。
from tests.stdio_session import StdioSession  # noqa: E402

with StdioSession([sys.executable, "-m", "app.mcp_server"], cwd=_BACKEND) as _sess:
    _sess.send({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "verify", "version": "0"}},
    })
    _sess.wait_for_id(1)
    _sess.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    _sess.send({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "hybrid_search", "arguments": {"query": "x" * 3000}},
    })
    _msg2 = _sess.wait_for_id(2)

check(
    "python -m app.mcp_server 无 RuntimeWarning / 无 [mcp] 挂载噪声",
    "RuntimeWarning" not in _sess.stderr_text
    and "[mcp] MCP Server 已挂载" not in _sess.stderr_text,
    "-> stderr 含 RuntimeWarning 或挂载噪声:" + repr(_sess.stderr_text[-300:]),
)
_client_text = "".join(
    c.get("text", "") for c in _msg2.get("result", {}).get("content", [])
)
check(
    "MCP 校验异常消息送达客户端（ToolError 而非 ValueError）",
    "query 过长" in _client_text and "请精简后重试" in _client_text,
    f"-> 客户端 content={_client_text!r}（若只看到 'Error executing tool ...' 说明异常类型退化）",
)

# 防复发：上面「逐条等响应」的做法建立在 SDK 只内联 initialize 之上。
# 若 SDK 升级后语义变了，这条会亮红，提醒重新评估 stdio_session 的做法与注释。
import inspect  # noqa: E402

import mcp.server.runner as _mcp_runner  # noqa: E402

check(
    "SDK 仅内联 initialize（其余方法在 EOF 关停时会被取消 → 须逐条等响应）",
    'inline_methods=frozenset({"initialize"})' in inspect.getsource(_mcp_runner.serve_loop),
    "-> 此断言失败说明 SDK 语义已变，请重看 backend/tests/stdio_session.py 的前提说明",
)

# 2) DNS rebinding 白名单：默认本机 + 可配置（部署到真实域名不 421）
_sec = mcp_mod.get_transport_security()
check(
    "DNS rebinding 白名单显式来自配置（非 SDK 硬编码）",
    _sec.enable_dns_rebinding_protection is True
    and "127.0.0.1:*" in _sec.allowed_hosts
    and "localhost:*" in _sec.allowed_hosts,
    f"-> {_sec.allowed_hosts}",
)
_orig_hosts = settings.mcp_allowed_hosts
settings.mcp_allowed_hosts = "rag.example.com, 10.0.0.5:*"
_sec2 = mcp_mod.get_transport_security()
check(
    "白名单可用 MCP_ALLOWED_HOSTS 覆盖（域名部署可用）",
    _sec2.allowed_hosts == ["rag.example.com", "10.0.0.5:*"],
    f"-> {_sec2.allowed_hosts}",
)
settings.mcp_allowed_hosts = _orig_hosts

# 3) thread_id 归属：能解析出调用方用户名；无头退化为匿名
async def _principal_with_token():
    class _Ctx:
        headers = {"authorization": "Bearer whatever"}

    _orig = mcp_mod.user_from_token

    async def _fake(token, db):
        return ADMIN

    mcp_mod.user_from_token = _fake
    try:
        return await mcp_mod._caller_principal(_Ctx(), None)
    finally:
        mcp_mod.user_from_token = _orig


class _NoAuthCtx:
    headers = {}


check(
    "thread_id 归属前缀解析出已校验用户名",
    asyncio.run(_principal_with_token()) == "alice",
    f"-> {asyncio.run(_principal_with_token())}",
)
check(
    "无 Authorization 头退化为 anonymous（不放行到别人会话）",
    asyncio.run(mcp_mod._caller_principal(_NoAuthCtx(), None)) == "anonymous",
    "-> " + str(asyncio.run(mcp_mod._caller_principal(_NoAuthCtx(), None))),
)

# 4) bm25 快照列类型：ORM / 裸 DDL / docstring 三者必须同为 JSONB
from sqlalchemy.dialects.postgresql import JSONB  # noqa: E402

from app.models.bm25_index_state import BM25IndexState  # noqa: E402

check(
    "bm25_index_state.state 为 JSONB（与 ensure_schema 裸 DDL、模块 docstring 一致）",
    isinstance(BM25IndexState.__table__.c.state.type, JSONB),
    f"-> {BM25IndexState.__table__.c.state.type!r}",
)

fastapi_app.dependency_overrides.clear()
settings.auth_enabled = False
settings.admin_password = "admin123"

total, passed = len(results), sum(results)
print(f"\n结论：{passed}/{total} 项通过" + (f"，{len(skipped)} 项跳过" if skipped else ""))
sys.exit(0 if all(results) else 1)
