"""MCP stdio 交互式会话辅助（供 test_stdio_entry / test_mcp_tools 共用）。

## 为什么需要它（2026-09-22 修 flaky）

最初这些 wire-level 用例的写法是：把 `initialize` / `initialized` / `tools/call`
三条消息**一次性**写进子进程 stdin，随即关闭，再从 stdout 里捞响应。
这等价于把三条消息流水线化（pipelining），在 MCP SDK 里是**不稳定**的：

- `serve_loop` 建 dispatcher 时传了 `inline_methods=frozenset({"initialize"})`
  （`mcp/server/runner.py`），只有 `initialize` 是**内联**处理的 —— 读循环会停在
  那儿等它返回，所以它的响应必然先于后续消息出网；
- 其余方法由 `_spawn()` 丢进同一个 task group **并发**执行；
- 而 `JSONRPCDispatcher.run()` 读到 EOF 时会执行 `tg.cancel_scope.cancel()`
  （`mcp/shared/jsonrpc_dispatcher.py`，注释原文 "Cancel in-flight handlers"）。

于是「关 stdin 的时机」和「后续任务跑完的时机」之间是竞态：关得快，响应就被当成
in-flight handler 取消，**根本不落盘**。症状是 `initialize` 拿到了、`tools/call`
时有时无 —— 随机器负载飘的 flaky。

`StdioSession` 改成**按真实客户端的行为逐条交互**：发一条 → 读到响应 → 再发下一条
→ 最后才关 stdin。EOF 因此一定发生在我们已拿到响应之后，用例变确定性。
顺带也符合 MCP 规范（initialize 必须等响应，clients SHOULD NOT pipeline requests）。
"""
import json
import queue
import subprocess
import threading
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


class StdioSession:
    """一条可交互的 stdio 会话：调用方掌控 stdin 何时关闭。

    典型用法::

        with StdioSession([sys.executable, "-m", "app.mcp_server"]) as s:
            s.send(INIT_REQUEST)
            init = s.wait_for_id(1)
            s.send(INITIALIZED)
            s.send(TOOLS_LIST)
            tools = s.wait_for_id(2)

    否则用 `subprocess.run(input=...)` 就够了 —— 那适合「灌完即关」且**只关心
    内联方法响应**的场景（如纯 `import` 探针）。
    """

    def __init__(self, args, cwd=None, timeout=180.0):
        self.timeout = timeout
        self.proc = subprocess.Popen(
            args,
            cwd=cwd or str(BACKEND_DIR),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,  # 行缓冲，配合显式 flush
        )
        self.messages: list[dict] = []
        """收到的、可解析为 JSON 的消息（按到达顺序）。"""
        self.unparsable: list[str] = []
        """stdout 里无法解析为 JSON 的行；非空即说明有启动信息污染了协议通道。"""
        self.stderr_lines: list[str] = []
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._threads = [
            threading.Thread(target=self._pump_out, daemon=True),
            threading.Thread(target=self._pump_err, daemon=True),
        ]
        for t in self._threads:
            t.start()

    # ── 后台收流 ──────────────────────────────────────────────

    def _pump_out(self):
        """把 stdout 逐行塞进队列；流关闭时投一个 None 当哨兵。"""
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)

    def _pump_err(self):
        """stderr 单独收，避免和 JSON-RPC 通道混在一起。"""
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_lines.append(line)

    # ── 交互 ──────────────────────────────────────────────────

    def send(self, obj):
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def wait_for_id(self, request_id):
        """阻塞直到收到该 id 的响应；超时或 stdout 提前关闭则断言失败。"""
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"等待 id={request_id} 响应超时；已收 {self.messages}")
            try:
                line = self._lines.get(timeout=min(0.25, remaining))
            except queue.Empty:
                continue
            if line is None:
                raise AssertionError(
                    f"stdout 在收到 id={request_id} 响应前关闭；已收 {self.messages}"
                )
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                # 记录但不吞：若启动信息污染了通道，用例末尾会显式报出来。
                self.unparsable.append(line)
                continue
            self.messages.append(msg)
            if msg.get("id") == request_id:
                return msg

    # ── 收尾 ──────────────────────────────────────────────────

    def wait_for_exit(self, timeout=30.0):
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
            raise AssertionError("stdio 子进程未在超时内退出")

    def close(self):
        """关 stdin（触发 EOF 关停）→ 等进程退出 → 收干两个收流线程。"""
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.wait_for_exit()
        finally:
            for t in self._threads:
                t.join(timeout=5)

    @property
    def stderr_text(self) -> str:
        return "".join(self.stderr_lines)

    # ── 上下文管理器 ──────────────────────────────────────────

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
