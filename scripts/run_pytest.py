"""在受管 .venv 下跑 backend 的 pytest —— 带两个本机踩坑的规避。

## 为什么需要它（本机环境约束，2026-09-22）

1. **Git Bash 在这台机器上不可用**：`ls` / `tail` / `head` / `grep` / `dirname`
   全部 not found（退出码 127），`cd /d/... && ... | tail` 这类写法直接失败；
   PowerShell 工具的输出又会被吞（exit 0 但无 stdout）。
   所以「跑测试并看到尾部输出」这件事只能靠一个 Python 驱动脚本来做。
2. **沙箱的 safe-delete 防护会拦截批量删除**：单轮删除超过 50 个文件时会被拦下
   （`SAFE_DELETE_BULK_CONFIRM_REQUIRED`）并**直接阻断整条命令**。
   这恰好命中 pytest 的临时目录清理 —— 它每轮会在系统 Temp 下建几十上百个
   `test_xxx0` / `test_xxxcurrent` 目录，退出时回收旧目录就会触发防护，
   表现为「测试全过但 rc=1、汇总行消失」。
   规避办法：用 `--basetemp` 指到**本项目内的全新子目录**（pytest 自己建自己回收，
   我们不做预删）。因此本脚本**刻意不做 rmtree**。

## 用法

    .venv\\Scripts\\python.exe scripts\\run_pytest.py                    # 全量
    .venv\\Scripts\\python.exe scripts\\run_pytest.py -m "not subprocess"  # 跳过子进程用例（快）
    .venv\\Scripts\\python.exe scripts\\run_pytest.py tests/test_mcp_tools.py
    .venv\\Scripts\\python.exe scripts\\run_pytest.py --repeat 5 tests/test_stdio_entry.py
                                                                        # 重复 5 轮查 flaky

`--repeat N` 是给「怀疑某个用例是 flaky」时用的：跑 N 轮、逐轮打印结果，
最后给失败计数。本机 stdio 握手用例的 EOF 取消竞态就是靠它定位的。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
PY = ROOT / ".venv" / "Scripts" / "python.exe"


def _pytest_argv(basetemp: Path, extra: list[str]) -> list[str]:
    return [
        str(PY), "-m", "pytest",
        "-q",
        f"--basetemp={basetemp}",
        "-p", "no:cacheprovider",
        *extra,
    ]


def _run_once(basetemp: Path, extra: list[str]) -> tuple[int, float, str]:
    t0 = time.time()
    proc = subprocess.run(
        _pytest_argv(basetemp, extra),
        cwd=str(BACKEND),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(os.environ),
    )
    return proc.returncode, time.time() - t0, proc.stdout


def main(argv: list[str]) -> int:
    repeat = 1
    extra: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--repeat" and i + 1 < len(argv):
            repeat = int(argv[i + 1])
            i += 2
            continue
        extra.append(argv[i])
        i += 1

    if not extra:
        extra = ["tests/"]

    stamp = int(time.time())
    failures = 0
    for round_no in range(1, repeat + 1):
        basetemp = BACKEND / ".pytest_tmp" / f"{stamp}-{round_no}"
        # pytest 的 --basetemp 只做 mkdir(exist_ok=True)，不会建父目录；
        # 而 `.pytest_tmp/` 本身已被 gitignore / 常被清理，所以这里必须先建父目录，
        # 否则拿到 4 个 tmp_path 夹具的 FileNotFoundError（WinError 3）。
        basetemp.parent.mkdir(parents=True, exist_ok=True)
        rc, wall, out = _run_once(basetemp, extra)
        last = [ln for ln in out.splitlines() if ln.strip()]
        tail = last[-1] if last else "(无输出)"
        failures += 0 if rc == 0 else 1
        prefix = f"[{round_no}/{repeat}] " if repeat > 1 else ""
        print(f"{prefix}rc={rc} wall={wall:.2f}s | {tail}")
        if rc != 0:
            print(out[-12000:])

    if repeat > 1:
        print(f"===== 失败 {failures}/{repeat} =====")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
