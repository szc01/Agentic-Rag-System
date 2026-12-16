#!/usr/bin/env python3
"""R9-1/R9-2：校验运行期锁未被改写，且 CI 统一锁与运行期锁同源（版本 + sha256 hash）。

用途：
  1. 静态检查 requirements-ci.txt（CI 统一锁）包含 requirements.txt 的全部运行期包，
     且版本逐项相同、每个包的 sha256 hash 集合完全一致——保证 CI 与 Docker 的运行期
     包版本与平台轮子 hash 同源（防止 cp310/cp311 轮子错配）；
  2. 安装后检查当前环境（importlib.metadata）里每个运行期包的版本都等于
     requirements.txt 的锁定值——防止 dev/eval 依赖安装时降级/改写运行期锁。

CI 用法（安装 requirements-ci.txt 之后、pip check 之前）：
    python scripts/verify_locked_versions.py

本地只检查两份锁文件同源（不要求当前 venv 与 Linux 锁一致）：
    python scripts/verify_locked_versions.py --locks-only
"""
from __future__ import annotations

import argparse
import re
import sys
from importlib.metadata import distributions
from pathlib import Path

from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_LOCK = ROOT / "requirements.txt"
CI_LOCK = ROOT / "requirements-ci.txt"

_PIN_PATTERN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)")


def parse_lock_pins(text: str) -> dict[str, str]:
    """解析锁文件中的 ``name==version`` 顶层行，返回规范化包名到版本的映射。"""
    pins: dict[str, str] = {}
    for line in text.splitlines():
        match = _PIN_PATTERN.match(line)
        if match:
            pins[canonicalize_name(match.group(1))] = match.group(2)
    return pins


def parse_lock_hashes(text: str) -> dict[str, set[str]]:
    """解析锁文件中每个包声明的 sha256 hash 集合，键为规范化包名。"""
    hashes: dict[str, set[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--hash=sha256:"):
            if current is not None:
                digest = line.split(":", 1)[1].strip().rstrip("\\").strip()
                hashes[current].add(digest)
            continue
        if line.startswith("--"):
            continue
        match = _PIN_PATTERN.match(raw)
        if match:
            current = canonicalize_name(match.group(1))
            hashes.setdefault(current, set())
        elif raw[:1].isspace():
            continue
        else:
            current = None
    return hashes


def check_locks(
    runtime_pins: dict[str, str],
    ci_pins: dict[str, str],
    runtime_hashes: dict[str, set[str]],
    ci_hashes: dict[str, set[str]],
) -> list[str]:
    """检查统一锁覆盖全部运行期包且版本、sha256 hash 集合一致，返回问题列表。"""
    problems: list[str] = []
    for name, expected in sorted(runtime_pins.items()):
        actual = ci_pins.get(name)
        if actual is None:
            problems.append(f"requirements-ci.txt 缺少运行期包 {name}=={expected}")
            continue
        if actual != expected:
            problems.append(
                f"运行期包版本漂移 {name}: requirements.txt={expected} "
                f"requirements-ci.txt={actual}"
            )
            continue
        runtime_set = runtime_hashes.get(name, set())
        ci_set = ci_hashes.get(name, set())
        if not runtime_set:
            problems.append(
                f"requirements.txt 中运行期包 {name}=={expected} 缺少 sha256 hash"
            )
            continue
        if not ci_set:
            problems.append(
                f"requirements-ci.txt 中运行期包 {name}=={expected} 缺少 sha256 hash"
            )
            continue
        missing = sorted(runtime_set - ci_set)
        extra = sorted(ci_set - runtime_set)
        if missing or extra:
            problems.append(
                f"运行期包 hash 不一致 {name}: "
                f"仅 requirements.txt={missing} 仅 requirements-ci.txt={extra}"
            )
    return problems


def check_installed(runtime_pins: dict[str, str], installed: dict[str, str]) -> list[str]:
    """检查已安装环境中的运行期包版本，返回问题列表（空列表即通过）。"""
    problems: list[str] = []
    for name, expected in sorted(runtime_pins.items()):
        actual = installed.get(name)
        if actual is None:
            problems.append(f"环境未安装运行期包 {name}=={expected}")
        elif actual != expected:
            problems.append(
                f"运行期锁被改写 {name}: requirements.txt={expected} 已安装={actual}"
            )
    return problems


def installed_versions() -> dict[str, str]:
    """读取当前环境所有已安装 distribution 的版本（规范化包名）。"""
    result: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            result[canonicalize_name(name)] = dist.version
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--locks-only",
        action="store_true",
        help="只校验两份锁文件同源，不校验当前环境的已安装版本",
    )
    parser.add_argument("--runtime-lock", type=Path, default=RUNTIME_LOCK)
    parser.add_argument("--ci-lock", type=Path, default=CI_LOCK)
    args = parser.parse_args(argv)

    runtime_text = args.runtime_lock.read_text(encoding="utf-8")
    ci_text = args.ci_lock.read_text(encoding="utf-8")
    runtime_pins = parse_lock_pins(runtime_text)
    ci_pins = parse_lock_pins(ci_text)
    if not runtime_pins:
        print(f"[error] {args.runtime_lock} 未解析到任何固定版本", file=sys.stderr)
        return 1

    problems = check_locks(
        runtime_pins,
        ci_pins,
        parse_lock_hashes(runtime_text),
        parse_lock_hashes(ci_text),
    )
    if problems:
        for problem in problems:
            print(f"[error] {problem}", file=sys.stderr)
        return 1
    print(
        f"[ok] {args.ci_lock.name} 覆盖全部运行期包且版本与 sha256 hash 一致："
        f"{len(runtime_pins)} 个"
    )

    if not args.locks_only:
        installed = installed_versions()
        problems = check_installed(runtime_pins, installed)
        if problems:
            for problem in problems:
                print(f"[error] {problem}", file=sys.stderr)
            return 1
        print(f"[ok] 已安装运行期依赖与 {args.runtime_lock.name} 一致：{len(runtime_pins)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
