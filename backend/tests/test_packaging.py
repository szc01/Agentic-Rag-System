"""F30：打包与部署静态回归测试（不依赖 Docker daemon / 网络）。

覆盖：
  - requirements.txt 是完整精确锁（无 >= / ~= 等松散约束），直接依赖均在锁内；
  - 运行期不再包含已移除/仅评测使用的包；
  - requirements-dev.txt 精确版本；
  - Dockerfile 固定基础镜像、多阶段、运行阶段无编译器、非 root、目录 chown；
  - .dockerignore 排除 .env/运行时数据/缓存；
  - CI 与 Docker 共用 requirements.txt，并做 pip check 与 CPU torch 断言。
"""
from __future__ import annotations

import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ROOT / "requirements.txt"
REQUIREMENTS_IN = ROOT / "requirements.in"
REQUIREMENTS_DEV = ROOT / "requirements-dev.txt"
DOCKERFILE = ROOT / "backend" / "Dockerfile"
DOCKERIGNORE = ROOT / ".dockerignore"
CI = ROOT / ".github" / "workflows" / "ci.yml"
PARSER = ROOT / "backend" / "app" / "services" / "parser.py"


def _logical_requirement_lines(path: Path) -> list[str]:
    """返回以包名开头的逻辑行（跳过注释、--index 等指令与 hash 续行）。"""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("--"):
            continue
        # 只保留顶格的包声明；hash 续行以空格开头
        if raw[:1].isspace():
            continue
        lines.append(line.rstrip("\\").strip())
    return lines


def _specs(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in _logical_requirement_lines(path):
        req = Requirement(line)
        assert req.specifier, f"{path.name} 存在未固定版本的依赖: {line}"
        assert len(list(req.specifier)) == 1, f"{path.name} 存在多段版本约束: {line}"
        spec = next(iter(req.specifier))
        assert spec.operator == "==", f"{path.name} 存在非精确约束: {line}"
        result[canonicalize_name(req.name)] = spec.version
    return result


class TestRuntimeLock:
    def test_lock_has_no_loose_constraints(self):
        text = REQUIREMENTS.read_text(encoding="utf-8")
        for token in (">=", "<=", "~=", "!=", ">", "<"):
            assert token not in text, f"requirements.txt 仍有松散约束 {token}"

    def test_lock_pins_every_runtime_dependency_exactly(self):
        specs = _specs(REQUIREMENTS)
        assert len(specs) >= 50, f"锁文件只有 {len(specs)} 个包，疑似不是完整传递闭包"
        assert specs["torch"] == "2.14.0+cpu"

    def test_every_direct_runtime_dependency_is_locked(self):
        locked = _specs(REQUIREMENTS)
        for line in _logical_requirement_lines(REQUIREMENTS_IN):
            name = canonicalize_name(Requirement(line).name)
            assert name in locked, f"requirements.in 的直接依赖未出现在锁文件: {line}"

    def test_removed_and_dev_only_packages_are_not_runtime_deps(self):
        locked = _specs(REQUIREMENTS)
        for name in (
            "unstructured",
            "html2text",
            "gunicorn",
            "rank-bm25",
            "ragas",
            "datasets",
            "langchain-community",
            "pytest",
            "pytest-asyncio",
            "pytest-cov",
            "ruff",
            "mypy",
        ):
            assert name not in locked, f"{name} 不应出现在运行期锁文件"

    def test_dev_dependencies_are_exact(self):
        specs = _specs(REQUIREMENTS_DEV)
        for name in ("pytest", "pytest-asyncio", "pytest-cov", "ruff", "mypy", "ragas"):
            assert name in specs
        text = REQUIREMENTS_DEV.read_text(encoding="utf-8")
        for token in (">=", "<=", "~=", "!="):
            assert token not in text

    def test_parser_uses_beautifulsoup_without_html2text_import(self):
        text = PARSER.read_text(encoding="utf-8")
        assert "BeautifulSoup" in text
        assert "html2text 已移除" in text
        assert not re.search(r"^\s*(from|import)\s+html2text\b", text, re.MULTILINE)

    def test_runtime_code_has_no_removed_imports(self):
        pattern = re.compile(
            r"^\s*(from|import)\s+(unstructured|html2text|gunicorn|rank_bm25)\b",
            re.MULTILINE,
        )
        offenders = []
        for path in (ROOT / "backend" / "app").rglob("*.py"):
            if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
                offenders.append(str(path.relative_to(ROOT)))
        assert offenders == [], f"运行代码仍导入已移除依赖: {offenders}"


class TestDockerHardening:
    @property
    def dockerfile(self) -> str:
        return DOCKERFILE.read_text(encoding="utf-8")

    def test_base_image_is_fixed_patch_and_multi_stage(self):
        text = self.dockerfile
        assert "FROM python:3.11.9-slim-bookworm AS builder" in text
        assert "FROM python:3.11.9-slim-bookworm AS runtime" in text
        assert "python:3.11-slim" not in text.replace("python:3.11.9-slim-bookworm", "")

    def test_runtime_stage_has_no_compiler(self):
        runtime = self.dockerfile.split("AS runtime", 1)[1]
        assert "build-essential" not in runtime
        assert "gcc" not in runtime

    def test_non_root_user_and_writable_dirs(self):
        text = self.dockerfile
        assert "USER app" in text
        assert "COPY --chown=app:app backend/ /app/" in text
        for path in ("/app", "/data/uploads", "/models/huggingface", "/tmp/rag-chrome"):
            assert path in text
        assert "chown -R app:app /app /data/uploads /models/huggingface /home/app /tmp/rag-chrome" in text

    def test_uses_locked_requirements_and_cpu_torch_assertion(self):
        text = self.dockerfile
        assert "pip install --require-hashes -r /tmp/requirements.txt" in text
        assert "pip check" in text
        assert "torch.version.cuda is None" in text

    def test_dockerignore_excludes_secrets_and_runtime_data(self):
        lines = {
            line.strip()
            for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for expected in (
            ".env",
            ".env.*",
            "**/.env",
            "backend/.env",
            "backend/uploads",
            ".github",
            ".mypy_cache",
            ".ruff_cache",
            "*.log",
        ):
            assert expected in lines, f".dockerignore 缺少 {expected}"
        assert "!.env.example" in lines


class TestCiUsesSameLock:
    def test_ci_installs_locked_runtime_and_pip_check(self):
        text = CI.read_text(encoding="utf-8")
        assert 'python-version: "3.11.9"' in text
        assert "pip install --require-hashes -r requirements.txt" in text
        assert "pip install -r requirements-dev.txt" in text
        assert "pip check" in text
        assert "torch.version.cuda is None" in text

    def test_ci_no_longer_installs_floating_torch(self):
        text = CI.read_text(encoding="utf-8")
        assert "pip install --index-url https://download.pytorch.org/whl/cpu torch" not in text
