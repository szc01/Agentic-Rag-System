"""F30/R9-1：打包与部署静态回归测试（不依赖 Docker daemon / 网络 / 真实安装）。

覆盖：
  - requirements.txt 是完整精确锁（无 >= / ~= 等松散约束），直接依赖均在锁内；
  - 运行期不再包含已移除/仅评测使用的包；
  - 运行期锁与 datasets / ragas / langchain-community 的依赖约束兼容；
  - requirements-ci.txt 是与运行期锁同源的统一锁（运行期 + 测试/评测），全部带 hash；
  - requirements-dev.txt 精确版本；
  - scripts/verify_locked_versions.py 能发现锁漂移与已安装版本被改写；
  - Dockerfile 固定基础镜像、多阶段、运行阶段无编译器、非 root、目录 chown；
  - .dockerignore 排除 .env/运行时数据/缓存；
  - CI 安装统一锁、断言运行期锁未被改写，并做 pip check 与 CPU torch 断言。
"""
from __future__ import annotations

import importlib.util
import re
from importlib.metadata import requires, version
from pathlib import Path

from packaging.markers import default_environment

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ROOT / "requirements.txt"
REQUIREMENTS_IN = ROOT / "requirements.in"
REQUIREMENTS_CI = ROOT / "requirements-ci.txt"
REQUIREMENTS_DEV = ROOT / "requirements-dev.txt"
CONSTRAINTS_RUNTIME = ROOT / "constraints-runtime.txt"
VERIFY_SCRIPT = ROOT / "scripts" / "verify_locked_versions.py"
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


def _hash_sets(path: Path) -> dict[str, set[str]]:
    """解析锁文件中每个包声明的 sha256 hash 集合（含多行续行）。"""
    hashes: dict[str, set[str]] = {}
    current: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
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
        if not raw[:1].isspace():
            match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)", raw)
            if match:
                current = canonicalize_name(match.group(1))
                hashes.setdefault(current, set())
            else:
                current = None
    return hashes


def _hash_counts(path: Path) -> dict[str, int]:
    """统计锁文件中每个包声明的 sha256 hash 数量。"""
    return {name: len(values) for name, values in _hash_sets(path).items()}


def _load_verify_module():
    spec = importlib.util.spec_from_file_location(
        "verify_locked_versions", VERIFY_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _applicable_requirements(package: str) -> list[Requirement]:
    """返回包元数据中不带 extra 的基础依赖，并按当前解释器环境过滤 marker。"""
    env = default_environment()
    env["extra"] = ""
    result: list[Requirement] = []
    for raw in requires(package) or []:
        req = Requirement(raw)
        if req.marker is not None and not req.marker.evaluate(env):
            continue
        result.append(req)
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
        assert "--extra-index-url https://download.pytorch.org/whl/cpu" in REQUIREMENTS.read_text(encoding="utf-8")
        assert "--find-links https://download.pytorch.org/whl/cpu/" not in REQUIREMENTS.read_text(encoding="utf-8")

    def test_runtime_lock_has_full_hashes_and_no_cuda_packages(self):
        specs = _specs(REQUIREMENTS)
        text = REQUIREMENTS.read_text(encoding="utf-8")
        assert "nvidia-" not in text
        assert "\ntriton==" not in text
        counts = _hash_counts(REQUIREMENTS)
        assert set(counts) == set(specs), "运行期锁 hash 解析结果与包清单不一致"
        missing = sorted(name for name, n in counts.items() if n == 0)
        assert missing == [], f"运行期锁缺少 sha256 hash 的包: {missing}"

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

    def test_runtime_lock_satisfies_dev_eval_dependency_constraints(self):
        """R9-1：datasets / ragas / langchain-community 对运行期包的约束必须全部满足。"""
        locked = _specs(REQUIREMENTS)
        dev = _specs(REQUIREMENTS_DEV)
        checked = 0
        for package in ("datasets", "ragas", "langchain-community"):
            assert package in dev, f"{package} 未在 requirements-dev.txt 固定版本"
            assert version(package) == dev[package], (
                f"当前环境 {package}=={version(package)} 与 requirements-dev.txt="
                f"{dev[package]} 不一致，请按 requirements-ci.txt 安装"
            )
            for req in _applicable_requirements(package):
                target = canonicalize_name(req.name)
                if target not in locked:
                    continue
                checked += 1
                assert req.specifier.contains(
                    Version(locked[target]), prereleases=True
                ), (
                    f"{package} 要求 {req}，但运行期锁是 {target}=={locked[target]}"
                )
        assert checked >= 10, f"只校验了 {checked} 条约束，元数据可能缺失"

    def test_constraints_runtime_keeps_conflict_packages_compatible(self):
        constraints = {
            canonicalize_name(req.name): req.specifier
            for req in (
                Requirement(line)
                for line in _logical_requirement_lines(CONSTRAINTS_RUNTIME)
            )
        }
        locked = _specs(REQUIREMENTS)
        assert "huggingface-hub" in constraints
        assert "fsspec" in constraints
        for name in ("huggingface-hub", "fsspec"):
            spec: SpecifierSet = constraints[name]
            assert spec.contains(Version(locked[name]), prereleases=True), (
                f"运行期锁 {name}=={locked[name]} 超出 constraints-runtime.txt {spec}"
            )
        assert not constraints["huggingface-hub"].contains(Version("2.0"))
        assert not constraints["fsspec"].contains(Version("2026.9.0"))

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


class TestCiUnifiedLock:
    def test_ci_lock_is_exact_hashed_and_cpu_only(self):
        specs = _specs(REQUIREMENTS_CI)
        assert len(specs) > 150, f"统一锁只有 {len(specs)} 个包，疑似闭包不完整"
        assert specs["torch"] == "2.14.0+cpu"
        text = REQUIREMENTS_CI.read_text(encoding="utf-8")
        for token in (">=", "<=", "~=", "!=", ">", "<"):
            assert token not in text, f"requirements-ci.txt 仍有松散约束 {token}"
        assert "nvidia-" not in text
        assert "\ntriton==" not in text
        counts = _hash_counts(REQUIREMENTS_CI)
        assert set(counts) == set(specs), "统一锁 hash 解析结果与包清单不一致"
        missing = sorted(name for name, n in counts.items() if n == 0)
        assert missing == [], f"统一锁缺少 sha256 hash 的包: {missing}"
        assert "--extra-index-url https://download.pytorch.org/whl/cpu" in REQUIREMENTS_CI.read_text(encoding="utf-8")
        assert "--find-links https://download.pytorch.org/whl/cpu/" not in REQUIREMENTS_CI.read_text(encoding="utf-8")

    def test_ci_lock_runtime_versions_match_runtime_lock_exactly(self):
        runtime = _specs(REQUIREMENTS)
        ci = _specs(REQUIREMENTS_CI)
        for name, expected in runtime.items():
            assert ci.get(name) == expected, (
                f"统一锁中的运行期包版本与 requirements.txt 不一致: "
                f"{name} runtime={expected} ci={ci.get(name)}"
            )
        assert len(ci) > len(runtime), "统一锁应包含运行期之外的测试/评测依赖"

    def test_ci_lock_runtime_hashes_match_runtime_lock_exactly(self):
        runtime = _specs(REQUIREMENTS)
        runtime_hashes = _hash_sets(REQUIREMENTS)
        ci_hashes = _hash_sets(REQUIREMENTS_CI)
        mismatched: dict[str, tuple[list[str], list[str]]] = {}
        for name in sorted(runtime):
            missing = sorted(
                runtime_hashes.get(name, set()) - ci_hashes.get(name, set())
            )
            extra = sorted(ci_hashes.get(name, set()) - runtime_hashes.get(name, set()))
            if missing or extra:
                mismatched[name] = (missing, extra)
        assert mismatched == {}, (
            "运行期包在两份锁中的 sha256 集合不一致"
            "（仅 requirements.txt, 仅 requirements-ci.txt）: "
            f"{mismatched}"
        )

    def test_ci_lock_contains_dev_direct_pins(self):
        dev = _specs(REQUIREMENTS_DEV)
        ci = _specs(REQUIREMENTS_CI)
        for name, expected in dev.items():
            assert ci.get(name) == expected, (
                f"统一锁缺少/改写了 requirements-dev.txt 直接依赖: "
                f"{name} dev={expected} ci={ci.get(name)}"
            )

    def test_ci_lock_pins_eval_transitives(self):
        """R9-1 复核点名的评测传递依赖必须全部进入统一锁并精确固定。"""
        ci = _specs(REQUIREMENTS_CI)
        for name in (
            "diskcache",
            "pyarrow",
            "dill",
            "pandas",
            "multiprocess",
            "aiohttp",
            "httpx-sse",
            "langchain-classic",
            "nest-asyncio",
            "appdirs",
        ):
            assert name in ci, f"统一锁缺少评测传递依赖: {name}"


class TestVerifyLockedVersions:
    def test_check_locks_detects_missing_version_and_hash_drift(self):
        module = _load_verify_module()
        runtime = {"foo": "1.0", "bar": "2.0"}
        rh = {"foo": {"a" * 64}, "bar": {"b" * 64}}
        ch = {"foo": {"a" * 64}, "bar": {"b" * 64}, "dev": {"d" * 64}}
        assert (
            module.check_locks(
                runtime,
                {"foo": "1.0", "bar": "2.0", "dev": "9.0"},
                rh,
                ch,
            )
            == []
        )
        missing = module.check_locks(
            runtime, {"foo": "1.0"}, rh, {"foo": {"a" * 64}}
        )
        assert len(missing) == 1 and "bar" in missing[0]
        drift = module.check_locks(
            runtime, {"foo": "1.1", "bar": "2.0"}, rh, ch
        )
        assert len(drift) == 1 and "foo" in drift[0]
        no_runtime_hash = module.check_locks(
            runtime,
            {"foo": "1.0", "bar": "2.0"},
            {"foo": set(), "bar": {"b" * 64}},
            ch,
        )
        assert len(no_runtime_hash) == 1 and "缺少 sha256 hash" in no_runtime_hash[0]

    def test_check_locks_detects_runtime_vs_ci_hash_mismatch(self):
        module = _load_verify_module()
        torch_cp310 = (
            "019463a7566401db8b1ed142026086db8fa680abda49ec41a60a8718d88e891d"
        )
        torch_cp311 = (
            "673dbf5c9bbadfffab7a386b6dd7a0c219f1408a328b7b4e86d0ae551cdafa42"
        )
        problems = module.check_locks(
            {"torch": "2.14.0+cpu"},
            {"torch": "2.14.0+cpu"},
            {"torch": {torch_cp310}},
            {"torch": {torch_cp311}},
        )
        assert len(problems) == 1
        assert "torch" in problems[0]
        assert torch_cp310 in problems[0]
        assert torch_cp311 in problems[0]

    def test_check_installed_detects_rewritten_or_missing_runtime_packages(self):
        module = _load_verify_module()
        runtime = {"foo": "1.0", "bar": "2.0"}
        assert module.check_installed(runtime, {"foo": "1.0", "bar": "2.0"}) == []
        rewritten = module.check_installed(runtime, {"foo": "0.9", "bar": "2.0"})
        assert len(rewritten) == 1 and "foo" in rewritten[0]
        absent = module.check_installed(runtime, {"foo": "1.0"})
        assert len(absent) == 1 and "bar" in absent[0]

    def test_parse_lock_pins_ignores_hashes_and_options(self):
        module = _load_verify_module()
        pins = module.parse_lock_pins(
            "--find-links https://example.invalid/\n"
            "Foo_Bar==1.2.3 \\\n"
            "    --hash=sha256:abc \\\n"
            "    --hash=sha256:def\n"
        )
        assert pins == {"foo-bar": "1.2.3"}

    def test_parse_lock_hashes_extracts_per_package_sets(self):
        module = _load_verify_module()
        hashes = module.parse_lock_hashes(
            "--find-links https://example.invalid/\n"
            "Foo_Bar==1.2.3 \\\n"
            "    --hash=sha256:abc \\\n"
            "    --hash=sha256:def\n"
        )
        assert hashes == {"foo-bar": {"abc", "def"}}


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

    def test_runtime_creates_tmpdir_before_apt_install(self):
        runtime = self.dockerfile.split("AS runtime", 1)[1]
        assert "mkdir -p /tmp/rag-chrome" in runtime
        assert runtime.index("mkdir -p /tmp/rag-chrome") < runtime.index("apt-get update")


class TestCiUsesSameLock:
    def test_ci_installs_unified_lock_and_verifies_runtime_lock(self):
        text = CI.read_text(encoding="utf-8")
        assert 'python-version: "3.11.9"' in text
        assert "runs-on: ubuntu-24.04" in text
        assert "pip install --require-hashes -r requirements-ci.txt" in text
        assert "pip install --require-hashes -r requirements.txt" not in text
        assert "pip install -r requirements-dev.txt" not in text
        assert "scripts/verify_locked_versions.py" in text
        assert "pip check" in text
        assert "torch.version.cuda is None" in text
        assert text.index("verify_locked_versions.py") < text.index("pip check"), (
            "必须先断言运行期锁未被改写，再执行 pip check"
        )

    def test_ci_no_longer_installs_floating_torch(self):
        text = CI.read_text(encoding="utf-8")
        assert "pip install --index-url https://download.pytorch.org/whl/cpu torch" not in text
