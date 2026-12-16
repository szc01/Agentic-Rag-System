# syntax=docker/dockerfile:1.7
# F30/R9-1：固定 Python 补丁版本 + 多阶段构建 + 非 root 运行。
# 运行镜像只装根目录运行期锁 requirements.txt；CI 装同源统一锁 requirements-ci.txt
# （运行期包版本与 requirements.txt 逐项一致，由 scripts/verify_locked_versions.py 校验）。
# torch 固定为 2.14.0+cpu，镜像内断言 torch.version.cuda is None。

# ── 构建阶段：只在这里安装编译器和 Python 依赖 ─────────────────
FROM python:3.11.9-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --require-hashes -r /tmp/requirements.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None, f'CPU-only torch required, got CUDA {torch.version.cuda}'"

# ── 运行阶段：不含编译器，只保留 Chrome 与应用运行库 ───────────
FROM python:3.11.9-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:$PATH \
    HOME=/home/app \
    XDG_CACHE_HOME=/home/app/.cache \
    XDG_CONFIG_HOME=/home/app/.config \
    TMPDIR=/tmp/rag-chrome \
    HF_HOME=/models/huggingface \
    TRANSFORMERS_CACHE=/models/huggingface \
    UPLOAD_DIR=/data/uploads \
    CHROME_PATH=/usr/bin/chromium

RUN mkdir -p /tmp/rag-chrome \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates \
       chromium \
       curl \
       fonts-liberation \
       libgl1 \
       libglib2.0-0 \
       libgomp1 \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# 先建用户与可写目录，再切 USER；Chrome 的临时 profile / PDF 目录也必须可写。
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --home-dir /home/app --create-home \
       --shell /usr/sbin/nologin app \
    && mkdir -p /app /data/uploads /models/huggingface /home/app/.cache /home/app/.config /tmp/rag-chrome \
    && chown -R app:app /app /data/uploads /models/huggingface /home/app /tmp/rag-chrome

COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app backend/ /app/

WORKDIR /app
RUN python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None, f'CPU-only torch required, got CUDA {torch.version.cuda}'"

USER app
EXPOSE 8000

# 与 CI 相同的入口；Chrome headless 的 --no-sandbox 仅用于本服务自行生成的
# 已净化 HTML（见 F17），不渲染用户上传的 HTML。
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
