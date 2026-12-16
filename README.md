# Agentic RAG 企业智能搜索与自动调研系统

> 多智能体 Agentic 编排（LangGraph）+ 混合检索（BM25 + 向量 + Reranker）+ 引用溯源 + MCP 工具集成

## 成果速览

| 维度 | 指标 |
|---|---|
| 检索准确率 | 完整管线 top-1 **76.36%**、top-3 **85.45%**、top-5 **86.36%**、MRR **0.8033**、nDCG@5 **0.8186**（110 条，616 chunks / 15 文档重建语料，2026-12-16 全量重跑） |
| 查询增强对照 | 本轮整体与复杂子集均未超过 baseline：+查询改写 top-1 69.09%、+HyDE 70.91%，baseline 77.27%（CPU Reranker 超时环境下结果有抖动） |
| 生成质量 | RAGAS 44 样本：faithfulness **0.8259**、answer_relevancy **0.5259**、context_precision **0.6674**、context_recall **0.7727** |
| 端到端 QA | 66 条（Reranker ON，1.5s 超时）：正确率 **90.91%**、引用校验通过率 **90.91%**、P50 **4.84s**、平均成本 **¥0.0119/次**；当前质量门禁 FAIL（6 条 `low_rerank` 拒答，详见评测结果） |
| 性能治理 | Reranker OFF P50 **82.90ms**；Reranker ON P50 **1623.69ms**（1.5s 超时护栏下频繁降级）；BM25 全量重建 206ms、增量新增 15ms |
| 安全隔离 | 租户/所有者过滤覆盖文档、BM25、向量检索、反馈、报告与看板；PII 脱敏与注入检测 |
| 测试覆盖 | **937** 个 pytest 用例（含权限隔离、PII、注入、引用伪造、任务重试、元数据过滤、MCP 端到端、限流与成本预算、集成栈静态护栏）+ **11** 个 Node 前端行为用例；另有 7 个真实 PG+pgvector 集成用例默认跳过（显式开启后运行） |
| 评测体系 | **110** 条检索题 + **66** 条端到端 QA + 切分策略对比 + RAGAS + 性能基准 |

## 技术栈

`FastAPI` · `LangGraph` · `PostgreSQL + pgvector` · `Redis` · `BGE（本地 Embedding / Reranker）` · `DeepSeek LLM` · `MCP SDK 2.x` · `Prometheus / Alertmanager` · `pytest / RAGAS` · `Docker Compose`

## 项目亮点

- **可扩展编排架构**：LangGraph StateGraph 编排四智能体（规划→检索→审查→综合），条件边实现审查不充分时自动追加子查询并回检的迭代循环；迭代计数器上限做防死循环兜底；支持同步 / SSE 流式 / 调研报告三种生成模式。

- **混合检索与排序融合**：BM25（自研 jieba 倒排索引 + Okapi 打分）与 pgvector（HNSW + 余弦距离）双路召回，RRF 融合排名后用 CrossEncoder 精排；四组消融实验验证完整管线 top-1 达 76.36%，较单路最优（向量-only 65.45%）提升 10.91pt（CPU 精排超时环境下结果存在抖动）。

- **分层容错与降级治理**：精排三层防护——候选截断、超时硬护栏（wait_for）、降级回退（超时后按粗排分数返回 top-k）；BM25 索引 PG JSONB 快照持久化，三层一致性校验（版本号 / chunk_count / 反序列化）脱钩时自动 fallback 全量重建。

- **请求可靠性治理**：JWT 引入令牌版本声明，改密后旧令牌立即失效；用户不存在时执行等价耗时 bcrypt 校验抹平时序差防枚举；启动护栏在开启鉴权但使用占位密钥/默认口令时拒绝启动（fail-fast）。

- **工具集成安全隔离**：MCP 端点加 ASGI 鉴权中间件（复用业务侧令牌校验），会话 ID 加调用方归属前缀实现物理隔离；核心能力以标准 MCP 工具暴露（Streamable HTTP + stdio 双通道），外部 Agent 可发现并调用。

- **可量化评测体系**：自建 110 条检索题 + 66 条端到端 QA，执行四组消融、切分策略对比、RAGAS、答案正确率、引用准确率、延迟和成本评测；937 个默认 pytest 用例覆盖检索降级、流式事件、权限隔离、PII、注入、限流配额、成本预算、MCP 工具与集成测试栈护栏（另有 7 个真实 PG+pgvector 集成用例默认跳过），并有 11 个 Node 内置 `node:test` 用例加载真实前端脚本验证登出清理、SSE 中断重试与停止生成。

- **租户/所有者数据隔离**：`tenant_id + owner_id` 下推到文档 CRUD、BM25 候选、pgvector WHERE、引用回填、反馈、报告和看板；用户 B 无法搜索、删除或反馈用户 A 的文档。

- **可重试异步入库与可观测性**：上传返回持久化 `job_id`，失败指数退避重试，文档内容指纹去重、版本替换与失败补偿；JSON 结构化日志、request_id、Prometheus 指标和 Alertmanager 规则随 Docker Compose 一起启动。

---

## 架构

### 四智能体编排

```mermaid
flowchart LR
    Q[用户问题] --> P[Planner 问题分解]
    P --> R[Retrieval 混合检索]
    R --> C[Critic 充分性审查]
    C -->|信息不足·自动补查| R
    C -->|信息充分| S[Synthesizer 综合生成]
    S --> A[带引用答案 / 报告]
```

| Agent | 职责 | 关键能力 |
|---|---|---|
| **Planner** | 把复杂问题拆成 2-5 个可独立检索的子查询 | 结合多轮历史做指代消解 |
| **Retrieval** | 对子查询执行混合检索 | BM25 + 向量 + RRF + Reranker |
| **Critic** | 审查已检索信息是否足以回答问题 | 缺失方面 + 补充查询，迭代上限保护 |
| **Synthesizer** | 综合检索结果生成带 `[n]` 引用的答案 | 问答 / 报告 / 流式三种模式 |

### 整体架构

```mermaid
flowchart TB
    subgraph Client[前端]
        SPA[原生 JS 单页应用]
    end

    subgraph API[FastAPI API 层]
        DOC["/api/documents"]
        SEA["/api/search"]
        REP["/api/reports"]
        DASH["/api/dashboard"]
        AUTH["JWT + tenant/owner AccessScope"]
        READY["/api/ready + /metrics"]
    end

    subgraph Core[Agentic RAG 核心]
        GRAPH[LangGraph 编排图<br/>Planner → Retrieval → Critic → Synthesizer]
        RET[HybridRetriever<br/>BM25 + pgvector + RRF + Reranker]
        EMB[BGE Embedding / Reranker<br/>本地推理]
        GUARD[PII 脱敏 + 注入边界 + 引用强校验]
        JOBS[持久化入库任务<br/>指数退避重试 / 版本替换]
    end

    subgraph Store[存储]
        PG[(PostgreSQL + pgvector)]
        RD[(Redis)]
        PROM[(Prometheus)]
    end

    SPA --> API
    API --> AUTH
    API --> GRAPH
    API --> JOBS
    GRAPH --> RET
    RET --> EMB
    GRAPH --> GUARD
    RET --> PG
    RET -. "BM25 索引快照" .-> PG
    JOBS --> PG
    READY --> PROM
```

### 四模块（业务面）

| 模块 | 路由前缀 | 职责 |
|---|---|---|
| 文档管理 | `/api/documents` | 异步上传 / 任务状态 / 版本替换 / 列表 / 删除 |
| 搜索问答 | `/api/search` | 单轮检索、Agentic 问答、SSE 流式、反馈 |
| 调研报告 | `/api/reports` | 后台生成报告、列表、Markdown / PDF 下载 |
| 运营看板 | `/api/dashboard` | 统计、热点问题、低置信度队列、检索指标 |

---

## 快速开始

### 1. 一键启动完整栈

```bash
cp .env.example .env
# 编辑 .env：至少填写 OPENAI_API_KEY；生产再配置 JWT_SECRET / ADMIN_PASSWORD
docker compose up -d --build
```

服务地址：

- 应用：<http://localhost:8000>
- 就绪检查：<http://localhost:8000/api/ready>
- Prometheus：<http://localhost:9090>
- Alertmanager：<http://localhost:9093>

### 2. 本地开发模式

```bash
docker compose up -d postgres redis
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
# requirements.txt / requirements-ci.txt 面向 Linux x86_64 / CPython 3.11（带 hash）：
pip install --require-hashes -r requirements.txt        # 仅运行期（Docker 使用）
pip install --require-hashes -r requirements-ci.txt     # 运行期 + 测试/评测（本地开发/CI 使用）
# requirements-ci.txt 与运行期锁同源，运行期包版本与 sha256 hash 与 requirements.txt 逐项一致。
# 原生 Windows 10/11 或非 3.11 环境请用 WSL/Docker，或按 requirements.in /
# requirements-dev.txt 生成当前平台锁；不要直接把 Linux 锁文件装到 Windows。
```

> 若本机连不上 huggingface.co，设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。首次运行自动下载 BGE Embedding 与 Reranker（合计约 2.3GB）。

#### Embedding 配置（换模型前必读）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-large-zh-v1.5` | 模型名，`EmbeddingService` 构造时读取 |
| `EMBEDDING_DEVICE` | `cpu` | 推理设备；用 `cuda` 需装对应 torch |
| `EMBEDDING_DIMENSION` | `1024` | 必须等于模型实际输出维度，并与 `chunks.embedding` 列/迁移里的维度一致 |
| `EMBEDDING_QUERY_PREFIX` | `为这个句子生成表示以用于检索相关文章：` | 只加在**查询**侧，入库文本不加；换非 BGE 模型时置空 |

- 四个变量由模块级单例 `embedding_service = EmbeddingService()` 在进程启动时读取，**改 `.env` 后必须重启**，热改不生效。
- 换模型要三件事一起做：改 `EMBEDDING_MODEL`、改 `EMBEDDING_DIMENSION`（含表结构/迁移）、重建全部向量。维度不一致时首次 `embed_texts` 直接抛 `RuntimeError`（信息含模型名、实际维度、配置维度），不会降级成 warning 继续跑出错误检索结果。

#### 运行口径相关配置（F16 / F17 / F18）

| 项 | 默认 / 取值 | 说明 |
|---|---|---|
| `CHROME_PATH` | 空 = 自动探测 | 报告 PDF 导出用。留空按 PATH 探测 `chromium/chromium-browser/google-chrome/google-chrome-stable/chrome/msedge`，再试平台常见安装位置；显式填写时必须是真实文件，否则导出报错，不会静默换浏览器。容器用 `/usr/bin/chromium` |
| 报告正文净化 | 强制，无开关 | `_markdown_to_html` 对渲染结果做白名单净化，危险标签连内容丢弃、`on*`/`srcdoc` 等属性删除、`href`/`src` 仅允许 http/https/mailto/# 与相对路径 |
| BM25 快照 revision / CAS | 自动，无开关 | 快照 JSON 带自增 `revision`；写入前 `FOR UPDATE` 行锁比对内存基线，冲突只 warning + rollback + 返回 `False`，不覆盖；`force=True` 仅用于 DB 全量重建 |
| 延迟统计口径 | `percentile_cont(0.95) WITHIN GROUP` | 看板 P95 由 PostgreSQL 有序集聚合计算，`p95_latency_ms = int(round(...))`，空窗口为 0；计数/平均/P95 共用一条 SQL 并统一套租户/所有者 scope |
| 时间口径 | UTC naive | 所有 naive `TIMESTAMP` 列统一按 UTC 存取，写库走 `app.utils.time.utc_now_naive()`；logging / JWT 的 aware 时间不参与此约定 |
| 看板查询参数 | hot-queries `limit`[1,100] `days`[1,365]；low-confidence `limit`[1,200]；metrics `days`[1,365] | 越界直接 422，不会把超大参数送到 SQL |

#### 限流、每用户配额与请求成本预算（F32）

通用滑动窗口设施在 `backend/app/rate_limit.py`，登录失败限流已迁移到同一设施；
内存后端容量有界（LRU 淘汰），`RATE_LIMIT_REDIS_ENABLED=true` 时复用 `REDIS_URL`
共享多实例计数；Redis 连接/读写失败只记一次 warning 并在冷却期内回退内存，
不打印 key / 连接串。限额在调用时从 settings 动态读取。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RATE_LIMIT_ENABLED` | `true` | 请求限流与 LLM 配额总开关 |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | REST / MCP 短窗口时长（秒） |
| `RATE_LIMIT_MAX_TRACKED_KEYS` | `10000` | 内存计数器键容量上限 |
| `RATE_LIMIT_REDIS_ENABLED` | `false` | 开启后复用 `REDIS_URL` 做多实例共享计数 |
| `SEARCH_RATE_LIMIT_MAX_REQUESTS` | `60` | `GET /api/search` 每用户短窗口上限 |
| `SEARCH_CHAT_RATE_LIMIT_MAX_REQUESTS` | `60` | `POST /api/search/chat` 每用户短窗口上限 |
| `SEARCH_STREAM_RATE_LIMIT_MAX_REQUESTS` | `30` | `POST /api/search/chat/stream` 每用户短窗口上限 |
| `REPORT_GENERATE_RATE_LIMIT_MAX_REQUESTS` | `20` | `POST /api/reports/generate` 每用户短窗口上限 |
| `MCP_TOOL_RATE_LIMIT_MAX_REQUESTS` | `60` | MCP 每个工具每用户短窗口上限（四个工具均纳入） |
| `LLM_REQUEST_QUOTA_MAX_REQUESTS` | `100` | 每用户 LLM 请求配额；REST 搜索/对话/流式（`use_agentic=true`，或 `use_agentic=false` 但查询改写/HyDE 增强实际生效时）、报告生成、MCP `agentic_search`/`generate_report`，以及可能触发查询增强的 MCP `hybrid_search` 计数；增强关闭的纯检索不计数 |
| `LLM_REQUEST_QUOTA_WINDOW_SECONDS` | `3600` | LLM 配额窗口（秒） |
| `LLM_COST_LIMIT_ENABLED` | `true` | 单次请求 LLM 成本预算开关（按 `usage.py` 的 token 单价估算口径） |
| `LLM_MAX_REQUEST_COST_CNY` | `1.0` | 单次请求累计成本上限（人民币）；达到后下一次 LLM 调用前短路 |
| `INGESTION_RETRY_JITTER_RATIO` | `0.2` | 入库指数退避抖动比例 r（钳制 [0,1]）：`delay = base * 2^(attempts-1) * uniform(1-r, 1+r)` |

- 身份键：鉴权开启按「租户 + 用户」隔离（不跨用户共享配额）；开发/匿名按客户端 IP
  回退；MCP 匿名按请求头/客户端 IP，stdio 明确使用 `mcp:stdio` 键；键不写入日志。
- REST 超限在进入检索/嵌入/LLM 前返回 HTTP 429 + `Retry-After`（SSE 在建立流前返回
  HTTP 429，不会先 200 再发 error）；MCP 超限抛 `ToolError` 并在消息中提示等待秒数。
- 成本预算在 `guarded_ainvoke` / `guarded_astream` 每次真正调用 LLM 前检查当前请求
  累计成本，超限抛 `LLMCostLimitError`：不计 LLM 供应商失败、不打开熔断器；Planner /
  Critic / Synthesizer / QueryEnhancer 及 HyDE 增强的宽泛降级均显式重抛，不会用伪造
  答案冒充成功。REST 返回 429、SSE 发 `error` 事件、MCP 抛 `ToolError`、后台报告
  `status=failed` 且 `error` 含 `LLMCostLimitError`。
- 查询增强（rewrite / HyDE）会实际调用 LLM：MCP `hybrid_search` 的检索调用包在
  `track_usage()` 内，且在查询增强生效时消费每用户 LLM 配额；REST 单轮
  （`use_agentic=false`）在查询增强生效时同样计入配额，增强关闭的纯检索不扣配额。
- 防复发回归：`backend/tests/test_rate_limit_cost.py` 覆盖 fake Redis 跨实例共享、
  Redis 失败回退与单次告警、限流 429/Retry-After、SSE 429、每用户配额隔离与窗口
  重置（注入时钟）、MCP `ToolError`、成本上限阻断后续 LLM 调用、错误查询日志与
  重试抖动上下界；conftest 逐用例复位全部限流器。

### 3. 启动服务

```bash
cd backend
python -m uvicorn app:app --port 8000
```

浏览器打开 <http://localhost:8000>，API 前缀 `/api`。`/api/health` 只表示进程存活，
`/api/ready` 会实际检查数据库连接。

> 模型已缓存时可用离线模式：`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m uvicorn app:app --port 8000`

### 开发与质量检查

```bash
# 在仓库根目录执行（Linux x86_64 / CPython 3.11，带 hash 的统一锁）
pip install --require-hashes -r requirements-ci.txt       # 运行期 + ruff / mypy / pre-commit / pytest / 评测依赖
ruff check backend/app backend/tests backend/scripts      # 当前 0 error
python -m mypy                                            # 只检查 pyproject.toml 固定范围
pre-commit install && pre-commit run --all-files
cd backend && python -m pytest tests/ -q                  # 937 passed, 7 skipped
node --test backend/tests/frontend_app.test.mjs          # 11 passed（Node 22+ 内置 test runner，无 npm 依赖）
```

- **Ruff**：`target-version = "py310"`（本地 3.10，Docker/CI 3.11），启用
  `E4/E7/E9/F`；`backend/app`、`backend/tests`、`backend/scripts` 三个目录当前
  0 error，没有用 per-file ignore，也没有大面积 `# noqa`。
- **Mypy**：`ignore_missing_imports = true`，固定渐进范围
  `backend/app/access.py`、`backend/app/utils/`、`backend/app/services/evidence.py`、
  `backend/app/thread_ids.py`；`follow_imports = "skip"` 让报告只聚焦显式范围。
  全 `backend/app` 仍有约 30 个历史类型错误，后续逐步扩大，不在本轮堆
  `# type: ignore`。
- **Pre-commit**：ruff（`--fix`）+ `end-of-file-fixer` / `trailing-whitespace` /
  `check-yaml`，另加与 CI 同命令的本地 mypy hook；hook 版本固定在
  `.pre-commit-config.yaml`。
- **CI**：`.github/workflows/ci.yml` 在 push / PR 上跑 Python **3.11.9**（与
  `backend/Dockerfile` 的 `python:3.11.9-slim-bookworm` 对齐），只执行一步
  `pip install --require-hashes -r requirements-ci.txt`（运行期 + 测试/评测统一锁，
  一次解析、全部精确固定并带 sha256）。安装后先运行
  `python scripts/verify_locked_versions.py`，先静态比对两份锁中运行期包的版本与
  sha256 hash 集合一致，再逐包断言已安装运行期版本未被改写，然后执行 `pip check`
  与 CPU-only torch 断言，最后 ruff → mypy → pytest。CI 另用
  `actions/setup-node@v4` 固定 Node 22，并执行
  `node --test backend/tests/frontend_app.test.mjs`（11 个前端行为用例，不引入 npm 依赖）。
  仓库不提供 `.env`，默认 pytest 不需要外部 PostgreSQL 或 Redis；7 个真实 PG+pgvector 集成用例默认跳过。
- CI 已在 GitHub Actions 上实际运行并通过（push 与 pull_request 均触发；`ubuntu-24.04` + Python 3.11.9 + Node 22）；`.github/workflows/ci.yml` 的 runner 版本固定见 R11。

### 依赖锁定与镜像（F30 / R9-1）

- `requirements.in`：运行期直接依赖（人类可读），**不含**评分/测试工具；
  目标解释器为 **CPython 3.11**（linux 平台），生成时叠加 `constraints-runtime.txt`。
- `constraints-runtime.txt`：运行期锁与评测依赖的兼容约束（`fsspec<=2026.6.0`、
  `huggingface-hub<2.0`），避免 `datasets==5.0.1` 等 dev 依赖与运行期锁冲突。
- `requirements.txt`：面向 **CPython 3.11 / Linux x86_64** 的运行期完整传递闭包（123 包），
  所有包精确 `==` 并带 sha256；`torch==2.14.0+cpu`（cp311 linux 轮子，hash 与统一锁一致），
  不含 `nvidia-*` / `triton`。Docker 只装这一份，并用 `--require-hashes` 校验。
- `requirements-ci.txt`：与运行期锁同源的 **统一锁**（163 包）= `requirements.in` +
  `requirements-dev.txt` 一次解析，全部精确 `==` 并带 sha256；其中运行期 123 个包的版本
  与 sha256 hash 均与 `requirements.txt` 逐项一致，评测传递依赖（`diskcache`、`pyarrow`、
  `dill`、`pandas`、`multiprocess`、`aiohttp`、`httpx-sse`、`langchain-classic` 等）也全部锁定。
  CI 只装这一份。
- `requirements-dev.txt`：ruff / mypy / pytest / ragas / datasets 等开发与评测直接依赖，
  同样精确固定版本；不在运行镜像中安装。
- `scripts/verify_locked_versions.py`：CI 安装统一锁后、`pip check` 前运行，解析两份锁，
  静态校验运行期包的版本与 sha256 hash 集合逐项一致，并按 `importlib.metadata` 逐包断言
  运行期版本未被改写；也支持 `--locks-only` 本地静态校验。
- `backend/Dockerfile`：`python:3.11.9-slim-bookworm` 两阶段构建。builder 装
  `build-essential` 并 `pip install --require-hashes`、`pip check`、断言
  `torch.version.cuda is None`；runtime 不保留编译器，只装 Chromium/字体/GL 运行库，
  以 UID/GID **10001** 的 `app` 用户运行，并预先把 `/app`、`/data/uploads`、
  `/models/huggingface`、`/tmp/rag-chrome` chown 给该用户。
- `.dockerignore` 排除 `.env` / `backend/.env`、上传目录、模型缓存、`.github`、
  `.mypy_cache`、`.ruff_cache`、日志等，避免把密钥与运行数据打进构建上下文。
- Compose 的 `uploads`、`hf_cache` 是命名卷，首次创建会继承镜像目录属主；若改成
  bind mount，需要在宿主机 `chown -R 10001:10001` 对应目录。
- 静态回归：`backend/tests/test_packaging.py`（28 条，含 R12 runtime TMPDIR 顺序回归）检查运行期/统一锁的精度、全量 hash、
  无 CUDA 包、dev/eval 元数据约束与运行期锁兼容（datasets / ragas / langchain-community）、
  统一锁与运行期锁逐包版本及 sha256 hash 一致、校验脚本行为、被移除依赖、
  Dockerfile 多阶段/非 root/无编译器/运行时先建 TMPDIR、`.dockerignore` 与 CI 同源锁。
  镜像构建与主栈冒烟已在本地用镜像源副本验证（非 root、CPU torch、chromium、`/api/ready` 通过；本机访问官方 PyPI/PyTorch 源不稳定，CI 不构建镜像）。

---

## 检索管线

```
用户查询
  │
  ├─（可选）LLM 查询改写 → 2-3 个语义变体
  ├─（可选）HyDE → 假设文档向量
  │
  ▼
BM25 稀疏检索               向量稠密检索
(jieba 倒排索引+Okapi)    (pgvector HNSW+余弦)
  │                           │
  └────── RRF 融合 ──────────┘
              │
        CrossEncoder 精排
     (BGE-Reranker, 超时降级)
              │
        top-k 结果 + 来源回填
```

| 组件 | 说明 |
|---|---|
| BM25 | 自研倒排索引（jieba 分词 + Okapi 打分），支持增量增删与 PG JSONB 快照持久化 |
| 向量检索 | pgvector 余弦距离 + HNSW 索引，BGE-large-zh-v1.5（1024 维） |
| RRF 融合 | 排名倒数加和（K=60），只用排名不用分数值，天然解决量纲不一致 |
| Reranker | BGE CrossEncoder 精排，三层防护（候选截断 + 超时护栏 + 降级回退） |
| 查询增强 | LLM 改写（多查询召回合并）+ HyDE（假设文档向量），均带开关和失败回退 |

### 为什么选择 500 字符切分

解析器以标题、段落、表格和代码块为优先边界；正文默认目标 500 字符、overlap 50。
表格按行拆成不超过 `chunk_size` 的块（表头随数据块重复，表头 + 单行本身超限时走硬切），
代码块按行拆分、单行超长时硬切，保证单块不超过 `chunk_size`，并受 embedding 最大序列
对应的 1024 字符硬上限约束。
固定同一个 BM25 评测器对 300/500/800 字符做对比：

| chunk_size | chunks | 平均字符数 | top-5 上下文约 | hit@1 | hit@5 | MRR |
|---|---|---|---|---|---|---|
| 300 | 320 | 230.9 | 1,155 字 | 70.00% | 78.18% | 0.7336 |
| **500** | **182** | **392.6** | **1,963 字** | **73.64%** | **78.18%** | **0.7568** |
| 800 | 101 | 667.4 | 3,337 字 | 74.55% | 78.18% | 0.7606 |

`top-5 上下文约 = 平均字符数 × 5`，只估算正文体积，不含标题、引用标记与实际截断；
运行期还会受 `AGENTIC_MAX_CONTEXT_CHARS`（默认 12000）约束。500 → 800 时平均
chunk 字符数增加 **70.0%**（667.4 / 392.6），top-5 上下文同步增加 **70.0%**，
而 BM25 hit@1 只提升 **0.91pt**（73.64% → 74.55%），MRR 提升 0.0038
（0.7568 → 0.7606）。

需要明确：**没有在 GPU 上实测 800 字符的端到端延迟**，上表也不含 Reranker 与
LLM 耗时，不能据此宣称 800 更快或更慢。当前继续选 500 的理由：

1. 精度增益小（hit@1 +0.91pt），上下文体积却增加约 70%，Reranker 与 LLM 的
   token 成本同步上升；
2. 500 在 CPU 精排与 12k 上下文字符预算下更稳，长表格/代码块另有拆块保护；
3. 300 过细会拆散完整制度条款，hit@1 反而最低。

复验条件：换到 GPU 批处理，或调整 `RERANK_TOP_K` / `AGENTIC_MAX_CONTEXT_CHARS`
后，重跑 `eval_chunking.py` + `eval_end_to_end.py`，同时看 hit@1、端到端 P95 和
平均成本；只有「hit@1 增益 ≥ 2pt 且 P95/成本不超预算」才考虑切到 800。完整实验
见 `backend/output/chunking_result.md`（2026-12-16 重跑，当前评测构造器 15 文档）。

### 评测结果 JSON 与质量门禁

- `eval_retrieval.py` 除 Markdown 外写 `backend/output/eval_result.json`
  （`--json-output` 可改路径），包含 `suite=retrieval`、四组消融与可选 enhance 的
  `hit_rate` / `mrr` / `ndcg_at_5`、样本数和知识库统计。
- `eval_end_to_end.py` 写 `backend/output/end_to_end_result.json`
  （`suite=end_to_end`，summary 含 n / reranker 配置 / 正确率 / 引用指标 /
  latency / tokens / cost）。
- `baseline_retrieval.json` / `baseline_end_to_end.json` 仍是旧语料/旧配置（402 chunks、端到端 Reranker OFF）的记录；
  **2026-12-16 全量重跑已生成新的 `eval_result.json` / `end_to_end_result.json`，但当前门禁结果 FAIL**
  （端到端 6/66 条 `low_rerank` 拒答，详见“评测结果”）；修复前不要声称门禁通过。
- 门禁 fail-closed：文件缺失、JSON 非法、suite 不匹配、指标缺失或 NaN/Inf 都返回 1：

```bash
cd backend
python scripts/eval_gate.py \
  --baseline-retrieval output/baseline_retrieval.json \
  --current-retrieval output/eval_result.json \
  --baseline-e2e output/baseline_end_to_end.json \
  --current-e2e output/end_to_end_result.json
```

默认检查检索 full 的 `hit_rate@1` / `MRR` / `nDCG@5` 与端到端的
`answer_correctness` / `citation_valid_rate`，允许绝对下降 0.02（`--max-drop`
可配）；延迟与成本只打印 `[INFO]`，不参与判定。

### 用户反馈汇总与坏例导出

```bash
cd backend
python scripts/eval_feedback.py --days 30 --tenant-id default \
  --export-bad-cases output/bad_cases.jsonl
```

输出 `backend/output/feedback_report.md`：helpful / not_helpful 计数与 helpful
rate、按 `use_agentic` 分组、按置信度分桶（<0.3 / 0.3-0.6 / 0.6-0.8 / >=0.8）、
最近 not_helpful 列表。`--days` 同时限定时间窗口的上下界；`--export-bad-cases`
只导出 not_helpful，字段为 `query_log_id/question/confidence/use_agentic/
created_at`，不含 tenant / owner / 答案内容。

### 为什么使用混合检索 + RRF + Reranker

- BM25 保留代号、参数、制度条款等字面精确匹配，向量检索补足同义改写和跨语言语义；
- RRF 只依赖排名，不需要把 BM25 与余弦分数强行换算到统一量纲；
- CrossEncoder 只处理粗排后的少量候选，提高首位精度；超时后回退 RRF，避免精排成为
  单点故障；
- 完整管线 top-1 比单路最优高 10.91pt（76.36% vs 向量-only 65.45%，当前重建语料；受 1.5s 精排超时降级抖动影响），同时保留 top-5 召回能力。

### 文档、异步入库与增量更新

- 本地文件支持 PDF、DOCX、Markdown、HTML 和 TXT；网页当前指本地 HTML 文件，不含 URL 爬虫；
- 上传返回 `202 + job_id`，后台任务按指数退避重试，状态为
  `queued/running/succeeded/failed`；
- 进程重启后可由管理员调用 `POST /api/admin/ingestion_jobs/recover` 恢复未完成任务；
- SHA-256 对同租户、同所有者内容去重；
- `POST /api/documents/{id}/replace` 递增版本并替换分片，解析/向量化成功后才删除旧版本；
- BM25 支持增量增删和 PG JSONB 快照；管理员可通过 `/api/admin/bm25_rebuild` 全量重建。

#### BM25 快照：合并写入与 revision CAS（F16）

- **一次写库**：替换文档分片时走 `retriever.update_chunks(remove_ids, add_chunks, db)`——同一次索引锁内完成删旧 + 加新，只序列化并写入一次 JSONB 快照。此前 `remove_chunks` + `add_chunks` 各自落盘，同一份文档变更会产生两次 O(索引规模) 写放大。`add_chunks` / `remove_chunks` 的独立行为保持不变（空分片路径、删除文档路径仍各触发一次）。
- **revision CAS**：快照 JSON 带自增 `revision`（从 1 起），内存侧记 `_snapshot_revision`。写入前对快照行加 `FOR UPDATE` 行锁再比较 revision，不一致即判冲突：记 warning、`rollback()` 结束只读事务、返回 `False`，**不覆盖**；「基线 > 0 但快照行已消失」同样按冲突处理。
- **force**：`rebuild_from_db` 与启动期 fallback 重建调用 `save_snapshot(..., force=True)`，以数据库当前 revision 为基准 +1 覆盖（数据库是真相）；增量写入使用默认 `force=False`。
- 冲突或落盘失败都不抛异常、不阻断入库业务，只记日志，由管理员重建兜底。
- **边界**：CAS 只防「静默覆盖快照」；各进程的内存索引仍是各自独立的一份，水平扩展需要外部检索引擎，或 leader/重建机制。

#### 检索元数据过滤：全链路收窄（F29）

同一份 `filters` 对象从 REST / SSE / 报告 / MCP 一路透传到 BM25、pgvector 与 Agentic 每轮检索：

```json
{
  "document_ids": [12, 34],
  "file_types": ["pdf", "md"],
  "metadata": {"is_table": true, "source_type": "pdf", "page_num": 3}
}
```

- **字段**：`document_ids` 最多 50 个正整数；`file_types` 允许 `pdf/docx/md/markdown/txt/html/htm`（大小写、前导 `.` 自动规范化，`md↔markdown`、`html↔htm` 视为同族）；`metadata` 最多 5 个键，仅允许 `source_type/is_table/is_code/is_heading/page_num/section`，值类型分别为字符串/布尔/正整数/字符串。
- **语义**：维度之间 AND、单维度内 OR；`None`、`[]`、`{}` 都表示不额外约束；非法字段/类型/长度直接 422（MCP 为可读的 `ToolError`），不会静默忽略。
- **安全边界**：过滤条件始终与 `AccessScope`（tenant/owner）AND，不能放宽租户边界；传其他租户的 `document_id` 只会得到空结果。
- **生效位置**：BM25 在打分与 `top_k` 截断前过滤；向量检索把文档、文件类型、JSONB 元数据条件下推到 SQL 的 `WHERE`（值全部走绑定参数），`ORDER BY ... LIMIT` 前完成；最终合并/精排/多样性选择不会二次放宽。索引或快照里缺属性的老 chunk 在带过滤条件时一律按「不匹配」处理（fail-closed），不带过滤时行为不变。
- **接口**：`GET /api/search` 用 `filters` 查询参数传 URL 编码后的 JSON 字符串；`POST /api/search/chat`、`POST /api/search/chat/stream`、`POST /api/reports` 直接在 body 里传对象；MCP 的 `hybrid_search` / `agentic_search` / `generate_report` 增加同名可选对象参数。报告的 `stats.filters` 会记录规范化后的条件，便于复现检索范围。
- **快照**：BM25 快照升到 schema v3，新增 `chunk_attributes`（`document_id/file_type/白名单 metadata`）；旧 v2 快照按既有版本校验 fallback 全量重建，CAS/revision 语义不变。

#### 报告 PDF 导出：路径探测、headless 隔离与 HTML 净化（F17）

- **不再内置个人路径**：`CHROME_PATH` 默认空。留空时 `report._resolve_chrome_path()` 先按 PATH 探测 `chromium / chromium-browser / google-chrome / google-chrome-stable / chrome / msedge`，再试平台常见安装位置（Windows `PROGRAMFILES` / `PROGRAMFILES(X86)` / `LOCALAPPDATA` 下的 Chrome / Edge / Chromium，macOS `/Applications/...`，Linux `/usr/bin/*`、`/opt/google/chrome`、`/snap/bin/chromium`）。显式配置了 `CHROME_PATH` 就必须是真实存在的文件，否则直接报错，**不会静默换浏览器**；全都找不到时报错并提示如何配置。容器内沿用 `CHROME_PATH=/usr/bin/chromium`。
- **headless 隔离**：每次导出使用 `tempfile.mkdtemp(prefix="rag-chrome-")` 建立独立工作目录，HTML、PDF、`--user-data-dir` 的 profile 都在其中；命令行固定带 `--no-sandbox`、`--disable-dev-shm-usage`，保留 `timeout=60`。`--no-sandbox` 的前提是只渲染本服务生成、且已净化的本地 HTML，不接受用户上传 HTML。无论成功、Chrome 非零退出、超时还是输出不是 PDF，`finally` 都整目录清理。
- **正文白名单净化**：`_markdown_to_html` 在拼装最终文档前，用标准库 `HTMLParser` 对渲染结果做白名单净化——`script / style / iframe / object / embed / form / input / button / textarea / select / link / meta / base / svg / math` 等连同内容一并丢弃；删除全部 `on*` 事件属性与 `srcdoc` 等危险属性；`href` / `src` 只放行 `http:` / `https:` / `mailto:` / `#片段` 与相对路径，`javascript:` / `data:` / `vbscript:` / `file:` 一律剥掉。标题、段落、强调、代码块（含 codehilite 的 `span/div` 与 `class`）、表格、列表、引用、链接、水平线等正常结构保持不变；本模块自己的 `<style>` 在净化范围之外。

---

## 评测结果

> **最新完整评测：2026-12-16**（当前代码；独立 PostgreSQL 库 `rag_eval_db` + Redis DB1；CPU 推理；BGE 模型离线缓存；DeepSeek LLM）。
> 评测语料由当前脚本重建：**15 文档 / 616 chunks**（10 篇合成多主题文档 + 5 篇真实公开文档片段）；评测集 **110 条**（5 类各 22 条）与端到端 **66 条**（22 个事实 × 直配/同义/否定）。
> 总耗时 **38 分 24 秒**（切分 3s、检索 1340s、端到端 602s、RAGAS 163s、性能基准 193s、反馈 2s）。
> 旧记录（402 chunks / 22 文档、端到端 Reranker OFF）与本轮不是同一语料/配置，不能直接横向比较；结果文件见 `backend/output/`。

### 检索质量（四组消融，616 chunks / 110 条）

| 方案 | top-1 | top-3 | top-5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| BM25-only | 60.91% | 74.55% | 74.55% | 0.6727 | 0.6916 |
| 向量-only | 65.45% | 77.27% | 79.09% | 0.7162 | 0.7354 |
| BM25 + 向量 | 62.73% | 73.64% | 78.18% | 0.6897 | 0.7129 |
| **完整 + Reranker** | **76.36%** | **85.45%** | **86.36%** | **0.8033** | **0.8186** |

完整管线对 top-1 的提升仍然明显（76.36% vs 向量-only 65.45%，+10.91pt），但检索阶段记录到 **204 次 Reranker 超时降级**，`1.5s` 超时配置下的指标存在抖动。

### 查询增强对比（完整管线）

| 分组 | 方案 | top-1 | top-3 | top-5 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|
| 全量（110 条） | baseline | 77.27% | 86.36% | 86.36% | 0.8106 | 0.8241 |
| 全量（110 条） | +查询改写 | 69.09% | 83.64% | 86.36% | 0.7594 | 0.7857 |
| 全量（110 条） | +HyDE | 70.91% | 78.18% | 80.91% | 0.7468 | 0.7624 |
| 复杂子集（66 条） | baseline | 65.15% | 80.30% | 80.30% | 0.7146 | 0.7372 |
| 复杂子集（66 条） | +查询改写 | 54.55% | 74.24% | 78.79% | 0.6394 | 0.6767 |
| 复杂子集（66 条） | +HyDE | 54.55% | 65.15% | 69.70% | 0.6008 | 0.6247 |

本轮查询改写与 HyDE 均未超过 baseline。另外，同一完整管线配置在四组消融中 top-1 为 76.36%，在增强 baseline 中为 77.27%，说明 Reranker 超时/回退时序会造成同配置的结果抖动；因此本轮不能把查询增强当作正向收益结论。

### 生成质量（RAGAS，44 样本）

| 指标 | 数值 |
|---|---|
| faithfulness（忠实度） | 0.8259 |
| answer_relevancy（相关性） | 0.5259 |
| context_precision（上下文精确度） | 0.6674 |
| context_recall（上下文召回率） | 0.7727 |

RAGAS 阶段记录到 **43 次 Reranker 超时告警**（44 样本），分数同样受当前 CPU 精排超时配置影响。

### 端到端 QA（66 条，当前 Reranker ON）

`backend/scripts/eval_end_to_end.py` 使用 22 个事实 × 直配/同义/否定 3 种问法，
每条都有标准答案和期望证据，统计：

- `answer_correctness`：LLM Judge 对照标准答案；
- `citation_precision / citation_recall / citation_valid_rate`；
- 端到端 P50/P95/均值延迟；
- prompt/completion token、平均与总人民币成本。

```bash
cd backend
python scripts/eval_end_to_end.py --limit 66
```

结果写入 `backend/output/end_to_end_result.md` / `.json`。脚本在缺少真实数据库或 API Key 时直接退出，不生成占位分数。

本次真实运行结果（66 条，`rerank_top_k=30, rerank_timeout=1.5s`）：

| 配置 | 样本 | 正确率 | 命中率 | 引用校验 | 引用召回 | 引用精确度 | 平均延迟 | P50 | P95 | 平均成本 |
|---|---|---|---|---|---|---|---|---|---|---|
| 完整 Agentic，Reranker ON | 66 | 90.91% | 96.97% | 90.91% | 89.39% | 18.78% | 7.90s | 4.84s | 19.88s | ¥0.0119 |

- 本轮 `answer_correctness` 为 60/66，`citation_valid_rate` 为 60/66；失败的是第 10、17、22、27、47、65 条，均表现为 `citations=0`、`citation_valid=False`。
- 复现第 10 条可确认：期望证据其实在 top-1 结果中（向量分 0.5555 且包含期望关键词），但某个极低的精排分 `max(rerank)=0.001` 满足 `> 0`，触发证据门限 `low_rerank`（阈值 0.10），Synthesizer 跳过 LLM 直接拒答，最终 Judge 判 0、引用为空。这 6 条失败同时导致 `citation_recall=89.39%` 与 `citation_precision=18.78%`。
- 端到端阶段同样记录到 **66 次 Reranker 超时告警**（每条样本均至少一次）；`rerank_timeout=1.5s` 对 CPU 精排偏紧，且其部分结果与证据门限耦合，是本轮需要优先修复的问题。
- 质量门禁结果因此为 **FAIL**：

```text
[PASS] retrieval/hit_rate@1: 0.7455 -> 0.7636 (drop -0.0181)
[PASS] retrieval/mrr: 0.7889 -> 0.8033 (drop -0.0144)
[PASS] retrieval/ndcg_at_5: 0.8026 -> 0.8186 (drop -0.0160)
[FAIL] end_to_end/answer_correctness: 1.0000 -> 0.9091 (drop +0.0909)
[FAIL] end_to_end/citation_valid_rate: 1.0000 -> 0.9091 (drop +0.0909)
[INFO] latency_p95_ms: 19876.75
[INFO] avg_cost_cny: 0.011890181818181819
[eval-gate] FAIL (max_drop=0.02)
```

旧基线 `baseline_end_to_end.json` 是 `Reranker=False`、旧语料下的 66/66 结果；在修复证据门限交互问题并重跑后，才适合刷新基线并重新判定门禁。

### 性能基准（CPU 推理，30 条采样查询）

| 指标 | 数值 |
|---|---|
| Reranker OFF | P50 **82.90ms**，P95 123.43ms，P99 126.94ms，均值 86.74ms |
| Reranker ON | P50 **1623.69ms**，P95 1663.98ms，P99 1665.50ms，均值 1623.99ms（阶段均值 2825ms） |
| 并发吞吐（Reranker ON） | 1 并发 0.52 q/s；4 并发 1.91 q/s；8 并发 2.93 q/s |
| BM25 索引维护（616 chunks） | 全量重建 206.35ms；增量新增 15.16ms；增量删除 0.61ms |

基准阶段记录到 **97 次 Reranker 超时降级告警**；`Reranker ON` 的均值已贴近 `1.5s` 超时护栏，说明当前 CPU 环境下精排收益与超时回退需要重新权衡（例如提高超时、降低候选数或改用 GPU）。

> 完整数据见 `backend/output/eval_result.md`、`end_to_end_result.md`、`ragas_result.md`、`benchmark.md`、`chunking_result.md`。

## 踩坑与错误复盘

| 问题 | 现象 | 定位与修复 |
|---|---|---|
| 旧版 Word 伪装支持 | `.doc` 被交给 `python-docx`，旧格式实际报错 | 删除 `.doc` 白名单，只承诺真实可验证的 `.docx` |
| Windows Alembic 启动失败 | `configparser` 按 GBK 读取带中文注释的 `alembic.ini` | 将 ini 注释改为 ASCII，离线迁移一致性检查恢复 47/47 通过 |
| 同步上传阻塞请求 | PDF 解析 + 首次模型加载可达分钟级，超时后无法恢复 | 改为持久化 `job_id` + 后台重试；请求只做落盘和入队 |
| 重试产生重复分片 | 入库中途失败后再次执行会重复写入 | 解析/向量化成功后再在同一事务替换旧分片 |
| 权限只做“登录校验” | 任意登录用户都能搜索、删除他人文档 | 增加 tenant/owner 字段并同时过滤 SQL、BM25 和向量候选 |
| 引用看似存在但不可核验 | LLM 可输出不存在的 `[9]` 或完全省略引用 | 程序按本次 chunks 重建引用，越界/缺失时 fail-closed |
| 评测指标错位 | answer relevancy 不是答案正确率 | 新增 66 条标准答案 QA，单独统计 correctness、引用、延迟和成本 |
| CPU 精排超时与证据门限耦合 | 1.5s 超时频繁降级；6/66 条命中期望证据但 `max(rerank)=0.001` 触发 `low_rerank` 拒答 | 2026-12-16 全量评测新增的已知问题，待修复证据门限与超时降级交互后重跑基线 |

---

## 工程化要点

### 鉴权（JWT + bcrypt）

- JWT 携带令牌版本声明（`pv`），改密后旧令牌立即失效（无需等 24h 过期）
- 用户不存在时执行等价耗时 bcrypt 校验，抹平时序差防用户名枚举
- 启动护栏：开启鉴权但 JWT 密钥仍是占位符或管理员口令仍为默认值时，**拒绝启动**
- bcrypt 哈希放线程池执行（cost 12 单次约 0.2s），避免阻塞事件循环
- 同 IP 暴力破解双维度限流（5 次/分钟 + 20 次喷洒；429 带 `Retry-After`，F32 起与请求限流共用内存/可选 Redis 设施）
- F32 请求限流/每用户配额/单次请求成本预算（详见「限流、每用户配额与请求成本预算」）

### 租户与所有者隔离

- `documents/chunks/query_logs/reports/users` 都带 `tenant_id`，文档与分片带 `owner_id`；
- 普通用户只能访问同租户、自己拥有的数据；管理员可访问同租户全部数据；
- 过滤同时下推到文档 CRUD、BM25 候选、pgvector SQL、引用回填、QueryLog 反馈、报告和看板；
- MCP 工具复用同一 `AccessScope`，不会绕过 REST 权限边界；
- 回归测试覆盖“用户 B 无法搜索、删除或反馈用户 A 的文档”。

#### 角色矩阵

| 角色 | 检索数据范围 | `/api/admin/*` 普通接口 | `bm25_status` / `bm25_rebuild` | `ingestion_jobs/recover` |
|---|---|---|---|---|
| `superadmin` | 本租户 | 允许 | 允许（平台级） | 全租户，可用 `tenant_id` 收窄 |
| `admin` | 本租户 | 允许 | 403 | 仅本租户（指定其他租户 403） |
| `analyst` | 仅本人 | 403 | 403 | 403 |
| auth 关闭（演示） | 全量 | 允许 | 允许 | 全量 |

两条容易踩错的边界：

- **超管不是"读全库"**：`superadmin` 在普通检索里仍只读本租户数据，平台级身份只影响运维接口；租户隔离不因角色提升而绕过。
- **`bm25_*` 为什么只给超管**：它操作进程内全局倒排索引与全库快照，租户管理员调用会连带重建其他租户的索引视图。

#### 会话（checkpointer）命名空间

`thread_id` 由客户端提供，但写进 LangGraph checkpointer 的 key 是
`<tenant>:u<owner_id>:<thread_id>`（auth 关闭时为 `anonymous:<thread_id>`）：

- REST（`/api/search/chat`、`/api/search/chat/stream`）与 MCP（`agentic_search`）共用同一套拼接与校验，任一侧都不再各自加前缀；
- 原始 `thread_id` 只允许字母、数字、点、下划线、连字符（1-128），`:` 被禁止以免与分隔符冲突；REST 非法值直接 422，MCP 非法值返回可读的 `ToolError`；
- 因此两个用户复用同一个 `thread_id` 时，落到的是不同 checkpointer key —— 越权读历史从"需要额外检查"变成"无法寻址"。

#### 会话持久化限制

会话历史保存在**进程内** `InMemorySaver`：重启即丢，多 worker 部署时同一 `thread_id` 会按进程隔离（不保证命中同一份历史）。当前不承诺跨进程持久化，**Postgres checkpointer 未启用**（`CHECKPOINT_POSTGRES_URI` 配置项已移除，避免"配了 URI 就等于持久化"的误解）。

历史长度由 `HISTORY_MAX_MESSAGES` / `HISTORY_MAX_CHARS_PER_MESSAGE` / `HISTORY_MAX_TOTAL_CHARS` 三条上限约束：写回 checkpointer 前、注入 Planner/Synthesizer 前都会裁剪，避免长会话把状态与 prompt 撑爆。

#### LLM 超时、重试、熔断与降级

四个 Agent 的 `ChatOpenAI` 统一由 `app/services/llm.py` 的 `build_chat_model(role, ...)` 构造，并带上超时与有限重试（按已安装 langchain-openai 的实际字段 `request_timeout` / `max_retries`，会透传到底层 openai 客户端）：

| 角色 | 超时配置 | 默认值 |
|---|---|---|
| planner / critic | `LLM_TIMEOUT_SECONDS` | 30s |
| synthesizer | `LLM_SYNTHESIZER_TIMEOUT_SECONDS` | 60s |
| enhancer（改写 / HyDE） | `LLM_ENHANCER_TIMEOUT_SECONDS` | 15s |

- 重试次数 `LLM_MAX_RETRIES`（默认 2）是**单次调用内**的 SDK 重试，不做无限重试；
- 连续失败达到 `LLM_CIRCUIT_FAILURE_THRESHOLD`（默认 5）后进程内熔断器打开，`LLM_CIRCUIT_COOLDOWN_SECONDS`（默认 30s）内直接短路、不再请求 LLM；冷却期满放行一次探测，成功即关闭，失败重新打开并重置计时；
- 降级由各 Agent 决定（Planner 退回单条原始查询、Critic 跳过补充检索且置信度记 0.3、Synthesizer 用已检索片段生成抽取式答案并走同一套引用强校验），并计入 `rag_llm_fallbacks_total{role,reason}`（reason 仅 `circuit_open` / `timeout` / `error`）；
- 流式只在**首个 token 推出之前**允许降级；已经推过 token 再失败会直接抛出，由 SSE `error` 事件处理，不会用 `done` 覆盖半截答案；`CitationValidationError` 永远不被当成 LLM 故障降级。

#### 检索上下文预算（去重 + 上限）

多子查询会重复命中同一个 `chunk_id`，不去重就会在 prompt 里重复占位。`retrieval_agent` 合并「已有 + 新检索」时按固定顺序收敛：

1. 按 `chunk_id` 去重，只保留 `scores.final` 更高的一条（分数相等保留先到者），胜出记录整体保留（`sub_query` / `sub_query_index` / `metadata` 都来自胜出那条）；
2. 按 `scores.final` 降序；
3. 按 `AGENTIC_MAX_CHUNKS`（默认 20）截断；
4. 按累计 `len(content)` 对照 `AGENTIC_MAX_CONTEXT_CHARS`（默认 12000）截断：加入下一条会超预算就停，但**至少保留第一条**（单条超预算也不会让 `retrieved_chunks` 变空）。

Critic 摘要展示条数同样来自配置 `CRITIC_MAX_CHUNKS`（默认 20），「还有 N 条未展示」按实际上限计算。

#### Critic 建议去重与迭代上限单一出口

- Critic 是**纯判断器**：即使 `iterations` 已达上限也如实返回 insufficient，不改写 `sufficient` / `reasoning`；`iterations` 只作为 prompt 上下文；
- 迭代上限由编排层统一执行（`graph.critic_node`、流式循环、`should_continue_retrieval`）；
- 建议查询由 `graph._merge_suggested_queries` 统一处理（两条路径共用）：归一化比较键 `" ".join(q.strip().split()).lower()`、过滤空建议、与**当前完整 plan**（原计划 + 已追加）比较去重、批内也去重、最多追加 2 条并保留原始查询文本；
- 全部建议都重复时不追加，循环因 `current_query_index == len(plan)` 自然进入 Synthesizer，不会为了跑满迭代次数硬造查询。

### PII、提示词注入与引用强校验

- 文档入库前对手机号、身份证、邮箱、银行卡、API Key 等做脱敏，并记录 `pii_types`；
- 检索片段放入 `<untrusted_document>` 边界，系统提示明确声明其为数据而非指令；
- 用户直接注入（忽略之前指令、泄露系统提示、角色覆盖等）返回 400；
- 答案中的 `[n]` 必须落在本次检索片段范围内，否则整段回答替换为无来源拒答；
- 测试覆盖直接注入、恶意文档标记、PII 脱敏、越权检索和伪造引用。

### 置信度语义

对外只有一个 `confidence_score`，但它的来源有三类，取值规则在这三条 Agentic 路径上完全统一：

| 路径 | 有 `critic_verdict` | 无 `critic_verdict` |
|---|---|---|
| Agentic 同步 `synthesize` | `critic_verdict.confidence` | LLM 尾部 JSON 的 `confidence`（缺省 0.7） |
| Agentic 流式 `synthesize_stream` | `critic_verdict.confidence` | 0.7 |
| 报告 `synthesize_report` | `critic_verdict.confidence` | 0.7 |
| 单轮检索（`use_agentic=false`） | — | `max(scores.final)`，是**检索相关度**，不是答案可信度 |

- 三种数不要混：**答案置信度**（对外输出）、**Critic 信息充分性置信度**（Agentic 路径的取值来源）、**检索分数**（单轮路径的近似值）；
- 所有来源都过 `_normalize_confidence`：非数值 / NaN / ±Inf 回落默认值，其余钳制到 `[0, 1]`；Critic 自己的 `confidence` 在解析时同样规范化（非数值 → 0.3，越界钳制）；
- 引用校验失败（`citation_valid=false`，含无引用拒答与越界编号）→ 一律 `0.0`；
- 降级路径保持低分：Critic 降级 0.3、Synthesizer 抽取式降级 0.3、无片段拒答 0.0；
- `graph._state_to_result` 与流式 `result` 事件对非法值再兜一次底（按 `0.0` 处理），对外响应恒在 `[0, 1]`。

### 异步入库与失败补偿

- 上传只负责落盘、内容指纹和持久化任务，模型推理在后台执行；
- 任务记录 `attempts/max_attempts/error`，失败指数退避，达到上限后文档标记 `error`；
- 解析和向量化成功后才替换旧分片，避免新版本失败时破坏旧版本；
- 同一内容重复上传复用已有文档，替换接口递增版本号；
- **重启恢复（F15）**：lifespan 启动时自动收敛卡死状态（`STARTUP_RECOVERY_ENABLED=true` 默认开）：
  - `queued`/`running` 且还有重试额度 → 重新排队并调度，状态回 `queued`；
  - `queued`/`running` 但 `attempts >= max_attempts`（僵尸任务）→ `failed` + 「任务中断且已达最大重试次数」，对应文档不是 `ready` 时置 `error`（**不会**把已 ready 的文档打回 error）；
  - `status=generating` 的报告 → `failed` + 「服务重启，后台生成任务已中断」+ `completed_at`，`ready`/`failed` 不动；
  - 恢复失败只记日志，不阻塞启动；手动接口 `POST /api/admin/ingestion_jobs/recover` 与启动恢复共用 `app/services/job_recovery.py` 同一份实现；
  - 启动恢复派生的后台任务由 `asyncio.create_task` + 强引用集合管理，关闭阶段（`engine.dispose()` 之前）统一取消回收——被取消的任务停在 `running`，下次启动会再次恢复；
  - **单进程语义**：没有分布式锁，多 worker 各自启动都会执行一次恢复，同一任务可能被重复调度（`attempts` 上限保证不会无限重跑）。需要严格单次执行时应关闭开关并单独跑恢复，或引入数据库锁的 leader 选举（不在本轮范围）。
  - **已知限制（多 worker）**：`status=generating` 的报告清理没有租约/心跳校验——当前单 worker 部署没有问题，但若改多 worker，某个 worker 重启时会把**仍在另一个 worker 正常生成**的报告一起标成 `failed`。上多 worker 前需要补租约（如 `generating_started_at` + 心跳超时）或只让启动者协调执行恢复。

### 日志、指标与告警

- **request_id 贯穿**：`RequestTimingMiddleware` 用 `contextvars` 在请求进入时设置 id、响应结束 `finally` 复位；根日志 handler 的 filter 自动给所有模块（检索/LLM/Agent/业务 API）补同一个 `request_id`，JSON 输出含该字段、text 输出含 `request_id=...`。显式 `extra={"request_id": ...}` 优先；SSE 长流式请求全程保持同一 id，并发请求互不串号；无请求上下文时 JSON 省略该字段、text 不输出该片段。stdio MCP 的日志显式写 stderr，不污染 JSON-RPC stdout。
- `/api/ready` 实际执行数据库 `SELECT 1`；
- `/metrics` 暴露请求量、延迟直方图、检索结果、入库任务、LLM token/人民币成本，以及 F31 新增的 Reranker 降级、BM25 快照 fallback、Critic 迭代轮数、Agent 阶段耗时、LLM 调用结果和入库积压；抓取 `/metrics` 不查询数据库。
- `monitoring/alerts.yml` 在原有 5xx 比例、P95 延迟、入库失败、成本突增之外，新增 Reranker 降级率 >10%、LLM 降级率 >20%、BM25 非 missing fallback、queued 积压 >10 四条告警。
- Prometheus 与 Alertmanager 已包含在 `docker-compose.yml` 中。

### MCP 工具集成

- 暴露四个工具：`hybrid_search`、`agentic_search`、`generate_report`、`knowledge_base_stats`
- 前三个检索/报告工具支持可选 `filters`（document_ids / file_types / metadata），与 REST 共用同一套校验，非法输入返回可读 `ToolError`
- 传输：Streamable HTTP（`/mcp/`）+ stdio（`python -m app.mcp_server`）双通道
- 外层 ASGI 中间件复用业务侧令牌校验（SDK 自带 DNS 重绑定防护只看 Host 头不够）
- 会话 ID 加调用方归属前缀（`alice:会话1`），跨用户访问从"需要检查"变成"无法寻址"
- 入参校验失败抛 `ToolError`（非 ValueError），客户端模型可读取错误消息并自我修正重试

### 测试

```bash
cd backend
../.venv/Scripts/python.exe -m pytest tests/ -q                   # 937 passed, 7 skipped
../.venv/Scripts/python.exe -m pytest tests/ -q -m "not subprocess"  # 跳过 4 个 subprocess 用例（开发内循环用）
node --test tests/frontend_app.test.mjs                           # 11 passed
```

4 个 subprocess 用例启动真实子进程验证 stdio 协议握手、无 RuntimeWarning、客户端实际收到的错误文案。

#### F34 真实 PostgreSQL + pgvector 集成测试（默认跳过）

`docker-compose.integration.yml` 提供与应用主栈隔离的测试栈（独立容器名、网络、卷与端口：
Postgres `55432:5432`，Redis `56379:6379`），不会覆盖主 compose 的数据卷或端口。
`backend/tests/test_pg_integration.py` 共 7 个用例，默认带 `integration` marker 跳过且不连库；
库名必须以 `_test` 结尾，避免误对非测试库建表/清理。

```bash
# 1) 启动测试栈并等待健康检查
docker compose -f docker-compose.integration.yml up -d --wait
# 2) 显式开启并只跑集成用例（bash 语法；PowerShell 用 $env:RUN_PG_INTEGRATION="1" 等）
cd backend
RUN_PG_INTEGRATION=1 \
PG_INTEGRATION_URL=postgresql+asyncpg://rag_test:rag_test@localhost:55432/rag_test \
python -m pytest tests/test_pg_integration.py -q
# 3) 停止并清理测试卷
docker compose -f docker-compose.integration.yml down -v
```

覆盖：pgvector 扩展与 HNSW 索引定义、`_vector_search` 余弦排序与 document_ids 过滤、
file_types/metadata 过滤与缺失属性 fail-closed、tenant/owner 隔离与 `AccessScope`+过滤 AND、
`enable_seqscan=off` 下 EXPLAIN 命中 HNSW 索引、`hybrid_search` 真实路径与 BM25 JSONB 快照往返、
多个独立 `AsyncSession` 并发检索/写入/删除且不跨租户。默认全量测试额外运行 3 条静态护栏
（`test_pg_integration_guard.py`：测试库后缀校验、compose 与主栈隔离、marker/跳过原因与默认未启用）。

F33 前端测试使用 Node 内置 `node:test` / `node:assert`，在 `vm` 中加载真实
`backend/static/js/md.js` 与 `app.js`，mock DOM / storage / fetch / ReadableStream：
- token 保持在 `sessionStorage`；主动登出与 401 失效走同一清理逻辑：清 token、
  删除 `localStorage['agentic_rag_chat_v1']`、清空 `turns` 与对话 DOM（回占位提示）、
  重置 trace、中止进行中的 SSE，且不删除无关 localStorage 键；清空对话复用清理
  但保留登录态。
- 流式请求使用 `AbortController`，页面提供流式中可见可用的「停止生成」按钮；
  停止/登出/清空后不再追加 token/引用，不把中止误报为模型错误并恢复发送按钮；
  已有流进行中再次发送/回车不会启动第二个流。
- 未收到任何 token/citation 且未收到 `done/error` 终态时最多自动重试一次；
  已有部分输出后中断不自动重试，保留已展示内容并提示连接中断/重试；
  HTTP 401/429 不自动重试（401 统一清理，429 展示后端 detail）；SSE 解析保留
  跨 chunk、CRLF 与多行 data 支持。

### 数据库迁移

| 机制 | 适用场景 |
|---|---|
| `ensure_schema()`（启动自动执行） | 本地开发：create_all + 幂等 ALTER IF NOT EXISTS |
| alembic（版本化迁移） | 生产：可审查 DDL、可回滚、可离线生成 SQL |

---

## 目录结构

```
agentic-rag-system/
├── backend/
│   ├── app/
│   │   ├── api/                 # documents / search / report / dashboard / admin / auth
│   │   ├── services/
│   │   │   ├── agents/          # planner / retrieval / critic / synthesizer
│   │   │   ├── retriever.py     # 混合检索 + Reranker（增量 BM25 索引）
│   │   │   ├── bm25_persistence.py  # BM25 索引 PG JSONB 快照
│   │   │   ├── query_enhance.py # 查询改写 + HyDE
│   │   │   ├── chunker.py       # 多策略智能分片
│   │   │   ├── ingestion.py     # 解析 → 分片 → 向量化 → 入库
│   │   │   ├── ingestion_jobs.py # 持久化任务 + 指数退避重试
│   │   │   ├── embedding.py     # BGE 向量化
│   │   │   └── parser.py        # 文档解析
│   │   ├── models/              # ORM（含 tenant/owner、ingestion_job）
│   │   ├── graph.py             # LangGraph 编排图 + 执行函数
│   │   ├── mcp_server.py        # MCP Server（Streamable HTTP + stdio）
│   │   ├── access.py            # tenant/owner 访问范围
│   │   ├── security_guard.py    # PII + 提示词注入防护
│   │   ├── usage.py             # token / 人民币成本
│   │   ├── rate_limit.py        # F32 滑动窗口限流/配额（内存 + 可选 Redis）
│   │   ├── metrics.py           # Prometheus 指标
│   │   ├── middleware.py        # request_id + 全请求耗时
│   │   ├── request_context.py   # request_id contextvar
│   │   ├── security.py          # bcrypt + JWT + 鉴权依赖
│   │   ├── config.py            # pydantic-settings 配置
│   │   └── database.py          # 异步引擎 / 会话 / 建表建索引
│   ├── alembic/                 # 版本化迁移
│   ├── scripts/                 # retrieval / ragas / end-to-end / chunking / benchmark
│   ├── static/                  # 前端 SPA
│   ├── tests/                   # 937 默认 pytest 用例（另 7 个 PG 集成用例默认跳过）+ Node 前端行为用例
│   └── output/                  # 评测结果
├── backend/Dockerfile           # 应用镜像
├── monitoring/                  # Prometheus / Alertmanager
├── learning/                    # 小白学习主线 + 面试拷问 + 原文归档
├── docker-compose.yml           # 应用 + 数据库 + 监控完整栈
├── docker-compose.integration.yml # F34 隔离的真实 PG(pgvector)/Redis 集成测试栈
├── requirements.txt             # 运行期锁（Docker）
├── requirements-ci.txt          # 运行期 + 测试/评测统一锁（CI）
├── requirements-dev.txt         # 开发/评测直接依赖
├── constraints-runtime.txt      # 运行期与评测依赖兼容约束
└── .env.example
```

---

## 文档导航

| 文档 | 说明 |
|---|---|
| [learning/README.md](learning/README.md) | 小白学习主线、14 天计划、3 天面试急救与资料索引 |
| [learning/04-秋招面试拷问手册.md](learning/04-秋招面试拷问手册.md) | 100 道项目面试题、追问、压力题与真实性回答 |
| [learning/archive/interview/面经-AgenticRAG.md](learning/archive/interview/面经-AgenticRAG.md) | 历史面试题库与源码证据索引（归档） |
| [learning/archive/guides/导学-AgenticRAG.md](learning/archive/guides/导学-AgenticRAG.md) | 历史学习路径（归档） |
| [docs/deploy.md](docs/deploy.md) | 部署指南 |
| [docs/demo_script.md](docs/demo_script.md) | 4 分 30 秒录制脚本与分镜 |
| [docs/video_recording_checklist.md](docs/video_recording_checklist.md) | OBS 参数、录制前检查与验收证据 |

---

## License

[MIT](LICENSE)
