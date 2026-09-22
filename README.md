# Agentic RAG 企业智能搜索与自动调研系统

基于 **多智能体 Agentic 编排 + 混合检索（BM25 + 向量 + Reranker）+ 引用溯源** 的企业级 RAG 平台。上传文档后即可自然语言问答，并自动生成带引用的结构化调研报告。

> **技术栈**：FastAPI · LangGraph · PostgreSQL + pgvector · Redis · BGE（本地 Embedding / Reranker）· DeepSeek LLM · 原生 JS 前端

---

## ✨ 核心特性

- **多智能体 Agentic RAG**：LangGraph 编排 `Planner → Retrieval → Critic → Synthesizer` 四智能体，Critic 判定信息充分性、不足自动补查，迭代上限防死循环。
- **混合检索 + 查询增强**：BM25 稀疏检索（自研 jieba 倒排索引）+ pgvector 稠密检索（HNSW），RRF 融合 + BGE-Reranker 精排；支持 LLM 查询改写 / HyDE。
- **可量化评测**：自建 110 条评测集 × 402 分片知识库，四组消融——完整管线 top-1 74.55%、MRR 0.7889、nDCG@5 0.8026；RAGAS 生成质量四指标。
- **工程化完备**：BM25 索引持久化（PG JSONB 快照，冷启动提速 ~70×）、Reranker 超时降级 + Top-K 截断、检索性能基准、193 个 pytest 用例全绿（含 stdio 协议握手与 MCP 工具端到端）。
- **JWT 鉴权**：bcrypt 密码哈希 + JWT（HS256），`AUTH_ENABLED=true` 一键启用，前端登录弹窗自动跟随 401。
- **MCP 工具集成**：核心能力以标准 MCP 工具暴露（Streamable HTTP `/mcp` + stdio 双通道），外部 Agent 可发现并调用。
- **完整业务闭环**：文档入库 → 多轮对话（指代消解）→ SSE 流式回答 → 引用溯源 → 自动调研报告（MD/PDF）→ 反馈看板。

---

## 🏗️ 架构

### 四模块（业务面）

| 模块 | 路由前缀 | 职责 |
|---|---|---|
| 文档管理 | `/api/documents` | 上传 / 批量导入 / 列表 / 详情 / 删除 |
| 搜索问答 | `/api/search` | 单轮检索、Agentic 问答、SSE 流式、反馈 |
| 调研报告 | `/api/reports` | 后台生成报告、列表、Markdown / PDF 下载 |
| 运营看板 | `/api/dashboard` | 统计、热点问题、低置信度队列、检索指标 |

### 四智能体（Agent 编排面）

```mermaid
flowchart LR
    Q[用户问题] --> P[Planner 问题分解]
    P --> R[Retrieval 混合检索]
    R --> C[Critic 充分性审查]
    C -->|信息不足| R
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
    end

    subgraph Core[Agentic RAG 核心]
        GRAPH[LangGraph 编排图<br/>Planner → Retrieval → Critic → Synthesizer]
        RET[HybridRetriever<br/>BM25 + pgvector + RRF + Reranker]
        EMB[BGE Embedding / Reranker<br/>本地推理]
    end

    subgraph Store[存储]
        PG[(PostgreSQL + pgvector)]
        RD[(Redis)]
    end

    SPA --> API
    API --> GRAPH
    GRAPH --> RET
    RET --> EMB
    RET --> PG
    RET -. "BM25 索引快照" .-> PG
```

---

## 🛠️ 技术栈

| 层 | 技术 |
|---|---|
| Web 框架 | FastAPI · Uvicorn · SSE（sse-starlette） |
| Agent 编排 | LangGraph · LangChain |
| LLM | DeepSeek Chat（兼容任意 OpenAI 格式 API） |
| 检索 | PostgreSQL + pgvector（HNSW）· 自研 BM25 倒排索引（jieba 分词）· sentence-transformers（BGE） |
| 查询增强 | LLM 查询改写（rewrite）· HyDE 假设文档向量（默认关，可开关） |
| 鉴权 | JWT（python-jose）· bcrypt 密码哈希 · `AUTH_ENABLED` 一键开关 |
| MCP | 官方 `mcp` SDK 2.x · MCPServer · Streamable HTTP + stdio 双传输 |
| 会话持久化 | LangGraph checkpointer（内存默认，可切 Postgres） |
| 存储 | PostgreSQL · Redis |
| 文档解析 | pdfplumber · python-docx · BeautifulSoup · html2text |
| 报告导出 | python-markdown + Chrome headless（`--print-to-pdf`） |
| 评测 | pytest · ragas（LLM-as-judge 生成质量四指标） |
| 前端 | 原生 HTML / CSS / JS（无框架，手写 SSE 客户端与 Markdown 渲染） |

---

## 📁 目录结构

```
agentic-rag-system/
├── backend/
│   ├── app/
│   │   ├── api/                 # documents / search / report / dashboard / admin / auth 路由
│   │   ├── services/
│   │   │   ├── agents/          # planner / retrieval / critic / synthesizer
│   │   │   ├── ingestion.py     # 解析 → 分片 → 向量化 → 入库
│   │   │   ├── retriever.py     # 混合检索 + Reranker（增量 BM25 索引）
│   │   │   ├── bm25_persistence.py  # BM25 索引 PG JSONB 快照
│   │   │   ├── query_enhance.py # 查询改写 + HyDE
│   │   │   ├── chunker.py       # 多策略智能分片
│   │   │   ├── embedding.py     # BGE 向量化
│   │   │   └── parser.py        # 文档解析
│   │   ├── models/              # ORM（document / chunk / query_log / report / bm25_index_state / user）
│   │   ├── schemas/             # Pydantic 模型
│   │   ├── graph.py             # LangGraph 编排图 + 执行函数
│   │   ├── mcp_server.py        # MCP Server：Streamable HTTP + stdio 双传输
│   │   ├── security.py          # bcrypt 哈希 + JWT 签发/校验 + 鉴权依赖
│   │   ├── middleware.py        # 请求耗时 / 状态码日志中间件
│   │   ├── config.py            # 配置（.env / 环境变量）
│   │   └── database.py          # 异步引擎 / 会话 / 建表建索引
│   ├── alembic/                 # 数据库迁移（env.py 从 settings 读 URL；支持离线 --sql）
│   ├── alembic.ini
│   ├── scripts/                 # 评测脚本（eval_data / eval_retrieval / eval_ragas / benchmark）
│   ├── static/                  # 前端 SPA
│   ├── tests/                   # pytest（193 用例；stdio_session.py 是 stdio 用例的交互助手）
│   └── output/                  # 评测结果
├── scripts/                     # e2e 脚本、run_pytest.py、verify_*.py、init-db.sql
├── docs/                        # 部署文档
├── docker-compose.yml           # PostgreSQL + pgvector + Redis
├── requirements.txt
└── .env.example
```

---

## 🚀 快速开始

### 1. 启动依赖（PostgreSQL + pgvector + Redis）

```bash
docker compose up -d
```

首次启动会拉取 `pgvector/pgvector:pg16` 与 `redis:7-alpine`，并执行 `scripts/init-db.sql` 创建扩展。

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env：至少填写 DEEPSEEK_API_KEY；其余默认值即可本地跑通
```

### 3. 安装依赖

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

> 若本机连不上 huggingface.co，先设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。首次运行会自动下载 BGE embedding / reranker 模型（约 1.5GB）。

### 4. 启动服务

```bash
cd backend
python -m uvicorn app:app --port 8000
```

浏览器打开 <http://localhost:8000>（前端 SPA），API 前缀 `/api`，健康检查 <http://localhost:8000/api/health>。

> 模型已缓存时可用离线模式：`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m uvicorn app:app --port 8000`。

---

## 📖 API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查 |
| POST | `/api/documents/upload` | 上传单个文档并入库 |
| POST | `/api/documents/upload-batch` | 批量上传 |
| GET | `/api/documents` | 分页文档列表 |
| GET | `/api/documents/{id}` | 文档详情 |
| DELETE | `/api/documents/{id}` | 删除文档及分片 |
| GET | `/api/search` | 同步搜索 |
| POST | `/api/search/chat` | 问答（支持 `history` / `thread_id` 多轮） |
| POST | `/api/search/chat/stream` | SSE 流式问答 |
| POST | `/api/search/feedback` | 提交反馈 |
| POST | `/api/reports/generate` | 创建后台报告 |
| GET | `/api/reports` | 报告列表 |
| GET | `/api/reports/{id}/download` | 下载报告（`fmt=markdown` / `fmt=pdf`） |
| GET | `/api/dashboard/stats` | 知识库统计 |
| GET | `/api/dashboard/hot-queries` | 热点问题 |
| GET | `/api/dashboard/low-confidence` | 低置信度队列 |
| GET | `/api/dashboard/metrics` | 检索性能指标 |
| GET | `/api/admin/bm25_status` | BM25 索引状态（内存 / PG 快照一致性） |
| POST | `/api/admin/bm25_rebuild` | 全量重建 BM25 索引并落盘（**需 admin 角色**） |
| POST | `/api/auth/login` | 登录换取 JWT（免鉴权；失败 5 次/分钟锁定为 429） |
| GET | `/api/auth/me` | 当前登录用户（前端校验令牌） |
| POST | `/api/auth/change-password` | 修改当前用户密码（校验原密码） |
| POST | `/mcp/` | MCP Server（Streamable HTTP）：initialize / tools/list / tools/call |
| GET | `/mcp/` | MCP Server SSE 下行流通道（同端点，`Accept: text/event-stream`） |

### 鉴权（JWT + bcrypt）

- 默认 `AUTH_ENABLED=false`：本地演示免登录，行为与旧版完全一致。
- 置 `AUTH_ENABLED=true` 后，只有 `/api/health` 与 `/api/auth/login`（换取令牌入口）保持免鉴权，
  其余全部 `/api/*` 业务接口（含 `/api/auth/me`、`/api/auth/change-password`）与 `/mcp/` 端点
  都需要 `Authorization: Bearer <token>`；`/api/admin/*` 额外要求 `admin` 角色（`require_admin`）。
- 启动时自动种子管理员（`ADMIN_USERNAME` / `ADMIN_PASSWORD`）。**开启鉴权后若仍是默认口令
  `admin123` 或占位符 `JWT_SECRET`，应用直接拒绝启动**（fail-fast 护栏，不只是 warning）。
- 密码只存 bcrypt 哈希（直用 bcrypt 库，避开 passlib 与 bcrypt≥4.1 兼容问题）；口令统一截断到
  bcrypt 的 72 字节上限（中文约 24 字），超长口令不会导致启动/建用户失败。
- **bcrypt 单次约 0.2s（cost 12）**，登录与种子均放线程池执行，不阻塞事件循环（否则一次登录会卡住
  所有并发请求）。
  > 更正记录：本文与代码注释此前写「约 0.9s」。2026-09-22 复测（20 次采样，min 195ms / max 214ms；
  > 另起 4 个进程抢 CPU 也仅到 252ms）无法复现 0.9s，该值应为当时高负载下的单点测量。**以 0.2s 为准**，
  > 并注意这是负载敏感量，会随机器与并发变化。
- 登录防暴力破解（两个维度都要拦）：同 IP + 用户名 1 分钟内失败 5 次会 429；同 IP 换用户名喷洒
  累计 20 次同样 429。计数器容量有上界（超出按 LRU 淘汰，防内存被打满）。默认单进程内存态，
  **多实例部署需换 Redis**。
- 用户不存在与密码错误返回同一条 401，且用户不存在时仍执行一次等价耗时的 bcrypt 校验
  （否则「存在 vs 不存在」的耗时差可用来枚举用户名）。
- JWT 携带 `pv`（令牌版本）声明，与 `users.token_version` 比对；**改密后旧令牌立即失效**
  （否则无状态 JWT 只能等 24h 自然过期）。
- 令牌无效统一返回「无效或过期的令牌」，不回传底层库异常文本。
- 前端已对接：401 时清除失效令牌并弹登录框，token 存 `sessionStorage`（关标签页即失效），登出即清除；
  报告下载走 `fetch` + `Blob` 以携带 Bearer 头（`<a href>` 导航带不上授权头）。
- CORS 仅放行 `http://localhost:5173` / `http://localhost:3000`，且 `allow_credentials=false`
  （纯 Bearer 方案；`*` + credentials 会被浏览器回显任意来源并允许带凭证，属反模式）。

### MCP（工具集成标准接口）

- 挂载点：`/mcp/`（Streamable HTTP，远程客户端直连）；stdio 通道：`python -m app.mcp_server`。
- 暴露工具：`hybrid_search`（单轮混合检索）、`agentic_search`（多智能体问答）、`generate_report`（调研报告）、`knowledge_base_stats`（知识库统计）。
- 外部 Agent 通过 `tools/list` 发现、`tools/call` 调用，无需了解内部实现。
- 安全细节：
  - `AUTH_ENABLED=true` 时 `/mcp/` 需携带合法 Bearer Token（外层 ASGI 中间件校验签名、过期、
    用户存在且在启用中、令牌版本一致——即改密/停用/删除后旧令牌立刻失效）。
    这层不可省：mcp 2.x 自带的 DNS rebinding 防护**只看 Host 头**，而 Host 由客户端自由指定，
    任意能连通端口的客户端伪造 `Host: localhost:8000` 即可匿名调用（并非"仅限局域网"）。
  - **DNS rebinding 白名单必须显式配置**（`MCP_ALLOWED_HOSTS` / `MCP_ALLOWED_ORIGINS`）。
    SDK 自动开启防护时把白名单写死为 `127.0.0.1:*` / `localhost:*` / `[::1]:*`，两个坑：
    ① 模式带 `:*`，所以 `Host: 127.0.0.1`（不带端口）也会被 421；
    ② **部署到真实域名后 `/mcp` 会对每个请求返回 421**，且发生在鉴权之前，现象是「端点完全不可用」
    而不是「鉴权失败」。把域名加进 `MCP_ALLOWED_HOSTS` 即可。
  - 工具入参有长度上限（检索/问答 2000 字符、报告主题 500 字符、`thread_id` 128 字符），
    `top_k`、`depth` 收敛到 1-20 / 1-5。
  - 入参校验失败抛 `ToolError` 而非 `ValueError`：mcp SDK 只把 `ToolError` 的**原文**放进
    `CallToolResult.content` 交给调用方模型读（可据此自我修正重试）；其它异常一律包装成
    `Error executing tool <name>`，原文只留服务端日志。实测改为 `ToolError` 后，客户端能收到
    「query 过长（>2000 字符），请精简后重试」。
  - `agentic_search` 的 `thread_id` 会加上**已校验的调用方用户名**前缀再交给 LangGraph
    checkpointer（`alice:会话1`），因此不同主体即使传入同一个 `thread_id` 也落在不同会话上，
    跨用户读历史从「需要额外检查」变成「无法寻址」。stdio 传输无 HTTP 头，退化为 `anonymous:` 前缀。
  - stdio 模式下 stdout 是 JSON-RPC 通道，故启动信息一律走 stderr；`app/__init__.py` 采用
    「工厂 + 惰性构造」，使 `python -m app.mcp_server` 不再白构造一整套 FastAPI
    （实测等价语句 4430ms → 1546ms）。

---

## 🧪 测试与校验

```bash
cd backend
../.venv/Scripts/python.exe -m pytest tests/ -q                  # 193 passed（约 15s）
../.venv/Scripts/python.exe -m pytest tests/ -q -m "not subprocess"  # 189 passed（约 6s，跳过真子进程用例）
```

根目录的 `scripts/run_pytest.py` 是上面两条命令的等价封装，额外解决两个本机环境问题
（Git Bash 的 `tail`/`grep` 不可用；pytest 在系统 Temp 下回收旧临时目录会撞上沙箱的
批量删除防护，导致「全过但 rc=1」）。它把 `--basetemp` 指到项目内的全新目录规避后者，
并支持 `--repeat N` 重复跑同一批用例来定位 flaky：

```bash
.venv/Scripts/python.exe scripts/run_pytest.py -m "not subprocess"
.venv/Scripts/python.exe scripts/run_pytest.py --repeat 5 tests/test_stdio_entry.py
```

`tests/pytest.ini` 注册了 `subprocess` 标记：4 个用例会启动真实子进程验证「只有真进程才能验证」
的不变量（stdio 协议握手、无 `RuntimeWarning`、客户端实际收到的错误文案），单个 0.9~4s，
是全套耗时的主要来源。功能开发时可 `-m "not subprocess"` 跳过，提交前跑全套。

> **写 stdio 用例要注意**：SDK 只把 `initialize` 做成内联处理，其余方法由 task group 并发执行，
> 而读循环一遇 EOF 就会 `cancel_scope.cancel()` 掉在途 handler。所以「把多条消息一次性灌进
> stdin 再立刻关闭」的写法会让后续响应随机丢失（表现为 flaky）。
> 请用 `tests/stdio_session.py` 的 `StdioSession` 逐条交互：发一条 → 等到响应 → 再发下一条。

根目录另有三个可独立执行的证据脚本（都不需要可连的 Postgres）：

| 脚本 | 校验内容 |
|---|---|
| `scripts/verify_review_fixes.py` | 2026-09-22 代码审查结论的逐项复现（鉴权接线、CORS、MCP 鉴权、启动护栏、限流、时序抹平、改密失效、链接白名单） |
| `scripts/verify_alembic_schema.py` | 离线渲染 alembic DDL，与 `Base.metadata` 逐表逐列逐索引比对（防迁移与模型漂移） |
| `scripts/check_failed_report.py` / `check_failed_document.py` | 按需排查失败的报告 / 文档解析记录 |

---

## 🗄️ 数据库迁移

两套机制并存，用途不同：

| 机制 | 位置 | 适用场景 |
|---|---|---|
| `ensure_schema()` | `app/database.py`，应用启动时自动执行 | 本地开发 / 演示：`create_all` 建表 + 幂等 `ALTER ... IF NOT EXISTS` 补列，开箱即用、无需额外命令 |
| alembic | `backend/alembic/` | 生产 / 需要可回滚：版本化迁移、可审查 DDL、可 `downgrade` |

```bash
cd backend
../.venv/Scripts/python.exe -m alembic history                 # 查看迁移链
../.venv/Scripts/python.exe -m alembic upgrade head            # 升级到最新
../.venv/Scripts/python.exe -m alembic downgrade -1            # 回退一步
../.venv/Scripts/python.exe -m alembic upgrade head --sql      # 只生成 SQL，不连库（给 DBA 审查/执行）
```

- 数据库 URL 不写在 `alembic.ini`，由 `alembic/env.py` 从 `settings.sync_database_url` 读取，
  避免连接串写两份、改一处忘一处。
- 新增模型字段后：改 ORM → `alembic revision --autogenerate -m "..."`（需要可连的库）→
  人工核对生成的迁移 → 同时确认是否需要给 `ensure_schema()` 补一条幂等 `ALTER`（老库走这条）。
- 改完跑 `python ../scripts/verify_alembic_schema.py`，它会用离线 DDL 和 `Base.metadata` 对账。

---

## 📊 评测结果

自建评测集 **110 条**（基线直配 / 同义改写 / 跨语言 / 多主题干扰 / 反向否定，5 类各 22 条），知识库 **402 chunks**（合成 + 真实公开语料）。

### 检索质量（四组消融）

| 方案 | top-1 | top-3 | top-5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| BM25-only | 70.91% | 76.36% | 77.27% | 0.7371 | 0.7462 |
| 向量-only | 72.73% | 82.73% | 83.64% | 0.7780 | 0.7924 |
| BM25 + 向量 | 69.09% | 81.82% | 89.09% | 0.7632 | 0.7943 |
| **完整 + Reranker** | **74.55%** | **82.73%** | **84.55%** | **0.7889** | **0.8026** |

### 查询增强

LLM 查询改写使复杂查询 top-1 从 62.12% 提升到 71.21%（**+9.09pt**）。

### 生成质量（RAGAS，44 样本）

| 指标 | 数值 |
|---|---|
| faithfulness（忠实度） | 0.6924 |
| answer_relevancy（相关性） | 0.6156 |
| context_precision（上下文精确度） | 0.7853 |
| context_recall（上下文召回率） | 0.8409 |

### 检索性能（CPU 推理）

- Reranker OFF：P50 = 51.36ms；Reranker ON：P50 = 1486.59ms（Reranker 为瓶颈）
- 超时降级使 P99 长尾从 3.13s 压缩到 1.63s
- BM25 索引持久化：冷启动加载 25ms（vs 全量重建 838ms，提速 ~70×）

> 完整评测数据见 `backend/output/eval_result.md`、`ragas_result.md`、`benchmark.md`。

---

## 📄 License

[MIT](LICENSE)
