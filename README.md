# Agentic RAG 企业智能搜索与自动调研系统

基于 **多智能体 Agentic 编排 + 混合检索（BM25 + 向量 + Reranker）+ 引用溯源** 的企业级 RAG 平台。上传文档后即可自然语言问答，并自动生成带引用的结构化调研报告。

> **技术栈**：FastAPI · LangGraph · PostgreSQL + pgvector · Redis · BGE（本地 Embedding / Reranker）· DeepSeek LLM · 原生 JS 前端

---

## ✨ 核心特性

- **多智能体 Agentic RAG**：LangGraph 编排 `Planner → Retrieval → Critic → Synthesizer` 四智能体，Critic 判定信息充分性、不足自动补查，迭代上限防死循环。
- **混合检索 + 查询增强**：BM25 稀疏检索（自研 jieba 倒排索引）+ pgvector 稠密检索（HNSW），RRF 融合 + BGE-Reranker 精排；支持 LLM 查询改写 / HyDE。
- **可量化评测**：自建 110 条评测集 × 402 分片知识库，四组消融——完整管线 top-1 74.55%、MRR 0.7889、nDCG@5 0.8026；RAGAS 生成质量四指标。
- **工程化完备**：BM25 索引持久化（PG JSONB 快照，冷启动提速 ~70×）、Reranker 超时降级 + Top-K 截断、检索性能基准、92 个 pytest 用例全绿。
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
│   │   ├── api/                 # documents / search / report / dashboard / admin 路由
│   │   ├── services/
│   │   │   ├── agents/          # planner / retrieval / critic / synthesizer
│   │   │   ├── ingestion.py     # 解析 → 分片 → 向量化 → 入库
│   │   │   ├── retriever.py     # 混合检索 + Reranker（增量 BM25 索引）
│   │   │   ├── bm25_persistence.py  # BM25 索引 PG JSONB 快照
│   │   │   ├── query_enhance.py # 查询改写 + HyDE
│   │   │   ├── chunker.py       # 多策略智能分片
│   │   │   ├── embedding.py     # BGE 向量化
│   │   │   └── parser.py        # 文档解析
│   │   ├── models/              # ORM（document / chunk / query_log / report / bm25_index_state）
│   │   ├── schemas/             # Pydantic 模型
│   │   ├── graph.py             # LangGraph 编排图 + 执行函数
│   │   ├── config.py            # 配置（.env / 环境变量）
│   │   └── database.py          # 异步引擎 / 会话 / 建表建索引
│   ├── scripts/                 # 评测脚本（eval_data / eval_retrieval / eval_ragas / benchmark）
│   ├── static/                  # 前端 SPA
│   ├── tests/                   # pytest 单测（92 用例）
│   └── output/                  # 评测结果
├── scripts/                     # e2e 脚本、dev_server.bat、init-db.sql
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
