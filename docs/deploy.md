# 部署与运维

## 1. Docker Compose

完整栈包含应用、PostgreSQL/pgvector、Redis、Prometheus 和 Alertmanager：

```bash
cp .env.example .env
# 编辑 .env：至少配置 OPENAI_API_KEY；生产环境同时配置 JWT_SECRET、ADMIN_PASSWORD
docker compose up -d --build
```

服务地址：

| 服务 | 地址 | 说明 |
|---|---|---|
| RAG 应用 | <http://localhost:8000> | FastAPI + 静态前端 |
| 健康检查 | <http://localhost:8000/api/health> | 进程存活，不等价于数据库可用 |
| 就绪检查 | <http://localhost:8000/api/ready> | 执行 `SELECT 1`，供 Docker healthcheck |
| Prometheus 指标 | <http://localhost:8000/metrics> | 配置 `METRICS_TOKEN` 时需 `X-Metrics-Token` |
| Prometheus UI | <http://localhost:9090> | 指标查询与告警规则状态 |
| Alertmanager | <http://localhost:9093> | 告警分组与静默；生产需配置实际 receiver |

常用命令：

```bash
docker compose ps
docker compose logs -f app
docker compose logs -f postgres
docker compose down
```

首次启动会下载约 2.3GB 的 BGE 模型。模型缓存和上传文件分别保存在
`hf_cache`、`uploads` 命名卷中，重建容器不会丢失。

## 2. 本地开发

```bash
docker compose up -d postgres redis
cd backend
python -m uvicorn app:app --port 8000
```

若本机无法直连 HuggingFace：

```bash
export HF_ENDPOINT=https://hf-mirror.com
# 模型已缓存后可离线启动
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

## 3. 关键环境变量

| 变量 | 说明 |
|---|---|
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `LLM_MODEL` | 主生成模型 |
| `LLM_INPUT_PRICE_CNY_PER_MILLION` / `LLM_OUTPUT_PRICE_CNY_PER_MILLION` | 成本估算单价，人民币/百万 token |
| `DATABASE_URL` / `SYNC_DATABASE_URL` | PostgreSQL 异步/同步连接串 |
| `REDIS_URL` | 预留缓存与多实例限流；当前关键路径不依赖 Redis |
| `EMBEDDING_MODEL` / `EMBEDDING_DEVICE` | BGE 向量模型 |
| `RERANKER_ENABLED` / `RERANK_TIMEOUT` | 精排开关与硬超时 |
| `AUTH_ENABLED` | `true` 时业务 API 和 MCP 都需要 Bearer Token |
| `JWT_SECRET` / `ADMIN_PASSWORD` | 生产必须覆盖，占位值会触发启动拒绝 |
| `ALLOWED_EXTENSIONS` | 默认 `.pdf,.docx,.md,.markdown,.txt,.html,.htm` |
| `MAX_INGESTION_ATTEMPTS` | 入库任务最大尝试次数，默认 3 |
| `LOG_FORMAT` | `json` 或 `text` |
| `METRICS_TOKEN` | 非空时保护 `/metrics` |

## 4. 异步入库

上传接口返回 `202` 和 `job_id`。后台任务在独立数据库会话中执行，失败按指数退避重试；
可通过 `GET /api/documents/jobs/{job_id}` 查询状态。文档替换使用：

```bash
curl -X POST http://localhost:8000/api/documents/123/replace \
  -H "Authorization: Bearer <token>" \
  -F "file=@new-version.pdf"
```

上传前会计算 SHA-256，同租户、同所有者、同内容的文档会复用已有记录。
进程异常重启后，管理员可调用 `POST /api/admin/ingestion_jobs/recover` 重新入队
`queued/running` 且未达到重试上限的任务。

## 5. 监控与告警

Prometheus 规则位于 `monitoring/alerts.yml`，当前覆盖：

- API 5xx 比例；
- API P95 延迟；
- 文档入库失败；
- LLM 估算成本突增。

默认 Alertmanager receiver 为空，只展示告警状态。上线前请在
`monitoring/alertmanager.yml` 中配置企业微信、Slack、PagerDuty 或邮件 webhook。

## 6. 验收与评测

```bash
cd backend
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest tests/ -q

# 检索与生成质量
python scripts/eval_retrieval.py --reranker both
python scripts/eval_ragas.py
python scripts/eval_end_to_end.py --dataset-only
python scripts/eval_end_to_end.py --limit 66

# 切分策略对比
python scripts/eval_chunking.py

# 迁移一致性（离线，不需要数据库）
python scripts/verify_alembic_schema.py
```
