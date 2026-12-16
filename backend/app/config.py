"""应用配置管理 - 从 .env / 环境变量加载
.env 文件查找顺序（找到第一个就停）：
  1. backend/.env（与 app/ 同级，开发期常用）
  2. 项目根目录的 .env（容器/Docker 部署常用）
"""
import sys
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal, Optional
from functools import lru_cache


# 项目根目录 = 当前文件 (app/config.py) 的上两级
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]


def _find_env_file() -> Optional[str]:
    """依次查找 backend/.env 和 项目根/.env，返回第一个存在的路径"""
    candidates = [
        BACKEND_DIR / ".env",
        PROJECT_ROOT / ".env",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


class Settings(BaseSettings):
    """全局配置（全部从环境变量读取）"""

    # === LLM ===
    openai_api_key: str = "sk-placeholder-set-in-env-file"
    openai_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4096
    # 成本估算单价（人民币 / 百万 token）。模型价格变化时用环境变量覆盖。
    llm_input_price_cny_per_million: float = 2.0
    llm_output_price_cny_per_million: float = 8.0
    # F32：单次请求 LLM 成本预算（按 usage.py 的估算口径累计）。
    # 每次 guarded_ainvoke / guarded_astream 真正调用 LLM 前检查当前请求累计成本，
    # 达到或超过上限立即抛 LLMCostLimitError，不再发出底层调用。
    llm_cost_limit_enabled: bool = True
    llm_max_request_cost_cny: float = 1.0

    # === LLM 韧性（F09：超时 / 有限重试 / 进程内熔断）===
    # 单位：秒。planner 与 critic 用默认超时；synthesizer 生成长文给更长，
    # enhancer（改写 / HyDE）只是短文本，给更短，避免拖住检索主链路。
    llm_timeout_seconds: float = 30.0
    llm_synthesizer_timeout_seconds: float = 60.0
    llm_enhancer_timeout_seconds: float = 15.0
    llm_max_retries: int = 2                     # 单次调用内的 SDK 重试次数（有限重试）
    llm_circuit_failure_threshold: int = 5       # 连续失败多少次后打开熔断器
    llm_circuit_cooldown_seconds: float = 30.0   # 熔断冷却时长（秒），期满后放行一次探测

    # === Judge 模型 ===
    judge_model: str = "gpt-4o-mini"
    judge_base_url: str = "https://api.openai.com/v1"
    judge_api_key: Optional[str] = None

    # === 数据库（占位符仅供骨架启动验证，连库时会报错是预期的）===
    database_url: str = "postgresql+asyncpg://rag_user:rag_pass@localhost:5432/rag_db"
    sync_database_url: str = "postgresql://rag_user:rag_pass@localhost:5432/rag_db"
    # SQL 回显：开发期可置 true 打印每条 SQL；生产必须 false（每条查询都进日志既慢又吵）
    db_echo: bool = False

    # === Redis（预留缓存 / 多实例限流；当前关键路径不依赖）===
    redis_url: str = "redis://localhost:6379/0"

    # === Embedding ===
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    embedding_device: str = "cpu"
    embedding_dimension: int = 1024
    # BGE 系列要求「查询侧」加指令前缀（文档侧不加）；换非 BGE 模型时置空。
    embedding_query_prefix: str = "为这个句子生成表示以用于检索相关文章："

    # Reranker
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_enabled: bool = True  # 检索对比实验需要能一键关闭

    # Reranker 性能与降级（Day 9 Task 5）
    rerank_timeout: float = 1.5            # Reranker predict 的硬超时（秒），超出后降级到 RRF 粗排
    rerank_top_k: int = 30                  # 送入 Reranker 的最大候选数（防止候选过多拖慢精排）
    rerank_fallback_on_timeout: bool = True # 超时是否自动降级（False 则抛错中断检索）
    rerank_batch_size: int = 8              # CPU 上控制精排峰值内存

    # === 查询增强（默认关，不影响既有行为）===
    query_rewrite_enabled: bool = False  # LLM 查询改写（多查询召回合并）
    hyde_enabled: bool = False  # HyDE 假设文档向量

    # === 查询向量缓存（F24）===
    # 只缓存 EmbeddingService.embed_query（单条查询）的结果；embed_texts（文档入库）
    # 不缓存。key 含 model + query_prefix + query 的 SHA-256，换模型/改前缀不会串缓存。
    # Redis 不可用时自动回退本地模型：首次失败后冷却 30 秒（常量见
    # services/embedding_cache.py），不会阻塞检索、也不会拖慢无 Redis 的测试。
    embedding_cache_enabled: bool = True
    embedding_cache_ttl_seconds: int = 3600

    # === 检索多样性（F25）===
    # 同一文档的多个片段容易占满 top-k：先按 chunk_id 去重，再做单文档配额与 MMR。
    # mmr_lambda 钳制到 [0, 1]：1 = 纯相关性，0 = 纯多样性；
    # max_chunks_per_document <= 0 表示不限制（仍会去重）。
    # 关闭 mmr 且配额 <= 0 时退化为旧顺序（仅保留 chunk_id 去重）。
    mmr_enabled: bool = True
    mmr_lambda: float = 0.7
    max_chunks_per_document: int = 2

    # === JWT（开发期占位符，生产前必须改）===
    jwt_secret: str = "dev-placeholder-secret-change-before-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440

    # === 鉴权开关与默认管理员（安全：默认关闭便于本地演示；开启后业务 API 需 Bearer Token）===
    auth_enabled: bool = False  # True 后只有 /api/health、/api/auth/login 免鉴权，其余（含 /mcp/）都要 Token
    admin_username: str = "admin"
    admin_password: str = "admin123"  # 开发默认值，生产环境必须通过环境变量覆盖
    # 默认管理员的角色（仅影响种子账号与 ADMIN_ROLE 显式配置，不会自动降级既有账号）：
    #   superadmin —— 平台级：可调 bm25_status / bm25_rebuild，可跨租户恢复入库任务
    #   admin      —— 租户级：只能操作自己租户的数据；运维接口一律 403
    # 普通用户角色仍是 analyst。
    admin_role: Literal["admin", "superadmin"] = "superadmin"

    # bcrypt 代价因子：12 ≈ 单次 0.2s（本机 2026-09-22 实测，20 次采样 min 195ms /
    # max 214ms；4 个进程抢 CPU 时约 252ms），仅登录/改密/种子时执行。
    # ⚠️ 更正：此前注释与文档写的是「≈0.9s」，那是一次高负载下的单点测量，现无法复现；
    #    以本注释为准（负载敏感，量级 0.2s 而非 0.9s）。
    # 测试里调低到 4（≈0.8ms）可把整套用例压到秒级（见 tests/conftest.py）。
    bcrypt_rounds: int = 12

    # 登录失败限流：两个维度都要拦（同 IP+用户名 防单账号爆破；同 IP 防跨账号密码喷洒）
    login_max_failures: int = 5          # 同 IP+用户名 在窗口内允许的失败次数
    login_max_ip_failures: int = 20      # 同 IP 在窗口内允许的失败次数（覆盖喷洒）
    login_window_seconds: float = 60.0
    login_max_tracked_keys: int = 10000  # 计数器容量上限（超出按 LRU 淘汰，防内存被打满）

    # === 请求限流与每用户配额（F32）===
    # 短窗口滑动限流（REST 搜索/流式、报告生成、MCP 各工具）与每用户 LLM 请求配额。
    # 鉴权开启时按「租户 + 用户」隔离；开发模式/匿名按 IP 回退；MCP stdio 用明确键。
    # Redis 后端默认关闭（无 Redis 环境零依赖）；设 RATE_LIMIT_REDIS_ENABLED=true 后
    # 复用 REDIS_URL 共享多实例计数，连接/读写失败自动回退内存并只告警一次。
    rate_limit_enabled: bool = True
    rate_limit_window_seconds: float = 60.0
    rate_limit_max_tracked_keys: int = 10000
    rate_limit_redis_enabled: bool = False
    search_rate_limit_max_requests: int = 60      # GET /api/search 每用户短窗口上限
    search_chat_rate_limit_max_requests: int = 60  # POST /api/search/chat
    search_stream_rate_limit_max_requests: int = 30  # POST /api/search/chat/stream
    report_generate_rate_limit_max_requests: int = 20  # POST /api/reports/generate
    mcp_tool_rate_limit_max_requests: int = 60     # MCP 每个工具每用户上限
    llm_request_quota_max_requests: int = 100      # 每用户 LLM 请求配额（默认小时窗口）
    llm_request_quota_window_seconds: float = 3600.0

    # === MCP Server（工具集成标准接口）===
    mcp_enabled: bool = True  # 是否把 MCP Server 挂载到 /mcp（Streamable HTTP）
    mcp_name: str = "agentic-rag-mcp"
    mcp_version: str = "1.0.0"
    # MCP Streamable HTTP 的 DNS rebinding 防护白名单（逗号分隔）。
    # mcp SDK 在 host 为本机时自动开启防护，但它内置的 allowed_hosts 是
    # ["127.0.0.1:*", "localhost:*", "[::1]:*"] —— 注意**模式必须带端口**，
    # 所以 Host 为 "127.0.0.1"（无端口）同样会被 421 拒绝。
    # 更关键：SDK 的默认白名单只认本机，部署到真实域名后 /mcp 会对所有请求
    # 返回 421 Misdirected Request（且发生在鉴权之前，表现为"端点彻底不可用"）。
    # 因此这里显式接管白名单，部署时把域名加进去即可。
    mcp_allowed_hosts: str = "127.0.0.1:*,localhost:*,[::1]:*"
    mcp_allowed_origins: str = "http://127.0.0.1:*,http://localhost:*,http://[::1]:*"

    # === 服务 ===
    host: str = "0.0.0.0"
    port: int = 8000

    # === LangGraph Checkpointer ===
    # 当前只使用进程内 InMemorySaver（重启/多 worker 会丢会话），不再提供
    # CHECKPOINT_POSTGRES_URI 配置项，避免被误认为已支持跨进程持久化。

    # === 文件上传 ===
    upload_dir: str = "./uploads"
    max_upload_size_mb: int = 50
    allowed_extensions: str = ".pdf,.docx,.md,.markdown,.txt,.html,.htm"
    max_ingestion_attempts: int = 3
    ingestion_retry_base_seconds: float = 1.0
    # F32：入库重试指数退避抖动比例 r（钳制到 [0, 1]）：
    # delay = base * 2^(attempts-1) * uniform(1-r, 1+r)；r=0 恢复固定退避。
    ingestion_retry_jitter_ratio: float = 0.2

    # === 解析边界（F23）===
    # 上传体积上限拦不住「页数很多 / 解压后极大」的文档，这里在解析开始前拦：
    #   · PDF：pdfplumber.open 之后、逐页提取之前检查页数；
    #   · DOCX：zipfile 读条目声明的 file_size 总和，在 python-docx 之前检查
    #     （DOCX 是 ZIP，重复零字节可做出高压缩比炸弹）。
    # 超过上限抛 DocumentLimitError（DocumentParseError 子类），job 不重试。
    max_pdf_pages: int = 500
    max_docx_uncompressed_mb: int = 200

    # === 多轮历史（checkpointer 与显式 history 共用的上限）===
    history_max_messages: int = 8          # 最多保留多少条 user/assistant 消息
    history_max_chars_per_message: int = 2000
    history_max_total_chars: int = 8000

    # === 检索上下文预算（F10：去重后的条数与字符上限）===
    # 三个值都在**调用时**读取，测试可 monkeypatch settings 验证生效。
    agentic_max_chunks: int = 20            # state.retrieved_chunks 最多保留多少条
    agentic_max_context_chars: int = 12000  # 累计 len(content) 的字符预算
    critic_max_chunks: int = 20             # Critic 摘要里最多展示多少条

    # === 证据不足门限（F21）===
    # 检索返回了片段但相关度极低时直接拒答、不调用 LLM。final_score 是 RRF
    # 归一化分（top 结果天然接近 1.0），不能当绝对阈值，因此只用两类绝对信号：
    #   · rerank 优先：任一条 > 0 说明精排真的跑过（超时降级会统一置 0），
    #     用 max(rerank) 对比 evidence_min_rerank_score；
    #   · 否则用 max(vector) 对比 evidence_min_vector_score（1 - 余弦距离）；
    #   · 两类都没有（只有 final/bm25 的评测/内部构造数据）时只保留「零结果」门限。
    # 初值依据：CPU 版 bge-reranker-base 对无关文本打分通常 < 0.05，0.10 只挡
    # 完全无关的片段；vector 0.30 取在中文 BGE 相似度的「不相关噪声上限」附近
    # （语义相近通常 > 0.5，完全无关约 0.2-0.35），避免误杀同义改写。
    # 关闭开关只关分数门限，零结果仍一律拒答。
    evidence_gate_enabled: bool = True
    evidence_min_rerank_score: float = 0.10
    evidence_min_vector_score: float = 0.30

    # === 后台任务恢复（F15）===
    # 启动时（lifespan）收敛进程被杀后卡住的 queued/running 入库任务与
    # generating 报告。默认开；本地跑测试/多实例试验可关掉。
    startup_recovery_enabled: bool = True

    # === 日志 / 监控 ===
    log_level: str = "INFO"
    log_format: str = "json"  # json / text
    metrics_enabled: bool = True
    metrics_token: str = ""

    # === 报告 PDF 导出（Chrome headless 渲染，不用 weasyprint）===
    # 留空 = 启动导出时自动探测系统 Chrome/Chromium/Edge（见 report._resolve_chrome_path）。
    # 显式配置时必须是真实存在的可执行文件，不做静默降级。
    chrome_path: str = ""

    model_config = SettingsConfigDict(
        # 动态选择 .env 路径：backend/ 下找 → 根目录找
        env_file=_find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()


# 启动时打印实际使用的 .env 路径（方便排查）。
# 走 stderr：stdio 模式的 MCP Server（python -m app.mcp_server）里 stdout 是
# JSON-RPC 通道，非 JSON 行混入会造成协议违规
_env_used = _find_env_file()
if _env_used:
    print(f"[config] 加载环境变量: {_env_used}", file=sys.stderr)
else:
    print("[config] ⚠️ 未找到 .env 文件，将使用系统环境变量或默认值", file=sys.stderr)
