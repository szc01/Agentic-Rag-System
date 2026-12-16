# 端到端问答评测

- 样本数：66 条（22 个事实 × 直配/同义/否定）
- 链路：Agentic 编排 + 混合检索 + 引用强校验
- Reranker：enabled=True，top_k=30，timeout=1.5s
- 正确率：LLM Judge 对照标准答案；引用指标按期望证据人工标注计算

| 指标 | 数值 |
|---|---|
| answer_correctness | 90.91% |
| retrieval_hit_rate | 96.97% |
| citation_precision | 18.78% |
| citation_recall | 89.39% |
| citation_valid_rate | 90.91% |
| latency_mean | 7901 ms |
| latency_p50 | 4844 ms |
| latency_p95 | 19877 ms |
| avg_prompt_tokens | 3187.4 |
| avg_completion_tokens | 689.4 |
| avg_cost_cny | 0.011890 |
| total_cost_cny | 0.784752 |

> 成本按 `LLM_INPUT_PRICE_CNY_PER_MILLION` / `LLM_OUTPUT_PRICE_CNY_PER_MILLION` 计算，只包含系统 LLM 调用，不含 Judge。
