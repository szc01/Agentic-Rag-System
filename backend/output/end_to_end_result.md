# 端到端问答评测

- 样本数：66 条（22 个事实 × 直配/同义/否定）
- 链路：Agentic 编排 + 混合检索 + 引用强校验
- Reranker：enabled=False，top_k=30，timeout=1.5s
- 正确率：LLM Judge 对照标准答案；引用指标按期望证据人工标注计算

| 指标 | 数值 |
|---|---|
| answer_correctness | 100.00% |
| retrieval_hit_rate | 100.00% |
| citation_precision | 33.43% |
| citation_recall | 100.00% |
| citation_valid_rate | 100.00% |
| latency_mean | 6603 ms |
| latency_p50 | 5351 ms |
| latency_p95 | 14879 ms |
| avg_prompt_tokens | 4865.7 |
| avg_completion_tokens | 859.1 |
| avg_cost_cny | 0.016604 |
| total_cost_cny | 1.095862 |

> 成本按 `LLM_INPUT_PRICE_CNY_PER_MILLION` / `LLM_OUTPUT_PRICE_CNY_PER_MILLION` 计算，只包含系统 LLM 调用，不含 Judge。
