# 检索性能基准

- 采样查询：30 条（来自 110 条评测集等距抽样），top-5 检索
- 环境：CPU 推理（BGE-large-zh-v1.5 + bge-reranker-base），PostgreSQL + pgvector

## 单次检索端到端延迟

| 配置 | P50 | P95 | P99 | 均值 |
|---|---|---|---|---|
| Reranker OFF | 82.90ms | 123.43ms | 126.94ms | 86.74ms |
| Reranker ON | 1623.69ms | 1663.98ms | 1665.50ms | 1623.99ms |

## 分阶段耗时（均值，Reranker OFF）

| 阶段 | 耗时 | 占比 |
|---|---|---|
| BM25 稀疏检索 | 0.30ms | 0.6% |
| 向量检索（pgvector） | 48.73ms | 92.2% |
| RRF 融合 | 0.02ms | 0.0% |
| chunk 回填 | 3.80ms | 7.2% |
| Reranker | 0.00ms | 0.0% |

## Reranker 开 / 关延迟对比

| 配置 | 端到端均值 | Reranker 阶段均值 |
|---|---|---|
| Reranker OFF | 86.74ms | 0.00ms |
| Reranker ON | 1623.99ms | 2825.43ms |

## 并发吞吐（完整管线，Reranker ON）

| 并发度 | 吞吐 |
|---|---|
| 1 | 0.52 queries/s |
| 4 | 1.91 queries/s |
| 8 | 2.93 queries/s |

## BM25 索引维护耗时（全量重建 vs 增量更新）

- 基准语料：616 chunks；增量批次：49 chunks（一个合成文档）

| 操作 | 耗时（当前 616 chunks） | 估算（1 万 chunks） |
|---|---|---|
| 全量重建 | 206.35 ms | 3349.76 ms |
| 增量新增（49 chunks） | 15.16 ms | 15.16 ms |
| 增量删除（49 chunks） | 0.61 ms | ~0.61 ms |

> 增量更新耗时与「新增/删除的 chunk 数量」相关、与语料总量无关，故 1 万 chunks 下增量新增仍约数毫秒级，远优于全量重建（线性增长）。

> 结论：单次检索端到端约 1623.99ms，瓶颈在 Reranker（CrossEncoder 逐对精排）；关闭 Reranker 后延迟显著下降。
