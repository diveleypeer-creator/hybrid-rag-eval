# Day 1 统一评测框架与冒烟基线结果

## 数据集概况（已下载到本地 `data/`，Git 已忽略）

| 数据集 | 文档数 (`corpus.jsonl`) | 全部 query 数 (`queries.jsonl`) | test qrels query 数 | test qrels 标注对数 | 相关度档位 | 平均文档字符数 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| SciFact | 5,183 | 1,109 | 300 | 339 | {1}（纯二值） | 1,499.4 |
| NFCorpus | 3,633 | 3,237 | 323 | 12,334 | {1, 2}（分级） | 1,590.8 |

> 注意：`queries.jsonl` 包含 train/dev/test 全部 query，评测 `test` 时只对 `qrels/test.tsv` 中出现的 query（SciFact 300 条 / NFCorpus 323 条）求平均，与 BEIR 官方一致。

## 统一评测指标口径（严格对齐 BEIR 官方 `pytrec_eval` / `trec_eval`）

- **相关判定**：`qrels` 中 `rel > 0` 记为相关文档。
- **排序清洗**：去除重复 docid（保留首次/最高排名）；默认 `ignore_identical_ids=True`（丢弃 `docid == qid`）；未在 qrels 标注的文档保留在排名中并按不相关（0 分）处理，不删除占位。
- **Recall@k**：前 k 个结果中 `rel > 0` 的文档数 / 该 query 全部 `rel > 0` 文档数。
- **MRR@10**：首个 `rel > 0` 文档排名的倒数（`1/rank`，前 10 未命中记 0），对测试 qrels 中全部 query 取平均。
- **nDCG@10**：默认 `gain="linear"`，即 `gain = rel`、折扣 `1 / log2(rank + 1)`（rank 从 1 开始），`DCG@10 = Σ gain / log2(rank+1)`，`IDCG@10` 为该 query 全部正相关文档按 rel 降序排列后的 DCG@10，`nDCG@10 = DCG@10 / IDCG@10`（IDCG=0 时记 0）。
  - 已核对 `trec_eval` 源码 `m_ndcg_cut.c` 与 BEIR `evaluation.py`：BEIR 官方 `NDCG@10` 使用的正是 `ndcg_cut`（**线性 gain = rel**），不是 `2^rel - 1`。脚本同时提供 `--gain exponential`（`2^rel - 1`）开关便于对比。
- **延迟口径**：用 `time.perf_counter()` 对每条 query 单独计时（预热 5 条 query 不计入延迟分布，全部 300/323 条测试 query 计入指标）；统计 `numpy.percentile` 的 P50/P95。当前内置 TF-IDF 的单查询延迟**包含 query 侧 TF-IDF 向量化 + 稀疏内积检索 + Top-K 排序**，离线语料库索引构建时间单独列出、不计入单查询延迟。

## 冒烟基线真实结果（CPU，`env-rag`，seed=42）

| 数据集 | 检索器 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | 离线建索引 (s) | 延迟 P50 (ms) | 延迟 P95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | Random（通路校验） | 0.0000 | 0.0000 | 0.0033 | 0.0000 | 0.0000 | 0.000 | 0.189 | 0.273 |
| SciFact | TF-IDF `(1,2)` sublinear | 0.6938 | 0.7630 | 0.8202 | 0.5843 | 0.6209 | 3.510 | 29.591 | 52.172 |
| NFCorpus | TF-IDF `(1,2)` sublinear（linear gain） | 0.1129 | 0.1448 | 0.1711 | 0.4843 | 0.2930 | 2.221 | 27.204 | 36.090 |
| NFCorpus | TF-IDF `(1,2)` sublinear（exp gain） | 0.1129 | 0.1448 | 0.1711 | 0.4843 | 0.2938 | 5.348 | 28.666 | 37.633 |

对应原始 JSON：`results/scifact_tfidf_eval.json`、`results/scifact_random_eval.json`、`results/nfcorpus_tfidf_eval.json`、`results/nfcorpus_tfidf_exp_eval.json`；检索结果落盘于 `results/runs/` 并已用 `--run_file` 重读复算验证一致。

## Day 1 观察与面试可讲点

1. **为什么 NFCorpus 的 Recall@10 只有 ~0.14 但 MRR@10 高达 ~0.48？** NFCorpus 每个测试 query 平均约有 `12334 / 323 ≈ 38.2` 条正相关标注，10 个名额最多只覆盖 `10/38`；而只要第一条相关文档排得靠前，MRR 就高。对比 SciFact 平均仅 ~1.13 条相关文档/查询，两个指标的张力截然不同。
2. **线性 vs 指数 gain 在分级标注集上才有明显差异**：SciFact 的 rel 全是 1，`2^1 - 1 = 1`，两种 gain 数学上完全等价；NFCorpus 有 rel=2 的强相关文档，换用 `2^rel - 1` 后 TF-IDF 的 nDCG@10 从 0.2930 变为 0.2938。
3. **单元测试**：`tests/test_metrics.py` 用手造 2 个 query（含重复 docid、未标注文档占位、`docid == qid` 碰撞、多档 rel）手算核对 Recall@5/10/20、MRR@10、nDCG@10（linear 与 exponential）及 P50/P95 分位数，全部通过。
