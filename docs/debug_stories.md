# Debug 与口径核对记录（持续积累，Day 9 精选 1–2 个面试故事）

> 原则：只记录真实发生、已核实根因的问题，按「现象 → 定位 → 根因 → 修复与验证」记录。

## 2026-12-30（Day 1）

### 1. BEIR `queries.jsonl` 条数 ≠ test 评测 query 数（数据加载口径坑）
- **现象**：读取 SciFact 时发现 `queries.jsonl` 有 1,109 条 query，而 `qrels/test.tsv` 只包含 300 个 query ID（NFCorpus 更是 3,237 vs 323）。
- **定位**：核对 BEIR 官方 `beir/retrieval/evaluation.py`，官方 `pytrec_eval.RelevanceEvaluator` 只对 qrels 里的 topic 计算分数并取平均。
- **根因**：`queries.jsonl` 打包了 train/dev/test 全部查询；若直接用全量 query 跑检索并除以 `len(queries)`，会把大量不属于当前 split 的查询当成 0 分计入，人为压低指标。
- **修复与验证**：`src/beir_data.py` 的 `load_beir_split()` 默认按 `qrels/{split}.tsv` 的 key 过滤测试 query，同时 `evaluate_run()` 固定对 `qrels` 中的全部 qid 求平均（即使某条 query 检索结果为空也计 0 分，分母不变），并补充单测验证缺失 query 的分母行为。

### 2. nDCG 的 gain 函数直觉误区（`2^rel - 1` vs `rel`）
- **现象**：常见教材/博客写 nDCG 用 `gain = 2^rel - 1`，但简报与官方库需对齐，不能想当然。
- **定位**：通过代理拉取 NIST `trec_eval` 官方源码 `m_ndcg_cut.c` 与 BEIR `evaluation.py` 核对：BEIR 调用的 `ndcg_cut.10` 在源码中是 `gain = res_rels.results_rel_list[i]`（**直接使用 rel 线性增益**），折扣为 `log2(i + 2)`（i 为 0-based 下标，即 rank 从 1 开始时 `log2(rank+1)`）。
- **根因**：trec_eval 另有参数化增益约定，BEIR 固定用 `ndcg_cut`，而 `ndcg_cut` 取原始 rel 作为 gain；当 rel 只有 0/1 时 `2^rel-1` 与 `rel` 恰好相等，掩盖了这个差别，到分级数据集（NFCorpus rel∈{1,2}）才会显现。
- **修复与验证**：默认 `--gain linear` 对齐 BEIR 官方，保留 `--gain exponential` 选项；在 NFCorpus 上实测同一组 TF-IDF 检索结果两种 gain 的 nDCG@10 分别为 0.2930 与 0.2938（Recall/MRR 不变，符合预期）。

### 3. 单测预期错误：`ignore_identical_ids` 过滤的是 ID 而非相关性
- **现象**：单测中 Q2 检索列表为 `["Q2", "B1", "B2", "A2", ...]`，关掉 `ignore_identical_ids` 后预期 MRR 变成 1.0，实测却是 0.375（Q2 的 MRR=0.25）。
- **定位**：检查 qrels，发现测试玩具例里 `qrels["Q2"] = {"A1": 1, "A2": 1}`，并不包含文档 `"Q2"`。
- **根因**：`ignore_identical_ids=False` 只是保留 ID 等于 qid 的文档，并不赋予它相关性；该非相关文档占据 rank 1，把真正相关的 `A2` 从 rank 3 挤到 rank 4，使 MRR 从 1/3 降到 1/4。
- **修复与验证**：修正测试预期，并额外构造 `qrels` 中确实包含自 ID 的正反两组用例验证过滤开关本身逻辑正确。
