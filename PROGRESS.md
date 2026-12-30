# 项目 B（混合检索 RAG + Scaling，11 天）— 进度追踪表

> 本文件由「项目 B 专属对话窗口」维护，用于跨会话恢复进度，防止与其他项目串号。
> 专属简报路径：`C:\Users\lenovo\Desktop\复试准备安排\brief_project_B_hybrid_rag.md`

## 当前状态
- **当前进度**：Day 1 已完成（2026-12-30）；下一步 Day 2（BM25 稀疏检索基线与 k1/b 调参、与 TF-IDF 对比）。
- **本地仓库路径**：`C:\Users\lenovo\WorkBuddy\2026-12-30-17-09-48\hybrid-rag-eval`
- **Conda 环境**：`env-rag`（Python 3.10，CPU 版 PyTorch，解释器 `D:\Anaconda\envs\env-rag\python.exe`）

## 已完成记录
- [x] Day 0：创建独立 Conda 环境、安装 FAISS/BM25/BGE 相关依赖并通过 `pip check` 与冒烟测试；初始化本地 Git 仓库并关联 GitHub 远程，完成初始提交推送；建立专属简报与本进度文件。
- [x] Day 1（2026-12-30）：
  - 下载并解压 BEIR `SciFact`（5,183 docs；test qrels 300 query / 339 对）与 `NFCorpus`（3,633 docs；test qrels 323 query / 12,334 对，rel∈{1,2}）到 `data/`（已 gitignore），提供一键脚本 `scripts/download_data.py`。
  - 新建统一评测模块 `src/beir_data.py`、`src/metrics.py`、冒烟基线 `src/smoke_retrievers.py` 与 CLI `eval_retrieval.py`（支持内置 tfidf/random 与 `--run_file` 外部 run 评测）。
  - 指标口径核对官方源码并写进 `README.md`：Recall@5/10/20（rel>0）、MRR@10、nDCG@10 默认 `gain=rel`（对齐 BEIR 官方 `ndcg_cut`，另支持 `--gain exponential`）、仅对 qrels 中的测试 query 求平均、默认过滤 `docid == qid`；延迟用 `perf_counter()` 逐 query 计时（预热 5 条），输出 P50/P95。
  - `tests/test_metrics.py` 手算单元测试 5 项全部通过；`pip check` 零冲突；未改动环境依赖版本。
  - 产出文件：`results/day1_summary.md`、`results/scifact_*_eval.json`、`results/nfcorpus_*_eval.json`、`results/runs/*.json`、`docs/debug_stories.md`（3 条 Day 1 真实口径核对记录）、`README.md`。

## 核心指标摘要（Day 1，CPU 实测）
- SciFact TF-IDF `(1,2)`：Recall@5=0.6938, Recall@10=0.7630, Recall@20=0.8202, MRR@10=0.5843, nDCG@10=0.6209；P50=29.59ms, P95=52.17ms（含 query TF-IDF 向量化与稀疏检索；离线建索引 3.51s）。
- SciFact Random：Recall@10=0.0000, nDCG@10=0.0000（通路 sanity check 正常）。
- NFCorpus TF-IDF：Recall@10=0.1448, MRR@10=0.4843, nDCG@10=0.2930（linear gain）/ 0.2938（exp gain）；P50=27.20ms, P95=36.09ms。

## 逐日任务看板
- **下一步（Day 2）**：实现 `bm25_baseline.py`（`rank_bm25.BM25Okapi`），分词统一、索引缓存复用，对比 `k1`/`b` 调参，输出 BM25 基线指标并与原 C++ TF-IDF 做差异总结（词频饱和 + 文档长度归一化）。建议顺带与 Day 1 TF-IDF 基线做同口径对比表。
