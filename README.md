# hybrid-rag-eval

**一句话定位**：从本科 C++ Boost 倒排索引 + TF-IDF 站内搜索引擎出发，升级为基于标准 BEIR 基准（SciFact / NFCorpus）的「BM25 + Dense 混合召回 + Cross-Encoder 重排」检索系统，用统一的 Recall / MRR / nDCG 与 P50/P95 延迟指标做严格消融与 Embedding Scaling 实验。

> 当前状态：已完成 **Day 1**（BEIR 数据集下载与统一评测框架）。后续按计划推进 BM25、FAISS 稠密检索、RRF/加权融合与重排、消融、Scaling 及端到端生成。

## 环境搭建

- 目标环境：Conda `env-rag`（Python 3.10，CPU 版 PyTorch，`faiss-cpu`、`rank_bm25`）。
- 本机 WorkBuddy Bash 中请用解释器绝对路径调用，避免误用其他 Python：
  ```bash
  /d/Anaconda/envs/env-rag/python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
- 使用 HuggingFace 模型前建议显式指定镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 一键下载标准评测数据

数据默认解压到 `data/`（已在 `.gitignore` 忽略，不提交 Git）：

```bash
/d/Anaconda/envs/env-rag/python.exe scripts/download_data.py --datasets scifact nfcorpus
```

等价手动下载命令：
```bash
mkdir -p data
curl -L -o data/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
# 解压后得到 data/scifact/{corpus.jsonl, queries.jsonl, qrels/test.tsv}
```

## 统一评测框架（Day 1）

### 指标定义与口径（对齐 BEIR 官方 `pytrec_eval`）

- **评测范围**：仅统计 `qrels/{split}.tsv` 中出现的 query（SciFact test = 300 条；NFCorpus test = 323 条），对全部这些 query 取宏平均。`rel > 0` 视为相关。
- **Recall@5 / 10 / 20**：前 k 个结果中相关文档数 / 该 query 全部相关文档数。
- **MRR@10**：首个相关文档排名的倒数（`1/rank`，前 10 未命中为 0），取平均。
- **nDCG@10**：默认 `gain = rel`（线性增益，与 BEIR 官方 `ndcg_cut` 一致；`--gain exponential` 可切换 `2^rel - 1`），`DCG@10 = Σ_{rank=1..10} gain(rel_rank) / log2(rank + 1)`，除以理想排序的 `IDCG@10`。
- **排序清洗**：重复 docid 去重；默认丢弃 `docid == qid`（BEIR `ignore_identical_ids=True` 默认）；未标注文档留在排名中按 0 分处理。
- **延迟**：`time.perf_counter()` 逐条 query 计时（先预热 5 条），输出 P50 / P95 / mean（ms）。延迟口径（是否含 query 编码/向量化）在每个结果 JSON 的 `latency_scope` 字段中明确说明；离线建索引耗时单独报告。

### 运行评测与单元测试

```bash
# 1. 指标手算单元测试（Recall / MRR / nDCG / 分位数延迟）
/d/Anaconda/envs/env-rag/python.exe tests/test_metrics.py

# 2. 内置冒烟基线（TF-IDF 与 Random，跑完自动保存 run JSON 与指标 JSON）
/d/Anaconda/envs/env-rag/python.exe eval_retrieval.py --data_dir data/scifact --retriever tfidf
/d/Anaconda/envs/env-rag/python.exe eval_retrieval.py --data_dir data/scifact --retriever random

# 3. 评测任意已落盘的检索结果文件（支持 {qid: {docid: score}} 或 {qid: [docid, ...]}）
/d/Anaconda/envs/env-rag/python.exe eval_retrieval.py --data_dir data/scifact --run_file results/runs/scifact_tfidf_top100.json
```

### Day 1 基线结果速览（详细见 `results/day1_summary.md`）

| 数据集 | 检索器 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | P50 / P95 延迟 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | TF-IDF `(1,2)` | 0.6938 | 0.7630 | 0.8202 | 0.5843 | 0.6209 | 29.59 / 52.17 |
| SciFact | Random | 0.0000 | 0.0000 | 0.0033 | 0.0000 | 0.0000 | 0.19 / 0.27 |

## 目录结构

- `src/`：数据加载（`beir_data.py`）、指标与延迟统计（`metrics.py`）、Day 1 冒烟基线（`smoke_retrievers.py`）
- `scripts/download_data.py`：BEIR 数据集一键下载脚本
- `eval_retrieval.py`：统一评测 CLI（指标 + P50/P95 延迟 + run 落盘与重读评测）
- `tests/test_metrics.py`：手算指标单元测试
- `results/`、`figures/`、`docs/`：实验结果表、图、Debug 故事与文档
- `PROGRESS.md`：跨会话进度追踪
