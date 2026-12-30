"""Unified IR metrics aligned with BEIR official (pytrec_eval / trec_eval) definitions.

Definitions (per query, averaged over all queries present in `qrels`):
- Relevant document: qrels[qid][did] > 0.
- Ranking cleaning: drop duplicate docids (keep first/highest rank); optionally drop
  docid == qid (BEIR `ignore_identical_ids=True` default). Unjudged docs stay in the
  ranking and contribute 0 relevance.
- Recall@k = (# relevant in top-k) / (# relevant in qrels).
- MRR@k    = 1 / rank of first relevant document if rank <= k else 0.
- nDCG@k   = DCG@k / IDCG@k, where DCG@k = sum_{rank=1..k} gain(rel_rank) / log2(rank + 1).
             gain(rel) = rel by default (`gain="linear"`, exact BEIR `ndcg_cut` behavior),
             or 2**rel - 1 when `gain="exponential"`.
             If IDCG@k == 0, nDCG@k = 0.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

RunLike = Mapping[str, Sequence[str] | Mapping[str, float]]
QrelsLike = Mapping[str, Mapping[str, int]]


def _gain(rel: int, mode: str) -> float:
    if mode == "linear":
        return float(rel)
    if mode == "exponential":
        return float(2**rel - 1)
    raise ValueError(f"Unknown gain mode: {mode}")


def clean_ranking(
    items: Sequence[str] | Mapping[str, float],
    qid: str,
    ignore_identical_ids: bool = True,
) -> List[str]:
    """Normalize a run entry into an ordered, deduplicated list of docids."""
    if isinstance(items, Mapping):
        # Deterministic sort: score desc, then docid asc for ties.
        ordered = [did for did, _ in sorted(items.items(), key=lambda kv: (-kv[1], str(kv[0])))]
    else:
        ordered = list(items)

    seen = set()
    cleaned: List[str] = []
    for did in ordered:
        did = str(did)
        if did in seen:
            continue
        if ignore_identical_ids and did == qid:
            continue
        seen.add(did)
        cleaned.append(did)
    return cleaned


def recall_at_k(ranked_dids: Sequence[str], rel_map: Mapping[str, int], k: int) -> float:
    n_rel = sum(1 for rel in rel_map.values() if rel > 0)
    if n_rel == 0:
        return 0.0
    hits = sum(1 for did in ranked_dids[:k] if rel_map.get(did, 0) > 0)
    return hits / n_rel


def mrr_at_k(ranked_dids: Sequence[str], rel_map: Mapping[str, int], k: int) -> float:
    for rank, did in enumerate(ranked_dids[:k], start=1):
        if rel_map.get(did, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked_dids: Sequence[str], rel_map: Mapping[str, int], k: int, gain: str = "linear"
) -> float:
    dcg = 0.0
    for rank, did in enumerate(ranked_dids[:k], start=1):
        rel = rel_map.get(did, 0)
        if rel > 0:
            dcg += _gain(rel, gain) / math.log2(rank + 1)

    ideal_rels = sorted((rel for rel in rel_map.values() if rel > 0), reverse=True)
    idcg = sum(_gain(rel, gain) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels[:k], start=1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_run(
    qrels: QrelsLike,
    run: RunLike,
    recall_ks: Iterable[int] = (5, 10, 20),
    mrr_k: int = 10,
    ndcg_k: int = 10,
    gain: str = "linear",
    ignore_identical_ids: bool = True,
) -> Dict[str, float]:
    """Compute macro-averaged metrics over all qids in `qrels` (BEIR official口径)."""
    recall_ks = sorted(set(int(k) for k in recall_ks))
    sums: Dict[str, float] = {}
    for k in recall_ks:
        sums[f"Recall@{k}"] = 0.0
    sums[f"MRR@{mrr_k}"] = 0.0
    sums[f"nDCG@{ndcg_k}"] = 0.0

    qids = list(qrels.keys())
    for qid in qids:
        rel_map = qrels[qid]
        ranked = clean_ranking(run.get(qid, []), qid, ignore_identical_ids=ignore_identical_ids)
        for k in recall_ks:
            sums[f"Recall@{k}"] += recall_at_k(ranked, rel_map, k)
        sums[f"MRR@{mrr_k}"] += mrr_at_k(ranked, rel_map, mrr_k)
        sums[f"nDCG@{ndcg_k}"] += ndcg_at_k(ranked, rel_map, ndcg_k, gain=gain)

    n = len(qids)
    if n == 0:
        raise ValueError("qrels is empty; nothing to evaluate.")
    return {k: v / n for k, v in sums.items()}


def latency_summary(latencies_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("latencies_ms is empty.")
    p50, p95 = np.percentile(arr, [50, 95])
    return {
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
    }
