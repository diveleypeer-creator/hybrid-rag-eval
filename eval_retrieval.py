"""Unified BEIR retrieval evaluation entry point (Day 1).

Metrics: Recall@5/10/20, MRR@10, nDCG@10 (aligned with BEIR official pytrec_eval ndcg_cut).
Latency: per-query timing with time.perf_counter() -> P50 / P95 / mean (ms).

Two usage modes:
1) Built-in retriever (Day-1 smoke baselines: tfidf / random):
   python eval_retrieval.py --data_dir data/scifact --retriever tfidf

2) Evaluate a saved run file (used by BM25 / FAISS / Hybrid later, or external runs):
   python eval_retrieval.py --data_dir data/scifact --run_file results/runs/xxx.json

Run JSON format supported:
   { "<qid>": {"<docid>": score, ...} }  OR  { "<qid>": ["<docid>", ...] }
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

from src.beir_data import load_beir_split
from src.metrics import evaluate_run, latency_summary
from src.smoke_retrievers import RandomRetriever, TfidfRetriever


def normalize_loaded_run(raw: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Convert supported run JSON shapes into {qid: {docid: score}}."""
    run: Dict[str, Dict[str, float]] = {}
    for qid, val in raw.items():
        if isinstance(val, dict):
            run[qid] = {str(d): float(s) for d, s in val.items()}
        elif isinstance(val, list):
            scores: Dict[str, float] = {}
            for idx, item in enumerate(val):
                did = item[0] if isinstance(item, (list, tuple)) else item
                score = float(item[1]) if isinstance(item, (list, tuple)) and len(item) > 1 else float(len(val) - idx)
                scores.setdefault(str(did), score)
            run[qid] = scores
        else:
            raise ValueError(f"Unsupported run entry type for qid={qid}: {type(val)}")
    return run


def run_builtin_retriever(
    name: str,
    corpus: Dict[str, Dict[str, str]],
    queries: Dict[str, str],
    top_k: int,
    seed: int = 42,
    warmup: int = 5,
) -> tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    if name == "tfidf":
        retriever = TfidfRetriever(corpus)
    elif name == "random":
        retriever = RandomRetriever(corpus, seed=seed)
    else:
        raise ValueError(f"Unknown built-in retriever: {name}")

    # Warm up on a few queries so one-time lazy initialization doesn't skew P50/P95.
    query_items = list(queries.items())
    for _, q_text in query_items[:warmup]:
        retriever.search_one(q_text, top_k)

    run: Dict[str, Dict[str, float]] = {}
    latencies_ms = []
    for qid, q_text in query_items:
        t0 = time.perf_counter()
        hits = retriever.search_one(q_text, top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        # Preserve explicit ordering in saved JSON by descending score.
        run[qid] = dict(sorted(hits.items(), key=lambda kv: -kv[1]))

    timing_info = {
        "offline_index_build_s": round(float(getattr(retriever, "build_time_s", 0.0)), 4),
        "latency_scope": "per-query end-to-end retrieval (query transform + index search); offline index build excluded",
        "warmup_queries_excluded_from_latency": min(warmup, len(query_items)),
        "query_latency_ms": latency_summary(latencies_ms),
    }
    return run, timing_info


def format_metrics_md(metrics: Dict[str, float]) -> str:
    lines = ["| Metric | Value |", "| :--- | ---: |"]
    for k, v in metrics.items():
        lines.append(f"| {k} | {v:.4f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified BEIR retrieval evaluator.")
    parser.add_argument("--data_dir", type=str, default="data/scifact", help="BEIR dataset directory")
    parser.add_argument("--split", type=str, default="test", help="qrels split (test / dev / train)")
    parser.add_argument("--retriever", type=str, default=None, help="Built-in retriever: tfidf or random")
    parser.add_argument("--run_file", type=str, default=None, help="Path to saved retrieval run JSON")
    parser.add_argument("--save_run", type=str, default=None, help="Where to save run JSON (when running retriever)")
    parser.add_argument("--output", type=str, default=None, help="Output summary JSON path")
    parser.add_argument("--top_k", type=int, default=100, help="Number of docs retrieved per query")
    parser.add_argument("--gain", type=str, default="linear", choices=["linear", "exponential"],
                        help="nDCG gain: linear=rel (BEIR official default), exponential=2^rel-1")
    parser.add_argument("--ignore_identical_ids", action=argparse.BooleanOptionalAction, default=True,
                        help="Drop docid == qid from rankings (BEIR default True)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default=None, help="Run tag used in output filenames")
    args = parser.parse_args()

    if not args.retriever and not args.run_file:
        parser.error("Specify either --retriever (tfidf|random) or --run_file")

    ds_name = Path(args.data_dir).name
    tag = args.tag or (args.retriever if args.retriever else Path(args.run_file).stem)

    corpus, queries, qrels = load_beir_split(args.data_dir, split=args.split)
    timing_info: Dict[str, Any] = {}

    if args.run_file:
        with open(args.run_file, encoding="utf-8") as f:
            run = normalize_loaded_run(json.load(f))
        timing_info["run_source"] = str(args.run_file)
    else:
        run, timing_info = run_builtin_retriever(args.retriever, corpus, queries, args.top_k, seed=args.seed)

    metrics = evaluate_run(
        qrels,
        run,
        recall_ks=(5, 10, 20),
        mrr_k=10,
        ndcg_k=10,
        gain=args.gain,
        ignore_identical_ids=args.ignore_identical_ids,
    )

    summary = {
        "dataset": ds_name,
        "data_dir": str(args.data_dir),
        "split": args.split,
        "retriever": args.retriever or "external_run",
        "tag": tag,
        "num_corpus_docs": len(corpus),
        "num_qrels_queries": len(qrels),
        "top_k_retrieved": args.top_k,
        "ndcg_gain": args.gain,
        "ignore_identical_ids": args.ignore_identical_ids,
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        **timing_info,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    save_run_path = Path(args.save_run) if args.save_run else (out_dir / "runs" / f"{ds_name}_{tag}_top{args.top_k}.json" if not args.run_file else None)
    if save_run_path is not None:
        save_run_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_run_path, "w", encoding="utf-8") as f:
            json.dump(run, f)
        summary["saved_run_path"] = str(save_run_path)

    out_path = Path(args.output) if args.output else out_dir / f"{ds_name}_{tag}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== {ds_name} | split={args.split} | tag={tag} | qrels queries={len(qrels)} ===")
    print(format_metrics_md(summary["metrics"]))
    if "query_latency_ms" in summary:
        lat = summary["query_latency_ms"]
        print(f"\nOffline build: {summary['offline_index_build_s']:.3f}s | "
              f"Query latency P50={lat['p50_ms']:.3f}ms, P95={lat['p95_ms']:.3f}ms, mean={lat['mean_ms']:.3f}ms")
    print(f"Saved summary -> {out_path}")


if __name__ == "__main__":
    main()
