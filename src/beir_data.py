"""Load BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/<split>.tsv)."""

from __future__ import annotations

import json
from pathlib import Path


def load_corpus(data_dir: str | Path) -> dict[str, dict[str, str]]:
    root = Path(data_dir)
    corpus: dict[str, dict[str, str]] = {}
    with open(root / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            corpus[str(row["_id"])] = {
                "title": row.get("title") or "",
                "text": row.get("text") or "",
            }
    return corpus


def load_queries(data_dir: str | Path) -> dict[str, str]:
    root = Path(data_dir)
    queries: dict[str, str] = {}
    with open(root / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            queries[str(row["_id"])] = row.get("text") or ""
    return queries


def load_qrels(data_dir: str | Path, split: str = "test") -> dict[str, dict[str, int]]:
    root = Path(data_dir)
    qrels_path = root / "qrels" / f"{split}.tsv"
    qrels: dict[str, dict[str, int]] = {}
    with open(qrels_path, encoding="utf-8") as f:
        first = f.readline()
        # Skip header if present (e.g. "query-id\tcorpus-id\tscore").
        parts = first.rstrip("\n").split("\t")
        if len(parts) >= 3 and parts[2].isdigit():
            qrels.setdefault(parts[0], {})[parts[1]] = int(parts[2])
        for line in f:
            if not line.strip():
                continue
            qid, did, rel = line.rstrip("\n").split("\t")[:3]
            qrels.setdefault(qid, {})[did] = int(rel)
    return qrels


def load_beir_split(
    data_dir: str | Path, split: str = "test"
) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
    """Return (corpus, queries_filtered_to_split_qrels, qrels)."""
    corpus = load_corpus(data_dir)
    all_queries = load_queries(data_dir)
    qrels = load_qrels(data_dir, split=split)
    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, queries, qrels
