"""One-click downloader for BEIR benchmark datasets (SciFact / NFCorpus).

Usage:
    python scripts/download_data.py --datasets scifact nfcorpus
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
SUPPORTED = {"scifact", "nfcorpus"}


def download_one(name: str, data_dir: Path, force: bool = False) -> None:
    name = name.lower()
    if name not in SUPPORTED:
        raise ValueError(f"Unsupported dataset '{name}'. Choose from {sorted(SUPPORTED)}")

    target_dir = data_dir / name
    required = [
        target_dir / "corpus.jsonl",
        target_dir / "queries.jsonl",
        target_dir / "qrels" / "test.tsv",
    ]
    if not force and all(p.exists() for p in required):
        print(f"[skip] {name} already extracted at {target_dir} (use --force to re-download)")
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / f"{name}.zip"
    url = f"{BASE_URL}/{name}.zip"
    print(f"[download] {url} -> {zip_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)

    print(f"[extract] {zip_path} -> {data_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)


def summarize(name: str, data_dir: Path) -> None:
    root = data_dir / name.lower()
    with open(root / "corpus.jsonl", encoding="utf-8") as f:
        n_docs = sum(1 for line in f if line.strip())
    with open(root / "queries.jsonl", encoding="utf-8") as f:
        n_queries = sum(1 for line in f if line.strip())
    qrels = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as f:
        f.readline()
        for line in f:
            if not line.strip():
                continue
            qid, did, rel = line.rstrip("\n").split("\t")[:3]
            qrels.setdefault(qid, {})[did] = int(rel)
    info = {
        "corpus_docs": n_docs,
        "all_queries": n_queries,
        "test_qrels_queries": len(qrels),
        "test_qrels_pairs": sum(len(v) for v in qrels.values()),
    }
    print(f"[summary] {name}: {json.dumps(info)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BEIR datasets.")
    parser.add_argument("--datasets", nargs="+", default=["scifact"], help="Dataset names (scifact, nfcorpus)")
    parser.add_argument("--data_dir", type=str, default="data", help="Data root directory")
    parser.add_argument("--force", action="store_true", help="Force re-download and extract")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for name in args.datasets:
        download_one(name, data_dir, force=args.force)
        summarize(name, data_dir)


if __name__ == "__main__":
    main()
