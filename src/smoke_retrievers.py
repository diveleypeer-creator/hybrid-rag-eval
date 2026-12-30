"""Built-in Day-1 sanity/baseline retrievers (TF-IDF lexical & random)."""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfRetriever:
    """Word (1,2)-gram TF-IDF baseline for smoke-testing the evaluation pipeline."""

    def __init__(self, corpus: Dict[str, Dict[str, str]], ngram_range: tuple[int, int] = (1, 2)):
        self.doc_ids: List[str] = list(corpus.keys())
        texts = [(corpus[d]["title"] + " " + corpus[d]["text"]).strip() for d in self.doc_ids]
        self.vectorizer = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=True)
        t0 = time.perf_counter()
        self.doc_matrix = self.vectorizer.fit_transform(texts)
        self.build_time_s = time.perf_counter() - t0

    def search_one(self, query: str, top_k: int) -> Dict[str, float]:
        q_vec = self.vectorizer.transform([query])
        scores = (q_vec @ self.doc_matrix.T).toarray().ravel()
        k = min(top_k, scores.shape[0])
        if k <= 0:
            return {}
        idx = np.argpartition(-scores, kth=k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="mergesort")]
        return {self.doc_ids[int(i)]: float(scores[i]) for i in idx}


class RandomRetriever:
    """Deterministic random ranking baseline (sanity check for metric plumbing)."""

    def __init__(self, corpus: Dict[str, Dict[str, str]], seed: int = 42):
        self.doc_ids = np.array(list(corpus.keys()))
        self.seed = seed
        self.build_time_s = 0.0

    def search_one(self, query: str, top_k: int) -> Dict[str, float]:
        # Hash-free deterministic RNG seeded by query text length + built-in stable hash via hashlib
        import hashlib

        digest = hashlib.md5(f"{self.seed}:{query}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        k = min(top_k, len(self.doc_ids))
        chosen = rng.choice(len(self.doc_ids), size=k, replace=False)
        # Assign descending pseudo-scores so score-based sorting keeps sampled order.
        return {str(self.doc_ids[i]): float(k - rank) for rank, i in enumerate(chosen)}
