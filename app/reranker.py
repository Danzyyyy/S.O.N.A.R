"""Reranker cross-encoder (Modul 20).

Retrieve-then-rerank: kandidat top-20 dari retrieval diurutkan ulang oleh
cross-encoder yang membaca pasangan (query, dokumen) bersamaan — jauh lebih
akurat menilai "dokumen ini menjawab query ini?" daripada heuristik rank RRF.

Model default: BAAI/bge-reranker-base (multilingual, termasuk Bahasa
Indonesia — lebih cocok untuk komentar YouTube non-formal daripada default
materi cross-encoder/ms-marco-MiniLM-L-6-v2 yang dilatih di MS MARCO
Inggris). Model bisa diganti lewat env RERANK_MODEL; fallback MiniLM bila
RAM/latensi bge tidak memungkinkan di laptop 16 GB.
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        scored = [
            {**candidate, "rerank_score": float(score)}
            for candidate, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda c: c["rerank_score"], reverse=True)
        return scored[:top_k]
