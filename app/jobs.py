"""Fungsi job RQ yang dieksekusi oleh service ``worker`` (Modul 28).

Modul ini sengaja terpisah dari ``app/main.py`` agar proses worker tidak ikut
menyalakan FastAPI atau memuat model reranker CPU yang berat.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from app.cache import invalidate_answer_cache
from app.ingest import ingest_knowledge_base
from app.vector_store import VectorStore

logger = logging.getLogger("sonar.jobs")

OPENSEARCH_BASE_URL = os.getenv("OPENSEARCH_BASE_URL", "http://opensearch:9200").rstrip("/")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def ingest_document_job(file_path: str, index_name: str = "knowledge-base") -> dict[str, Any]:
    """Ingest satu dokumen SOP ke OpenSearch lalu invalidasi answer cache.

    Bila file tidak ada, tidak bisa diekstrak, atau menghasilkan 0 chunk,
    fungsi ini sengaja melempar exception agar RQ menandai status job
    sebagai ``failed`` (tidak hilang diam-diam).
    """
    if not file_path or not os.path.isfile(file_path):
        raise FileNotFoundError(f"File dokumen tidak ditemukan di worker: {file_path}")

    vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=index_name)
    vs.ensure_index(index_name=index_name)
    count_before = vs.count(index_name=index_name)

    errors: list[dict[str, Any]] = []
    chunks_ingested = ingest_knowledge_base(
        file_path=file_path,
        vector_store=vs,
        base_url=OLLAMA_BASE_URL,
        embed_model=EMBED_MODEL,
        index_name=index_name,
        errors=errors,
    )
    if chunks_ingested <= 0:
        detail = errors[0].get("reason") if errors else "Tidak ada chunk yang berhasil diindeks."
        raise RuntimeError(f"Ingest dokumen '{os.path.basename(file_path)}' gagal: {detail}")

    count_after = vs.count(index_name=index_name)
    cache_invalidated = invalidate_answer_cache()
    logger.info(
        "Job ingest SOP selesai: file=%s chunks=%d index=%s (%d->%d) cache_invalidated=%d",
        os.path.basename(file_path),
        chunks_ingested,
        index_name,
        count_before,
        count_after,
        cache_invalidated,
    )
    return {
        "file": os.path.basename(file_path),
        "file_path": file_path,
        "file_type": "sop",
        "index_name": index_name,
        "documents_ingested": 1,
        "chunks_ingested": chunks_ingested,
        "index_count_before": count_before,
        "index_count_after": count_after,
        "cache_invalidated": cache_invalidated,
        "failed_rows": errors,
    }


def ingest_csv_job(
    csv_path: str,
    index_name: str,
    doc_id_prefix: str,
) -> dict[str, Any]:
    """Ingest satu file CSV komentar ke OpenSearch lalu invalidasi answer cache."""
    if not csv_path or not os.path.isfile(csv_path):
        raise FileNotFoundError(f"File CSV tidak ditemukan di worker: {csv_path}")

    from ingest import ingest_csv_to_opensearch

    vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=index_name)
    vs.ensure_index(index_name=index_name)
    count_before = vs.count(index_name=index_name)

    report: dict[str, Any] = {}
    ingest_csv_to_opensearch(
        csv_path=csv_path,
        index_name=index_name,
        base_url=OPENSEARCH_BASE_URL,
        ollama_url=OLLAMA_BASE_URL,
        doc_id_prefix=doc_id_prefix,
        report=report,
    )
    chunks_ingested = int(report.get("chunks_ingested", 0))
    if chunks_ingested <= 0:
        raise RuntimeError(
            f"Ingest CSV '{os.path.basename(csv_path)}' gagal: tidak ada baris yang berhasil diindeks."
        )

    count_after = vs.count(index_name=index_name)
    cache_invalidated = invalidate_answer_cache()
    return {
        "file": os.path.basename(csv_path),
        "file_path": csv_path,
        "file_type": "csv",
        "index_name": index_name,
        "documents_ingested": int(report.get("documents_ingested", 0)),
        "chunks_ingested": chunks_ingested,
        "index_count_before": count_before,
        "index_count_after": count_after,
        "doc_id_prefix": doc_id_prefix,
        "cache_invalidated": cache_invalidated,
        "failed_rows": report.get("failed_rows", []),
    }
