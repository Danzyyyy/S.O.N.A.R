"""Job queue RQ berbasis Redis untuk ingest dokumen asinkron S.O.N.A.R (Modul 28).

Penting:
- Koneksi Redis untuk RQ TIDAK boleh memakai ``decode_responses=True`` karena
  RQ menyimpan payload job ter-serialisasi dalam bentuk bytes.
- ``default_timeout=1800`` (30 menit) memberi ruang aman untuk embedding CPU
  dokumen besar tanpa terbunuh default timeout RQ (180 detik).
- Kegagalan Redis saat enqueue/status TIDAK ditelan diam-diam: endpoint upload
  harus mengembalikan error jelas (HTTP 503) ke pengguna.
"""

from __future__ import annotations

import os
from typing import Any

from redis import Redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
INGEST_QUEUE_NAME = "ingest"
INGEST_JOB_TIMEOUT_SECONDS = int(os.environ.get("INGEST_JOB_TIMEOUT_SECONDS", "1800"))
INGEST_RESULT_TTL_SECONDS = int(os.environ.get("INGEST_RESULT_TTL_SECONDS", "86400"))

rq_redis_conn = Redis.from_url(
    REDIS_URL,
    socket_connect_timeout=2.0,
    socket_timeout=5.0,
)
ingest_queue = Queue(
    INGEST_QUEUE_NAME,
    connection=rq_redis_conn,
    default_timeout=INGEST_JOB_TIMEOUT_SECONDS,
)


def _format_job_error(exc_info: str | None) -> str | None:
    """Ambil ringkasan pesan error dari traceback RQ (baris terakhir non-kosong)."""
    if not exc_info:
        return None
    lines = [line.strip() for line in str(exc_info).splitlines() if line.strip()]
    if not lines:
        return "Job ingest gagal tanpa detail tambahan."
    return lines[-1][:400]


def enqueue_sop_ingest(file_path: str, index_name: str = "knowledge-base") -> dict[str, Any]:
    """Masukkan job ingest dokumen SOP (.md/.pdf/.txt) ke antrian RQ."""
    job = ingest_queue.enqueue(
        "app.jobs.ingest_document_job",
        file_path,
        index_name,
        result_ttl=INGEST_RESULT_TTL_SECONDS,
        failure_ttl=INGEST_RESULT_TTL_SECONDS,
    )
    return {
        "job_id": job.id,
        "status": "queued",
    }


def enqueue_csv_ingest(
    csv_path: str,
    index_name: str,
    doc_id_prefix: str,
) -> dict[str, Any]:
    """Masukkan job ingest dataset komentar CSV ke antrian RQ."""
    job = ingest_queue.enqueue(
        "app.jobs.ingest_csv_job",
        csv_path,
        index_name,
        doc_id_prefix,
        result_ttl=INGEST_RESULT_TTL_SECONDS,
        failure_ttl=INGEST_RESULT_TTL_SECONDS,
    )
    return {
        "job_id": job.id,
        "status": "queued",
    }


def get_ingest_job_status(job_id: str) -> dict[str, Any] | None:
    """Ambil status job RQ berdasarkan ``job_id``. Return None bila job tidak ditemukan."""
    try:
        job = Job.fetch(job_id, connection=rq_redis_conn)
    except NoSuchJobError:
        return None

    status = str(job.get_status(refresh=True) or "unknown")
    result = job.result if status == "finished" else None
    error = _format_job_error(job.exc_info) if status == "failed" else None

    return {
        "job_id": job.id,
        "status": status,
        "result": result,
        "error": error,
        "enqueued_at": job.enqueued_at.isoformat() if job.enqueued_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "ended_at": job.ended_at.isoformat() if job.ended_at else None,
    }
