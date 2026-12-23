"""Answer cache berbasis Redis (cache-aside dengan TTL) untuk S.O.N.A.R (Modul 28).

Aturan keamanan & konsistensi:
- Key memakai SHA-256 atas (mode, normalized_question, role, model, use_rag,
  search_method, use_reranking, normalize_query).
- ``role`` WAJIB masuk ke dalam key agar jawaban SQL milik ``analis_operasional``
  atau ``supervisor_insiden`` tidak pernah tersaji ke ``staf_komunikasi``.
- Tidak menyimpan secret, token, password, atau ``user_id`` di key/value cache.
- Invalidasi memakai ``scan_iter`` (bukan ``KEYS`` agar tidak memblokir Redis).
- Fail-open: bila Redis tidak terjangkau, catat warning di log server dan
  kembalikan cache miss (``None``) agar chat tetap berjalan.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

import redis

logger = logging.getLogger("sonar.cache")

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", "3600"))
CACHE_KEY_PREFIX = "sonar:answer:"

redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=1.5,
    socket_timeout=1.5,
)


def normalize_cache_question(question: str) -> str:
    """Normalisasi ringan (trim, lowercase, rapikan spasi) untuk key cache."""
    return " ".join(str(question or "").strip().lower().split())


def build_answer_cache_key(
    question: str,
    role: str,
    *,
    mode: str = "agent",
    model: str = "",
    use_rag: bool = True,
    search_method: str = "hybrid",
    use_reranking: bool = True,
    normalize_query: bool = True,
) -> str:
    """Bangun key Redis deterministik (SHA-256) tanpa menyimpan teks mentah di key."""
    norm_q = normalize_cache_question(question)
    raw = "|".join([
        "v1",
        str(mode or "agent").strip().lower(),
        norm_q,
        str(role or "").strip().lower(),
        str(model or "").strip().lower(),
        "1" if use_rag else "0",
        str(search_method or "hybrid").strip().lower(),
        "1" if use_reranking else "0",
        "1" if normalize_query else "0",
    ])
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{CACHE_KEY_PREFIX}{digest}"


def get_cached_answer(
    question: str,
    role: str,
    *,
    mode: str = "agent",
    model: str = "",
    use_rag: bool = True,
    search_method: str = "hybrid",
    use_reranking: bool = True,
    normalize_query: bool = True,
) -> dict[str, Any] | None:
    """Ambil jawaban ter-cache dari Redis; return None saat miss atau Redis down (fail-open)."""
    key = build_answer_cache_key(
        question,
        role,
        mode=mode,
        model=model,
        use_rag=use_rag,
        search_method=search_method,
        use_reranking=use_reranking,
        normalize_query=normalize_query,
    )
    try:
        raw = redis_client.get(key)
    except (redis.RedisError, OSError) as exc:
        logger.warning(
            "Redis cache GET gagal (%s) — fail-open sebagai cache miss.",
            type(exc).__name__,
        )
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and isinstance(data.get("response"), str):
            return data
        return None
    except (ValueError, TypeError):
        return None


def set_cached_answer(
    question: str,
    role: str,
    payload: dict[str, Any],
    *,
    mode: str = "agent",
    model: str = "",
    use_rag: bool = True,
    search_method: str = "hybrid",
    use_reranking: bool = True,
    normalize_query: bool = True,
    ttl_seconds: int | None = None,
) -> bool:
    """Simpan jawaban ke Redis dengan SETEX atomik; fail-open dengan warning bila Redis down."""
    if not isinstance(payload, dict) or not isinstance(payload.get("response"), str):
        return False
    key = build_answer_cache_key(
        question,
        role,
        mode=mode,
        model=model,
        use_rag=use_rag,
        search_method=search_method,
        use_reranking=use_reranking,
        normalize_query=normalize_query,
    )
    ttl = max(1, int(ttl_seconds if ttl_seconds is not None else CACHE_TTL_SECONDS))
    try:
        serialized = json.dumps(payload, ensure_ascii=False)
        redis_client.setex(key, ttl, serialized)
        return True
    except (redis.RedisError, OSError, TypeError, ValueError) as exc:
        logger.warning(
            "Redis cache SETEX gagal (%s) — lanjut tanpa menyimpan cache.",
            type(exc).__name__,
        )
        return False


def invalidate_answer_cache() -> int:
    """Hapus seluruh key answer cache memakai SCAN (tidak memblokir Redis)."""
    try:
        keys = list(redis_client.scan_iter(match=f"{CACHE_KEY_PREFIX}*", count=100))
        if keys:
            redis_client.delete(*keys)
            logger.info("Invalidasi answer cache selesai: %d key dihapus.", len(keys))
        return len(keys)
    except (redis.RedisError, OSError) as exc:
        logger.warning(
            "Redis cache invalidation gagal (%s) — dilewati (fail-open).",
            type(exc).__name__,
        )
        return 0


def check_redis_health() -> str:
    """Periksa status koneksi Redis untuk endpoint /health."""
    try:
        if redis_client.ping():
            return "connected"
        return "unreachable"
    except (redis.RedisError, OSError) as exc:
        return f"unreachable ({type(exc).__name__})"
