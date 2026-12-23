"""Rate limiting berbasis Redis (atomic INCR + fixed-window TTL) untuk S.O.N.A.R (Modul 28).

Desain & keputusan sadar:
- Identitas kuota: per ``user_id`` saat sudah login (dari sesi server M27),
  fallback ke IP client bila belum terautentikasi.
- Default demo-sane: 20 request / 60 detik untuk bucket chat/agent, 5 / 60 detik
  untuk upload dokumen, 15 / 60 detik untuk aksi tulis data operasional.
- ``INCR`` atomik di Redis; ``EXPIRE`` dipasang saat ``count == 1`` (dengan
  pengaman tambahan bila TTL == -1 agar user tidak pernah terkunci permanen).
- Fail-open saat Redis mati: catat ``logger.warning`` dan loloskan request agar
  gangguan Redis tidak mematikan layanan utama chat.
"""

from __future__ import annotations

import logging
import os
import time

import redis
from fastapi import HTTPException, Request

from app.cache import redis_client

logger = logging.getLogger("sonar.rate_limit")

RATE_LIMIT_MAX = int(os.environ.get("RATE_LIMIT_MAX", "20"))
RATE_LIMIT_WINDOW = int(os.environ.get("RATE_LIMIT_WINDOW", "60"))
RATE_LIMIT_UPLOAD_MAX = int(os.environ.get("RATE_LIMIT_UPLOAD_MAX", "5"))
RATE_LIMIT_DATA_OPS_MAX = int(os.environ.get("RATE_LIMIT_DATA_OPS_MAX", "15"))


def _resolve_subject(request: Request, user_id: str | None) -> str:
    clean_user = str(user_id or "").strip().lower()
    if clean_user:
        return f"user:{clean_user}"
    client_ip = request.client.host if request and request.client else "unknown"
    return f"ip:{client_ip}"


def check_rate_limit(
    request: Request,
    bucket: str,
    *,
    user_id: str | None = None,
    max_requests: int | None = None,
    window_seconds: int | None = None,
) -> None:
    """Periksa kuota fixed-window di Redis; lempar HTTP 429 bila melebihi batas."""
    limit = max(1, int(max_requests if max_requests is not None else RATE_LIMIT_MAX))
    win = max(1, int(window_seconds if window_seconds is not None else RATE_LIMIT_WINDOW))
    subject = _resolve_subject(request, user_id)
    now = int(time.time())
    window = now // win
    key = f"sonar:ratelimit:{bucket}:{subject}:{window}"

    try:
        count = int(redis_client.incr(key))
        if count == 1:
            redis_client.expire(key, win)
        elif count > limit and redis_client.ttl(key) == -1:
            # Pengaman: jangan biarkan key tanpa TTL mengunci user permanen.
            redis_client.expire(key, win)
    except (redis.RedisError, OSError) as exc:
        logger.warning(
            "Redis rate limit error (bucket=%s, subject=%s, err=%s) — fail-open.",
            bucket,
            subject,
            type(exc).__name__,
        )
        return

    if count > limit:
        retry_after = max(1, win - (now % win))
        raise HTTPException(
            status_code=429,
            detail=(
                f"Terlalu banyak permintaan untuk {bucket} "
                f"(batas {limit} request per {win} detik). "
                f"Silakan coba lagi dalam {retry_after} detik."
            ),
            headers={"Retry-After": str(retry_after)},
        )
