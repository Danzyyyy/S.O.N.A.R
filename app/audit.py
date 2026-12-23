"""Audit logging permanen (append-only) untuk akses agent & data operasional S.O.N.A.R (Modul 27).

Terpisah dari Langfuse:
- Langfuse = observability developer (trace latency, span retrieval, token usage).
- audit_log = jejak akses permanen di PostgreSQL memakai role ``sonar_app``
  yang HANYA memiliki hak INSERT dan SELECT (tanpa UPDATE/DELETE).

Aturan keamanan & keandalan:
- DSN dibaca dari env ``POSTGRES_APP_DSN`` (tidak pernah hardcode password di kode).
- Query selalu parameterized (placeholder ``%s``).
- Tidak menyimpan secret, token, password, atau dump penuh komentar (teks dipotong
  dan dibersihkan secara deterministik).
- Fail-open: kegagalan mencatat audit tidak pernah membatalkan respons chat, tetapi
  WAJIB dicatat di server log (``logger.error``) agar tidak pernah hilang diam-diam.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone

import psycopg

logger = logging.getLogger("sonar.audit")

_MAX_PERTANYAAN_CHARS = 500
_MAX_RINGKASAN_CHARS = 300
_SECRET_PATTERN = re.compile(
    r"(?i)\b(password|passwd|pwd|token|secret|api_key|apikey|authorization|cookie)\s*[:=]\s*\S+"
)


def get_audit_dsn() -> str:
    """Ambil DSN koneksi role sonar_app dari environment (tanpa password default)."""
    return os.environ.get("POSTGRES_APP_DSN", "").strip()


def _sanitize_text(value: str | None, max_chars: int) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split())
    if not cleaned:
        return None
    cleaned = _SECRET_PATTERN.sub(r"\1=[REDACTED]", cleaned)
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def log_audit(
    user_id: str,
    role: str,
    pertanyaan: str,
    tool_dipanggil: str | None,
    akses_diizinkan: bool,
    ringkasan_data_diakses: str | None = None,
) -> bool:
    """Catat satu baris percobaan akses ke tabel ``audit_log`` (append-only).

    Mengembalikan True bila baris berhasil ditulis, False bila gagal (fail-open
    dengan error yang jelas di log server).
    """
    dsn = get_audit_dsn()
    safe_user = (_sanitize_text(user_id, 50) or "anonymous")[:50]
    safe_role = (_sanitize_text(role, 30) or "unauthenticated")[:30]
    safe_question = _sanitize_text(pertanyaan, _MAX_PERTANYAAN_CHARS) or "(kosong)"
    safe_tool = (_sanitize_text(tool_dipanggil, 50) if tool_dipanggil else None)
    safe_summary = _sanitize_text(ringkasan_data_diakses, _MAX_RINGKASAN_CHARS)

    if not dsn:
        logger.error(
            "Gagal mencatat audit log (user_id=%s, role=%s, tool=%s, allowed=%s, waktu=%s) "
            "— POSTGRES_APP_DSN belum diatur di environment.",
            safe_user,
            safe_role,
            safe_tool,
            bool(akses_diizinkan),
            datetime.now(timezone.utc).isoformat(),
        )
        return False

    try:
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO audit_log
                        (user_id, role, pertanyaan, tool_dipanggil, akses_diizinkan, ringkasan_data_diakses)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        safe_user,
                        safe_role,
                        safe_question,
                        safe_tool,
                        bool(akses_diizinkan),
                        safe_summary,
                    ),
                )
            conn.commit()
        return True
    except psycopg.Error as exc:
        logger.error(
            "Gagal mencatat audit log (user_id=%s, role=%s, tool=%s, allowed=%s, waktu=%s) "
            "— %s: %s",
            safe_user,
            safe_role,
            safe_tool,
            bool(akses_diizinkan),
            datetime.now(timezone.utc).isoformat(),
            type(exc).__name__,
            exc,
        )
        return False
    except Exception as exc:
        logger.error(
            "Gagal mencatat audit log tak terduga (user_id=%s, role=%s, tool=%s, allowed=%s, waktu=%s) "
            "— %s",
            safe_user,
            safe_role,
            safe_tool,
            bool(akses_diizinkan),
            datetime.now(timezone.utc).isoformat(),
            type(exc).__name__,
        )
        return False


def summarize_tool_event_for_audit(event: dict) -> str:
    """Bangun ringkasan hasil tool yang aman untuk audit_log (tanpa secret/token/dump komentar)."""
    name = str(event.get("name") or "unknown")
    if event.get("allowed") is False or event.get("error") == "rbac_denied":
        return f"RBAC ditolak untuk tool {name}"
    if event.get("duplicate"):
        return f"duplikat tool {name} (tidak dieksekusi ulang)"
    if name == "cari_sop_insiden":
        if not event.get("ok"):
            return f"gagal ({event.get('error') or 'error'})"
        return (
            f"sop={int(event.get('sop_count') or 0)}, "
            f"komentar={int(event.get('comment_count') or 0)}, "
            f"gate_passed={bool(event.get('gate_passed'))}"
        )
    if name == "query_data_operasional":
        args = event.get("arguments") if isinstance(event.get("arguments"), dict) else {}
        tabel = args.get("tabel") or "-"
        mode = args.get("mode") or "-"
        if not event.get("ok"):
            return f"tabel={tabel}, mode={mode}, gagal ({event.get('error') or 'error'})"
        return f"tabel={tabel}, mode={mode}, ok=True"
    if name == "kelola_data_operasional":
        if event.get("pending_action_created"):
            return (
                f"usulan dibuat: aksi={event.get('aksi') or '-'}, "
                f"tabel={event.get('tabel') or '-'}, "
                f"record_id={event.get('record_id')}, "
                f"action_id={event.get('action_id') or '-'}"
            )
        return f"usulan ditolak/gagal ({event.get('error') or 'validation_failed'})"
    return f"tool={name}, ok={bool(event.get('ok'))}, error={event.get('error') or '-'}"

