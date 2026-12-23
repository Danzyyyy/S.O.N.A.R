"""Autentikasi sesi & kebijakan RBAC S.O.N.A.R (Modul 27, Tahap B).

Pemetaan role dari materi NALA ke konteks S.O.N.A.R:
- staff_umum    -> staf_komunikasi     : hanya tool RAG (cari_sop_insiden);
                                         ditolak untuk SQL tool, CRUD, dan /data-operasional.
- staff_finance -> analis_operasional  : tool RAG + tool SQL baca (query_data_operasional)
                                         + baca /data-operasional; ditolak untuk aksi tulis CRUD/import.
- supervisor    -> supervisor_insiden  : akses penuh (RAG, SQL baca, usulan/eksekusi CRUD,
                                         dan tulis/import di /data-operasional).

Keamanan:
- Password disimpan sebagai hash PBKDF2-HMAC-SHA256 dengan salt acak per akun
  (tidak pernah plaintext, tidak pernah dicetak di log).
- Role & user_id selalu dibaca dari signed session cookie server (SessionMiddleware),
  TIDAK pernah dari body request yang bisa dipalsu client.
- Deny-by-default: tanpa sesi valid atau role tak dikenal -> akses ditolak.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
from typing import Any

import psycopg
from fastapi import Request

from app.audit import get_audit_dsn

logger = logging.getLogger("sonar.auth")

ROLE_STAF_KOMUNIKASI = "staf_komunikasi"
ROLE_ANALIS_OPERASIONAL = "analis_operasional"
ROLE_SUPERVISOR_INSIDEN = "supervisor_insiden"

VALID_ROLES = frozenset({
    ROLE_STAF_KOMUNIKASI,
    ROLE_ANALIS_OPERASIONAL,
    ROLE_SUPERVISOR_INSIDEN,
})

ROLE_LABELS: dict[str, str] = {
    ROLE_STAF_KOMUNIKASI: "Staf Komunikasi",
    ROLE_ANALIS_OPERASIONAL: "Analis Operasional",
    ROLE_SUPERVISOR_INSIDEN: "Supervisor Insiden",
}

# Kebijakan RBAC per tool agent (deny-by-default).
TOOL_ALLOWED_ROLES: dict[str, frozenset[str]] = {
    "cari_sop_insiden": VALID_ROLES,
    "query_data_operasional": frozenset({
        ROLE_ANALIS_OPERASIONAL,
        ROLE_SUPERVISOR_INSIDEN,
    }),
    "kelola_data_operasional": frozenset({
        ROLE_SUPERVISOR_INSIDEN,
    }),
}

DATA_OPS_VIEW_ROLES = frozenset({
    ROLE_ANALIS_OPERASIONAL,
    ROLE_SUPERVISOR_INSIDEN,
})

DATA_OPS_WRITE_ROLES = frozenset({
    ROLE_SUPERVISOR_INSIDEN,
})

_PBKDF2_SCHEME = "pbkdf2_sha256"
_PBKDF2_ITERATIONS = 260_000
_EPHEMERAL_SESSION_SECRET: str | None = None


def get_session_secret() -> str:
    """Ambil SESSION_SECRET dari environment; fallback acak per proses bila belum diset."""
    global _EPHEMERAL_SESSION_SECRET
    env_secret = os.environ.get("SESSION_SECRET", "").strip()
    if env_secret:
        return env_secret
    if _EPHEMERAL_SESSION_SECRET is None:
        logger.warning(
            "SESSION_SECRET belum diatur di environment; memakai secret acak "
            "ephemeral per proses (sesi akan reset saat restart). Atur SESSION_SECRET di .env."
        )
        _EPHEMERAL_SESSION_SECRET = secrets.token_urlsafe(32)
    return _EPHEMERAL_SESSION_SECRET


def hash_password(password: str, *, iterations: int = _PBKDF2_ITERATIONS) -> str:
    """Hash password dengan PBKDF2-HMAC-SHA256 + salt acak 16-byte."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password tidak boleh kosong.")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{_PBKDF2_SCHEME}${iterations}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verifikasi password terhadap hash PBKDF2-HMAC-SHA256 dengan constant-time compare."""
    if not isinstance(password, str) or not password or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != _PBKDF2_SCHEME:
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected_dk = bytes.fromhex(parts[3])
    except (ValueError, TypeError):
        return False
    if iterations < 10_000 or not salt or not expected_dk:
        return False
    actual_dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual_dk, expected_dk)


def is_tool_allowed(role: str | None, tool_name: str) -> bool:
    """Cek izin RBAC untuk tool agent (deny-by-default)."""
    if not role or role not in VALID_ROLES:
        return False
    allowed = TOOL_ALLOWED_ROLES.get(tool_name)
    if allowed is None:
        return False
    return role in allowed


def can_view_data_ops(role: str | None) -> bool:
    """True bila role boleh melihat halaman /data-operasional."""
    return bool(role and role in DATA_OPS_VIEW_ROLES)


def can_write_data_ops(role: str | None) -> bool:
    """True bila role boleh menambah/mengubah/menghapus/import data operasional."""
    return bool(role and role in DATA_OPS_WRITE_ROLES)


def verify_user(username: str, password: str) -> dict[str, Any] | None:
    """Autentikasi username + password terhadap tabel PostgreSQL ``users`` (role sonar_app)."""
    clean_user = (username or "").strip().lower()
    if not clean_user or not password:
        return None
    dsn = get_audit_dsn()
    if not dsn:
        logger.error("POSTGRES_APP_DSN belum diatur; verifikasi login gagal (fail-safe).")
        return None
    try:
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT username, nama, role, password_hash "
                    "FROM users WHERE LOWER(username) = %s AND is_active = TRUE",
                    (clean_user,),
                )
                row = cur.fetchone()
    except psycopg.Error as exc:
        logger.error("Gagal membaca tabel users saat login: %s", type(exc).__name__)
        return None

    if not row:
        return None
    db_username, db_nama, db_role, db_hash = row
    if db_role not in VALID_ROLES:
        return None
    if not verify_password(password, db_hash):
        return None
    return {
        "user_id": db_username,
        "nama": db_nama,
        "role": db_role,
        "role_label": ROLE_LABELS.get(db_role, db_role),
    }


def get_current_user(request: Request) -> dict[str, Any] | None:
    """Baca user terautentikasi dari signed session cookie. Return None bila belum login/tidak valid."""
    try:
        session = request.session
    except AssertionError:
        return None
    user_id = session.get("user_id")
    role = session.get("role")
    if not user_id or not role or role not in VALID_ROLES:
        return None
    return {
        "user_id": str(user_id),
        "role": str(role),
        "nama": str(session.get("nama") or user_id),
        "role_label": ROLE_LABELS.get(str(role), str(role)),
    }
