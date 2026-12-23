"""Seed dan ubah password akun S.O.N.A.R (Modul 27, Tahap B).

Tidak ada password plaintext yang disimpan di repo.
Cara pakai (di dalam container api atau dengan POSTGRES_ADMIN_DSN):

1. Seed 3 akun uji awal (membaca password dari env SONAR_SEED_USER_PASSWORD
   atau prompt interaktif jika env kosong):
   docker compose exec -e SONAR_SEED_USER_PASSWORD="<password>" api python scripts/seed_users.py

2. Mengubah password satu akun tertentu:
   docker compose exec api python scripts/seed_users.py --set-password budi.komunikasi
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

import psycopg

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.auth import (  # noqa: E402
    ROLE_ANALIS_OPERASIONAL,
    ROLE_STAF_KOMUNIKASI,
    ROLE_SUPERVISOR_INSIDEN,
    hash_password,
)

DEFAULT_DEMO_USERS = (
    ("budi.komunikasi", "Budi Santoso", ROLE_STAF_KOMUNIKASI),
    ("sari.analis", "Sari Melati", ROLE_ANALIS_OPERASIONAL),
    ("andi.supervisor", "Andi Wijaya", ROLE_SUPERVISOR_INSIDEN),
)


def _get_admin_dsn() -> str:
    explicit = os.environ.get("POSTGRES_ADMIN_DSN", "").strip()
    if explicit:
        return explicit
    host = os.environ.get("POSTGRES_HOST", "postgres").strip() or "postgres"
    port = os.environ.get("POSTGRES_PORT", "5432").strip() or "5432"
    db = os.environ.get("POSTGRES_DB", "sonar_operasional").strip() or "sonar_operasional"
    user = os.environ.get("POSTGRES_USER", "sonar_admin").strip() or "sonar_admin"
    password = os.environ.get("POSTGRES_ADMIN_PASSWORD", "changeme_dev_only")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def _read_password(prompt_label: str) -> str:
    env_pw = os.environ.get("SONAR_SEED_USER_PASSWORD", "")
    if env_pw:
        return env_pw
    pw = getpass.getpass(prompt_label)
    if not pw:
        raise SystemExit("Password tidak boleh kosong.")
    return pw


def seed_default_users(dsn: str, password: str) -> None:
    with psycopg.connect(dsn, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            for username, nama, role in DEFAULT_DEMO_USERS:
                pw_hash = hash_password(password)
                cur.execute(
                    """
                    INSERT INTO users (username, nama, role, password_hash, is_active)
                    VALUES (%s, %s, %s, %s, TRUE)
                    ON CONFLICT (username) DO UPDATE
                    SET nama = EXCLUDED.nama,
                        role = EXCLUDED.role,
                        password_hash = EXCLUDED.password_hash,
                        is_active = TRUE
                    """,
                    (username, nama, role, pw_hash),
                )
        conn.commit()
    print(f"Berhasil seed {len(DEFAULT_DEMO_USERS)} akun uji (password ter-hash PBKDF2-SHA256):")
    for username, _, role in DEFAULT_DEMO_USERS:
        print(f"  - {username} ({role})")


def set_user_password(dsn: str, username: str, password: str) -> None:
    pw_hash = hash_password(password)
    with psycopg.connect(dsn, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE users SET password_hash = %s WHERE LOWER(username) = LOWER(%s) RETURNING username, role",
                (pw_hash, username.strip()),
            )
            row = cur.fetchone()
        conn.commit()
    if not row:
        raise SystemExit(f"Akun '{username}' tidak ditemukan di tabel users.")
    print(f"Password untuk '{row[0]}' ({row[1]}) berhasil diperbarui.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed atau ubah password akun S.O.N.A.R.")
    parser.add_argument(
        "--set-password",
        metavar="USERNAME",
        help="Ubah password untuk satu username yang sudah ada.",
    )
    args = parser.parse_args()
    dsn = _get_admin_dsn()

    if args.set_password:
        pw = _read_password(f"Password baru untuk {args.set_password}: ")
        set_user_password(dsn, args.set_password, pw)
    else:
        pw = _read_password("Password awal untuk akun uji S.O.N.A.R: ")
        seed_default_users(dsn, pw)


if __name__ == "__main__":
    main()
