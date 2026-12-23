"""Koneksi PostgreSQL data operasional S.O.N.A.R (Modul 23 / M23).

Dua fungsi terpisah, masing-masing pakai DSN role yang berbeda
(least privilege sejak awal):
- get_connection()       -> role sonar_readonly, hanya SELECT.
  Dipakai untuk MENAMPILKAN data (halaman /data-operasional) dan
  SQL tool baca (M25).
- get_write_connection() -> role sonar_writer, SELECT/INSERT/UPDATE/DELETE
  hanya pada tabel insiden & komentar_terklasifikasi (tanpa DDL/admin).
  Dipakai oleh endpoint CRUD /data-operasional dan eksekusi aksi agent
  sesudah konfirmasi user.

Jangan pernah tertukar: writer tidak punya izin SELECT, readonly
tidak punya izin INSERT — PostgreSQL sendiri yang menolak.
DSN dari env; default localhost memudahkan akses dari luar container
saat debugging, env di docker-compose.yml service api meng-override
ke host "postgres" saat kode berjalan di dalam container.
"""

import os

import psycopg

POSTGRES_READONLY_DSN = os.environ.get(
    "POSTGRES_READONLY_DSN",
    "postgresql://sonar_readonly:readonly_dev_only@localhost:5432/sonar_operasional",
)

POSTGRES_WRITER_DSN = os.environ.get(
    "POSTGRES_WRITER_DSN",
    "postgresql://sonar_writer:writer_dev_only@localhost:5432/sonar_operasional",
)


def get_connection():
    return psycopg.connect(POSTGRES_READONLY_DSN, connect_timeout=5)


def get_write_connection():
    return psycopg.connect(POSTGRES_WRITER_DSN, connect_timeout=5)
