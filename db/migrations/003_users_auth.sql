-- db/migrations/003_users_auth.sql
-- Modul 27 (Tahap B): Tabel users dengan hash password (tanpa password plaintext).
-- Role sonar_app hanya diberi hak SELECT (untuk verifikasi login).
-- Aman dijalankan ulang (idempotent). Jalankan dengan role sonar_admin:
--   docker compose exec -T postgres psql -U sonar_admin -d sonar_operasional < db/migrations/003_users_auth.sql

CREATE TABLE IF NOT EXISTS users (
    username VARCHAR(50) PRIMARY KEY,
    nama VARCHAR(100) NOT NULL,
    role VARCHAR(30) NOT NULL CHECK (role IN ('staf_komunikasi', 'analis_operasional', 'supervisor_insiden')),
    password_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

REVOKE ALL ON TABLE users FROM sonar_app;
GRANT SELECT ON TABLE users TO sonar_app;
