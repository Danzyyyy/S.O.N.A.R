-- db/migrations/001_topik_terdaftar_and_import_key.sql
-- Migrasi data-driven topic registry + idempotency key untuk import CSV komentar.
-- Aman dijalankan ulang (idempotent). Jalankan dengan role sonar_admin:
--   docker compose exec -T postgres psql -U sonar_admin -d sonar_operasional < db/migrations/001_topik_terdaftar_and_import_key.sql

CREATE TABLE IF NOT EXISTS topik_terdaftar (
    nama VARCHAR(50) PRIMARY KEY,
    scope VARCHAR(20) NOT NULL CHECK (scope IN ('insiden', 'komentar', 'keduanya')),
    sumber VARCHAR(30) NOT NULL CHECK (sumber IN ('seed', 'import')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO topik_terdaftar (nama, scope, sumber) VALUES
    ('QRIS timeout', 'keduanya', 'seed'),
    ('QRIS double debit', 'keduanya', 'seed'),
    ('bug v2.4', 'keduanya', 'seed'),
    ('CS lambat', 'keduanya', 'seed'),
    ('lainnya', 'keduanya', 'seed')
ON CONFLICT (nama) DO NOTHING;

ALTER TABLE komentar_terklasifikasi
    ADD COLUMN IF NOT EXISTS external_key VARCHAR(120);

CREATE UNIQUE INDEX IF NOT EXISTS uq_komentar_external_key
    ON komentar_terklasifikasi (external_key);

-- Least privilege grants:
-- sonar_readonly hanya bisa membaca daftar topik terdaftar untuk whitelist builder.
-- sonar_writer hanya bisa SELECT dan INSERT ke topik_terdaftar (untuk jalur import eksplisit),
-- tanpa izin UPDATE/DELETE/DDL.
GRANT SELECT ON topik_terdaftar TO sonar_readonly;
GRANT SELECT, INSERT ON topik_terdaftar TO sonar_writer;
