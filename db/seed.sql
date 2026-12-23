-- db/seed.sql — S.O.N.A.R data operasional (Modul 23 / M23)
-- Dijalankan OTOMATIS oleh image Postgres hanya sekali, saat volume
-- postgres_data masih kosong. Bila skema diubah belakangan, seed ini
-- TIDAK jalan ulang — pakai MIGRASI (ALTER TABLE), jangan hapus volume
-- (data form akan ikut hilang). Lihat docs/POSTGRES_M23.md.
--
-- Data operasional (transaksional, berubah harian) DIPISAH dari
-- knowledge base (SOP di OpenSearch, jarang berubah).

CREATE TABLE insiden (
    id SERIAL PRIMARY KEY,
    topik VARCHAR(50) NOT NULL CHECK (topik IN ('QRIS timeout', 'QRIS double debit', 'bug v2.4', 'CS lambat', 'lainnya')),
    platform VARCHAR(50) NOT NULL,
    tanggal_kejadian DATE NOT NULL,
    status_penanganan VARCHAR(20) NOT NULL CHECK (status_penanganan IN ('baru', 'investigasi', 'selesai', 'ditutup')),
    sentimen VARCHAR(20) NOT NULL CHECK (sentimen IN ('positif', 'netral', 'negatif')),
    ringkasan TEXT,
    username VARCHAR(100)
);

CREATE TABLE komentar_terklasifikasi (
    id SERIAL PRIMARY KEY,
    sumber VARCHAR(100) NOT NULL,
    platform VARCHAR(50) NOT NULL,
    tanggal DATE NOT NULL,
    sentimen VARCHAR(20) NOT NULL CHECK (sentimen IN ('positif', 'netral', 'negatif')),
    topik VARCHAR(50) NOT NULL,
    username VARCHAR(100),
    isi_singkat TEXT,
    external_key VARCHAR(120) UNIQUE
);

CREATE TABLE topik_terdaftar (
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
('lainnya', 'keduanya', 'seed');

-- Data awal minimal (starting point) — satu baris per skenario uji
-- S.O.N.A.R (QRIS timeout/double debit, bug v2.4, CS lambat).
-- Sisanya ditambah lewat form /data-operasional, bukan lewat seed.
INSERT INTO insiden (topik, platform, tanggal_kejadian, status_penanganan, sentimen, ringkasan, username) VALUES
('QRIS timeout', 'YouTube', CURRENT_DATE - 3, 'investigasi', 'negatif', 'Pembayaran QRIS timeout, saldo terpotong tapi merchant tidak menerima notifikasi.', '@rudi_pratama'),
('bug v2.4', 'Instagram', CURRENT_DATE - 2, 'baru', 'negatif', 'Aplikasi crash setelah update v2.4 saat membuka halaman riwayat transaksi.', '@sinta_aja'),
('CS lambat', 'TikTok', CURRENT_DATE - 1, 'baru', 'negatif', 'Keluhan via CS tidak dibalas lebih dari 24 jam setelah laporan pertama.', '@budi_santoso');

INSERT INTO komentar_terklasifikasi (sumber, platform, tanggal, sentimen, topik, username, isi_singkat) VALUES
('video-youtube-qris-001', 'YouTube', CURRENT_DATE - 3, 'negatif', 'QRIS timeout', '@rudi_pratama', 'Sudah 3x coba bayar QRIS, selalu timeout tapi saldo kepotong.'),
('post-instagram-bug24-001', 'Instagram', CURRENT_DATE - 2, 'negatif', 'bug v2.4', '@sinta_aja', 'Update v2.4 malah bikin aplikasi force close terus.');

-- Role read-only: dipakai SQL tool (M25) — hanya bisa SELECT.
-- Sengaja dibuat di sini (M23) supaya fondasi keamanan sudah ada
-- sebelum tool-nya dibangun.
CREATE ROLE sonar_readonly WITH LOGIN PASSWORD 'readonly_dev_only';
GRANT CONNECT ON DATABASE sonar_operasional TO sonar_readonly;
GRANT USAGE ON SCHEMA public TO sonar_readonly;
GRANT SELECT ON insiden, komentar_terklasifikasi, topik_terdaftar TO sonar_readonly;

-- Role writer: dipakai form /data-operasional, eksekusi CRUD yang
-- sudah disetujui user, dan skrip import CSV — bukan admin/superuser,
-- tidak bisa DDL/DROP. Pada topik_terdaftar hanya SELECT/INSERT.
CREATE ROLE sonar_writer WITH LOGIN PASSWORD 'writer_dev_only';
GRANT CONNECT ON DATABASE sonar_operasional TO sonar_writer;
GRANT USAGE ON SCHEMA public TO sonar_writer;
GRANT SELECT, INSERT, UPDATE, DELETE ON insiden, komentar_terklasifikasi TO sonar_writer;
GRANT SELECT, INSERT ON topik_terdaftar TO sonar_writer;
GRANT USAGE, SELECT ON SEQUENCE insiden_id_seq, komentar_terklasifikasi_id_seq TO sonar_writer;

-- Modul 27 (Tahap A): Tabel audit_log append-only + role sonar_app.
-- Password role sonar_app TIDAK ditulis plaintext di repo; atur via ALTER ROLE
-- memakai POSTGRES_APP_PASSWORD dari .env sebelum menjalankan API.
CREATE TABLE audit_log (
    id SERIAL PRIMARY KEY,
    waktu TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    user_id VARCHAR(50) NOT NULL,
    role VARCHAR(30) NOT NULL,
    pertanyaan TEXT NOT NULL,
    tool_dipanggil VARCHAR(50),
    akses_diizinkan BOOLEAN NOT NULL,
    ringkasan_data_diakses TEXT
);

CREATE INDEX idx_audit_log_waktu ON audit_log (waktu DESC);
CREATE INDEX idx_audit_log_user_id ON audit_log (user_id);

CREATE ROLE sonar_app WITH LOGIN;
GRANT CONNECT ON DATABASE sonar_operasional TO sonar_app;
GRANT USAGE ON SCHEMA public TO sonar_app;
GRANT INSERT, SELECT ON TABLE audit_log TO sonar_app;
GRANT USAGE, SELECT ON SEQUENCE audit_log_id_seq TO sonar_app;

-- Modul 27 (Tahap B): Tabel users dengan password ter-hash (PBKDF2-SHA256).
-- Akun uji di-seed lewat scripts/seed_users.py memakai env/input, bukan hardcoded di repo.
CREATE TABLE users (
    username VARCHAR(50) PRIMARY KEY,
    nama VARCHAR(100) NOT NULL,
    role VARCHAR(30) NOT NULL CHECK (role IN ('staf_komunikasi', 'analis_operasional', 'supervisor_insiden')),
    password_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

GRANT SELECT ON TABLE users TO sonar_app;
