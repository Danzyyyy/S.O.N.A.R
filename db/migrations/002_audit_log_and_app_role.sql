-- db/migrations/002_audit_log_and_app_role.sql
-- Modul 27 (Tahap A): Tabel audit_log append-only + role sonar_app (INSERT & SELECT saja).
-- Aman dijalankan ulang (idempotent). Jalankan dengan role sonar_admin:
--   docker compose exec -T postgres psql -U sonar_admin -d sonar_operasional < db/migrations/002_audit_log_and_app_role.sql
-- Setelah migrasi, atur password role sonar_app dari variabel .env (jangan tulis password plaintext di repo):
--   ALTER ROLE sonar_app WITH LOGIN PASSWORD '<POSTGRES_APP_PASSWORD>';

CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    waktu TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    user_id VARCHAR(50) NOT NULL,
    role VARCHAR(30) NOT NULL,
    pertanyaan TEXT NOT NULL,
    tool_dipanggil VARCHAR(50),
    akses_diizinkan BOOLEAN NOT NULL,
    ringkasan_data_diakses TEXT
);

CREATE INDEX IF NOT EXISTS idx_audit_log_waktu ON audit_log (waktu DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_user_id ON audit_log (user_id);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sonar_app') THEN
        CREATE ROLE sonar_app WITH LOGIN;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE sonar_operasional TO sonar_app;
GRANT USAGE ON SCHEMA public TO sonar_app;
REVOKE ALL ON TABLE audit_log FROM sonar_app;
GRANT INSERT, SELECT ON TABLE audit_log TO sonar_app;
GRANT USAGE, SELECT ON SEQUENCE audit_log_id_seq TO sonar_app;
