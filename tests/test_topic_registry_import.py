"""Unit tests untuk import CSV komentar dan topic registry data-driven."""

from unittest.mock import patch

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.import_komentar import (
    CSV_IMPORT_MAX_BYTES,
    CsvImportValidationError,
    decode_csv_bytes,
    derive_sumber_from_filename,
    import_komentar_csv_text,
    validate_csv_header,
)
from app.tools.crud_tool import (
    PendingActionStore,
    build_crud_tool_schema,
    prepare_crud_action,
)
from app.tools.sql_tool import (
    ALLOWED_TOPIK,
    build_sql_tool_schema,
    get_registered_topics,
    query_data_operasional,
)
from scripts.import_komentar_csv import (
    MAX_EXTERNAL_KEY_LEN,
    build_external_key,
    map_sentiment,
    validate_and_transform_row,
)


class _DummyCursor:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=()):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _DummyConn:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self, **kwargs):
        return self._cursor


def test_sentiment_mapping():
    assert map_sentiment("positive") == "positif"
    assert map_sentiment("Neutral") == "netral"
    assert map_sentiment("NEGATIVE") == "negatif"
    assert map_sentiment("positif") == "positif"
    assert map_sentiment("angry") is None
    assert map_sentiment("") is None
    assert map_sentiment(None) is None


def test_idempotency_external_key():
    k1 = build_external_key("csv:comments_cleaned", "42")
    k2 = build_external_key("csv:comments_cleaned", "42")
    k3 = build_external_key("csv:comments_cleaned", "43")
    assert k1 == "csv:comments_cleaned:42"
    assert k1 == k2
    assert k1 != k3

    long_key = build_external_key("csv:" + "a" * 100, "id_" + "9" * 60)
    assert len(long_key) <= MAX_EXTERNAL_KEY_LEN
    assert long_key == build_external_key("csv:" + "a" * 100, "id_" + "9" * 60)


def test_validate_and_transform_row():
    valid_row = {
        "id": "10",
        "timestamp": "2026-11-11",
        "platform": "youtube",
        "username": "@user_test",
        "comment": "Komentar uji",
        "sentiment": "negative",
        "topic": "public_policy_politics",
        "likes": "999",
    }
    rec, err = validate_and_transform_row(valid_row, "csv:comments_cleaned")
    assert err is None
    assert rec is not None
    assert rec["sentimen"] == "negatif"
    assert rec["platform"] == "YouTube"
    assert rec["topik"] == "public_policy_politics"
    assert rec["external_key"] == "csv:comments_cleaned:10"
    assert "likes" not in rec

    # Invalid cases
    _, err_sent = validate_and_transform_row(
        {**valid_row, "sentiment": "unknown"}, "csv:comments_cleaned"
    )
    assert err_sent == "unknown_sentiment"

    _, err_plat = validate_and_transform_row(
        {**valid_row, "platform": "Telegram"}, "csv:comments_cleaned"
    )
    assert err_plat == "unknown_platform"

    _, err_date = validate_and_transform_row(
        {**valid_row, "timestamp": "11-11-2026"}, "csv:comments_cleaned"
    )
    assert err_date == "invalid_date"

    _, err_topic = validate_and_transform_row(
        {**valid_row, "topic": "x" * 51}, "csv:comments_cleaned"
    )
    assert err_topic == "topic_too_long"


def test_registry_based_whitelist_and_scope_separation():
    db_rows = [
        ("QRIS timeout",),
        ("digital_privacy_security",),
        ("public_policy_politics",),
    ]
    cur = _DummyCursor(db_rows)
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur)):
        all_topics = get_registered_topics()
        incident_topics = get_registered_topics("insiden")

    assert incident_topics == ALLOWED_TOPIK
    assert "public_policy_politics" in all_topics
    assert "digital_privacy_security" in all_topics
    for built_in in ALLOWED_TOPIK:
        assert built_in in all_topics

    # Fail-open fallback when DB errors
    with patch(
        "app.tools.sql_tool.get_connection",
        side_effect=psycopg.OperationalError("db down"),
    ):
        assert get_registered_topics() == ALLOWED_TOPIK

    # Dynamic schemas reflect registered topics
    sql_schema = build_sql_tool_schema(all_topics)
    crud_schema = build_crud_tool_schema(all_topics)
    assert "public_policy_politics" in sql_schema["function"]["parameters"]["properties"]["topik"]["enum"]
    assert "public_policy_politics" in crud_schema["function"]["parameters"]["properties"]["topik"]["enum"]


def test_sql_and_crud_enforce_closed_incident_and_open_registered_comment_topics():
    registered = ALLOWED_TOPIK + ("public_policy_politics",)

    # SQL tool: accepts registered topic on komentar_terklasifikasi
    cur = _DummyCursor([(450,)])
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur)):
        out = query_data_operasional(
            tabel="komentar_terklasifikasi",
            mode="hitung_jumlah",
            topik="public_policy_politics",
            allowed_topics=registered,
        )
    assert "450." in out

    # SQL tool: rejects CSV topic on insiden without touching DB
    with patch("app.tools.sql_tool.get_connection") as mock_conn:
        out_inc = query_data_operasional(
            tabel="insiden",
            mode="hitung_jumlah",
            topik="public_policy_politics",
            allowed_topics=registered,
        )
        out_unreg = query_data_operasional(
            tabel="komentar_terklasifikasi",
            mode="hitung_jumlah",
            topik="unregistered_topic",
            allowed_topics=registered,
        )
        mock_conn.assert_not_called()
    assert "di luar whitelist" in out_inc
    assert "di luar whitelist" in out_unreg

    # CRUD tool: accepts CSV topic for tambah_komentar, rejects for tambah_insiden
    store = PendingActionStore()
    ok_komentar = prepare_crud_action(
        aksi="tambah_komentar",
        user_query="tambahkan komentar baru topik public_policy_politics",
        sumber="uji-csv-topik",
        platform="YouTube",
        topik="public_policy_politics",
        sentimen="negatif",
        store=store,
        allowed_topics=registered,
    )
    assert ok_komentar["ok"] is True
    assert ok_komentar["pending_action"]["after"]["topik"] == "public_policy_politics"

    rej_insiden = prepare_crud_action(
        aksi="tambah_insiden",
        user_query="tambahkan insiden baru topik public_policy_politics",
        platform="YouTube",
        topik="public_policy_politics",
        store=store,
        allowed_topics=registered,
    )
    assert rej_insiden["ok"] is False
    assert rej_insiden["error"] == "invalid_enum"


def test_derive_sumber_from_filename():
    assert derive_sumber_from_filename("comments_cleaned.csv") == "csv:comments_cleaned"
    assert derive_sumber_from_filename("data/processed/comments_cleaned.csv") == "csv:comments_cleaned"
    assert derive_sumber_from_filename(r"C:\tmp\my file (2026)!.csv") == "csv:my_file_2026"
    assert derive_sumber_from_filename("...csv") == "csv:upload"
    long_name = "a" * 150 + ".csv"
    assert len(derive_sumber_from_filename(long_name)) <= 100


def test_validate_csv_header_and_decode():
    cols = validate_csv_header(
        ["\ufeffid", "timestamp", "platform", "username", "comment", "sentiment", "topic", "likes"]
    )
    assert "topic" in cols
    assert "likes" in cols

    # likes optional
    validate_csv_header(["id", "timestamp", "platform", "username", "comment", "sentiment", "topic"])

    with pytest.raises(CsvImportValidationError) as exc_missing:
        validate_csv_header(["id", "timestamp", "platform", "username", "comment", "sentiment"])
    assert "topic" in str(exc_missing.value)

    with pytest.raises(CsvImportValidationError):
        validate_csv_header([])

    with pytest.raises(CsvImportValidationError):
        decode_csv_bytes(b"")

    with pytest.raises(CsvImportValidationError):
        decode_csv_bytes(b"\xff\xfe\x00\x80")


def test_import_komentar_csv_text_shared_core():
    class _WriteCursor:
        def __init__(self):
            self.rowcount = 0
            self.executed = []
            self.inserted_keys = set()
            self.topics = {"QRIS timeout"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=()):
            self.executed.append((sql, params))
            if "INSERT INTO topik_terdaftar" in sql:
                topic = params[0]
                if topic not in self.topics:
                    self.topics.add(topic)
                    self.rowcount = 1
                else:
                    self.rowcount = 0
            elif "INSERT INTO komentar_terklasifikasi" in sql:
                ext_key = params[7]
                if ext_key not in self.inserted_keys:
                    self.inserted_keys.add(ext_key)
                    self.rowcount = 1
                else:
                    self.rowcount = 0
            elif "SELECT COUNT(*)" in sql:
                self.rowcount = 1

        def fetchone(self):
            return (len(self.inserted_keys),)

    class _WriteConn:
        def __init__(self, cur):
            self._cur = cur
            self.committed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return self._cur

        def commit(self):
            self.committed = True

    csv_text = (
        "id,timestamp,platform,username,comment,sentiment,topic,likes\n"
        "1,2026-12-23,YouTube,@u1,Komentar bagus,positive,topik_uji_baru,10\n"
        "2,2026-12-23,Instagram,@u2,Komentar biasa,neutral,topik_uji_baru,5\n"
        "3,2026-12-23,YouTube,@u3,Sentimen rusak,angry,topik_uji_baru,0\n"
    )
    cur = _WriteCursor()
    conn = _WriteConn(cur)
    with patch("app.import_komentar.get_write_connection", return_value=conn):
        res1 = import_komentar_csv_text(csv_text, sumber="csv:uji_core")
        res2 = import_komentar_csv_text(csv_text, sumber="csv:uji_core")

    assert conn.committed is True
    assert res1["inserted"] == 2
    assert res1["skipped"] == 1
    assert res1["skip_reasons"] == {"unknown_sentiment": 1}
    assert res1["newly_registered_topics"] == ["topik_uji_baru"]
    assert res1["total_rows_after"] == 2

    # Idempotent second run
    assert res2["inserted"] == 0
    assert res2["skipped"] == 3
    assert res2["skip_reasons"] == {"unknown_sentiment": 1, "duplicate": 2}
    assert res2["newly_registered_topics"] == []
    assert res2["total_rows_after"] == 2

    # Header error never touches DB
    with patch("app.import_komentar.get_write_connection") as mock_db:
        with pytest.raises(CsvImportValidationError) as exc:
            import_komentar_csv_text("id,timestamp,platform,username,comment,sentiment\n1,2026-12-23,YouTube,@u,hi,positive\n", "csv:bad")
        assert "topic" in str(exc.value)
        mock_db.assert_not_called()


def test_import_komentar_endpoint_validation_and_success():
    from app.main import app

    client = TestClient(app)

    # Reject non-csv
    resp_txt = client.post(
        "/api/data-operasional/komentar/import",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp_txt.status_code == 400
    assert ".csv" in resp_txt.json()["detail"]

    # Reject empty file
    resp_empty = client.post(
        "/api/data-operasional/komentar/import",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert resp_empty.status_code == 400

    # Reject oversized file
    oversized = b"a" * (CSV_IMPORT_MAX_BYTES + 1)
    resp_big = client.post(
        "/api/data-operasional/komentar/import",
        files={"file": ("big.csv", oversized, "text/csv")},
    )
    assert resp_big.status_code == 400

    # Reject missing topic column without touching DB
    bad_csv = b"id,timestamp,platform,username,comment,sentiment\n1,2026-12-23,YouTube,@u,hi,positive\n"
    with patch("app.import_komentar.get_write_connection") as mock_db:
        resp_hdr = client.post(
            "/api/data-operasional/komentar/import",
            files={"file": ("no_topic.csv", bad_csv, "text/csv")},
        )
        assert resp_hdr.status_code == 400
        assert "topic" in resp_hdr.json()["detail"]
        mock_db.assert_not_called()

    # Happy path
    fake_result = {
        "sumber": "csv:sample",
        "dropped_columns": ["likes"],
        "total_rows_read": 2,
        "valid_rows": 2,
        "inserted": 2,
        "skipped": 0,
        "skipped_duplicate": 0,
        "skipped_invalid": 0,
        "skip_reasons": {},
        "topics_seen": ["topik_mock"],
        "newly_registered_topics": ["topik_mock"],
        "topics_newly_registered": 1,
        "total_rows_after": 1503,
    }
    good_csv = b"id,timestamp,platform,username,comment,sentiment,topic\n1,2026-12-23,YouTube,@u,hi,positive,topik_mock\n"
    with patch("app.main.import_komentar_csv_text", return_value=fake_result):
        resp_ok = client.post(
            "/api/data-operasional/komentar/import",
            files={"file": ("sample.csv", good_csv, "text/csv")},
        )
    assert resp_ok.status_code == 200
    body = resp_ok.json()
    assert body["status"] == "ok"
    assert body["inserted"] == 2
    assert body["newly_registered_topics"] == ["topik_mock"]
    assert body["total_rows_after"] == 1503
