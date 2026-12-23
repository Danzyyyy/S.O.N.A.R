"""Core import idempotent komentar CSV ke tabel operasional PostgreSQL S.O.N.A.R.

Dipakai bersama oleh:
- ``scripts/import_komentar_csv.py`` (CLI)
- ``POST /api/data-operasional/komentar/import`` (endpoint upload UI ``/data-operasional``)

Catatan desain:
- Memakai ``get_write_connection()`` (role ``sonar_writer``: SELECT/INSERT pada
  ``topik_terdaftar`` dan SELECT/INSERT/UPDATE/DELETE pada ``komentar_terklasifikasi``,
  tanpa DDL/superuser).
- Topik baru dari CSV otomatis didaftarkan ke ``topik_terdaftar`` dengan
  ``scope='komentar'`` dan ``sumber='import'`` (``ON CONFLICT (nama) DO NOTHING``).
  Topik insiden tetap tertutup (5 topik seed).
- Idempotent lewat natural key ``external_key = f"{sumber}:{csv_id}"`` dengan
  UNIQUE index ``uq_komentar_external_key`` dan ``ON CONFLICT (external_key) DO NOTHING``.
- Kolom ``likes`` pada CSV bersifat opsional dan sengaja di-drop secara eksplisit
  karena tabel ``komentar_terklasifikasi`` dan SQL tool/UI tidak menyimpan kolom likes.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from app.db import get_write_connection
from app.tools.sql_tool import ALLOWED_PLATFORM

DEFAULT_CSV_PATH = "data/processed/comments_cleaned.csv"
CSV_IMPORT_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_TOPIK_LEN = 50
MAX_SUMBER_LEN = 100
MAX_USERNAME_LEN = 100
MAX_EXTERNAL_KEY_LEN = 120

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "timestamp",
    "platform",
    "username",
    "comment",
    "sentiment",
    "topic",
)
OPTIONAL_CSV_COLUMNS: tuple[str, ...] = ("likes",)

SENTIMENT_MAP: dict[str, str] = {
    "positive": "positif",
    "neutral": "netral",
    "negative": "negatif",
    "positif": "positif",
    "netral": "netral",
    "negatif": "negatif",
}

_PLATFORM_CANONICAL: dict[str, str] = {p.lower(): p for p in ALLOWED_PLATFORM}


class CsvImportValidationError(ValueError):
    """Kesalahan validasi input CSV (ekstensi, ukuran, encoding, atau header)."""


def map_sentiment(raw: Any) -> str | None:
    """Petakan sentimen EN/ID ke nilai whitelist DB ('positif'|'netral'|'negatif')."""
    if not isinstance(raw, str):
        return None
    return SENTIMENT_MAP.get(raw.strip().lower())


def _parse_date(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    # Dukung YYYY-MM-DD atau ISO datetime (ambil bagian tanggal).
    candidate = cleaned[:10]
    try:
        datetime.strptime(candidate, "%Y-%m-%d")
        return candidate
    except ValueError:
        return None


def derive_sumber_from_filename(filename: str) -> str:
    """Turunkan nilai kolom ``sumber`` yang deterministik dan aman dari nama file.

    Aturan:
    1. Ambil basename (hapus direktori baik ``/`` maupun ``\\``).
    2. Ambil stem (nama file tanpa ekstensi terakhir).
    3. Ganti karakter di luar ``[A-Za-z0-9._-]`` dengan ``_``, gabungkan ``_`` beruntun,
       dan pangkas ``._-`` di awal/akhir. Jika kosong, fallback ke ``upload``.
    4. Beri prefiks ``csv:`` dan potong hingga ``MAX_SUMBER_LEN`` (100 karakter).

    Contoh: ``comments_cleaned.csv`` -> ``csv:comments_cleaned`` (identik dengan skrip CLI).
    """
    normalized_path = (filename or "").replace("\\", "/")
    basename = Path(normalized_path).name
    stem = Path(basename).stem
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    sanitized = re.sub(r"_+", "_", sanitized).strip("._-")
    if not sanitized:
        sanitized = "upload"
    return f"csv:{sanitized}"[:MAX_SUMBER_LEN]


def build_external_key(sumber: str, csv_id: str) -> str:
    """Bangun natural idempotency key yang deterministik dan <= 120 karakter."""
    raw = f"{sumber.strip()}:{csv_id.strip()}"
    if len(raw) <= MAX_EXTERNAL_KEY_LEN:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    prefix = sumber.strip()[: MAX_EXTERNAL_KEY_LEN - 33]
    return f"{prefix}:{digest}"


def validate_csv_header(fieldnames: Sequence[str] | None) -> list[str]:
    """Validasi header CSV memuat seluruh kolom wajib.

    Mengembalikan daftar nama kolom ternormalisasi (lowercase, tanpa BOM/spasi).
    Melempar ``CsvImportValidationError`` bila header kosong atau ada kolom wajib yang hilang.
    """
    if not fieldnames:
        raise CsvImportValidationError(
            "Header CSV kosong atau tidak valid. "
            f"Kolom wajib: {', '.join(REQUIRED_CSV_COLUMNS)} (opsional: {', '.join(OPTIONAL_CSV_COLUMNS)})."
        )
    normalized = [
        (col or "").lstrip("\ufeff").strip().lower()
        for col in fieldnames
    ]
    header_set = {col for col in normalized if col}
    if not header_set:
        raise CsvImportValidationError(
            "Header CSV kosong atau tidak valid. "
            f"Kolom wajib: {', '.join(REQUIRED_CSV_COLUMNS)} (opsional: {', '.join(OPTIONAL_CSV_COLUMNS)})."
        )
    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in header_set]
    if missing:
        raise CsvImportValidationError(
            f"Kolom wajib CSV tidak ditemukan: {', '.join(missing)}. "
            f"Kolom wajib: {', '.join(REQUIRED_CSV_COLUMNS)} (opsional: {', '.join(OPTIONAL_CSV_COLUMNS)})."
        )
    return normalized


def validate_and_transform_row(
    row: dict[str, Any], sumber: str
) -> tuple[dict[str, Any] | None, str | None]:
    """Validasi satu baris CSV dan ubah ke payload siap INSERT.

    Kolom ``likes`` di-drop secara eksplisit.
    Mengembalikan ``(record, None)`` bila valid, atau ``(None, reason)`` bila dilewati.
    """
    csv_id = str(row.get("id") or "").strip()
    if not csv_id:
        return None, "missing_id"

    tanggal = _parse_date(row.get("timestamp"))
    if tanggal is None:
        return None, "invalid_date"

    raw_platform = str(row.get("platform") or "").strip()
    platform = _PLATFORM_CANONICAL.get(raw_platform.lower())
    if platform is None:
        return None, "unknown_platform"

    sentimen = map_sentiment(row.get("sentiment"))
    if sentimen is None:
        return None, "unknown_sentiment"

    topik = str(row.get("topic") or "").strip()
    if not topik:
        return None, "missing_topic"
    if len(topik) > MAX_TOPIK_LEN:
        return None, "topic_too_long"

    username_raw = str(row.get("username") or "").strip()
    username = username_raw[:MAX_USERNAME_LEN] if username_raw else None

    comment_raw = str(row.get("comment") or "").strip()
    isi_singkat = comment_raw or None

    sumber_clean = sumber.strip()[:MAX_SUMBER_LEN]
    external_key = build_external_key(sumber_clean, csv_id)

    return (
        {
            "sumber": sumber_clean,
            "platform": platform,
            "tanggal": tanggal,
            "sentimen": sentimen,
            "topik": topik,
            "username": username,
            "isi_singkat": isi_singkat,
            "external_key": external_key,
        },
        None,
    )


def decode_csv_bytes(raw_bytes: bytes) -> str:
    """Decode bytes file CSV ke teks UTF-8 (dukung BOM). Lempar CsvImportValidationError bila rusak."""
    if not raw_bytes:
        raise CsvImportValidationError("File CSV kosong (0 byte) tidak dapat diproses.")
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CsvImportValidationError(
            "Encoding file CSV tidak valid; gunakan UTF-8."
        ) from exc
    if not text.strip():
        raise CsvImportValidationError("File CSV kosong dan tidak memiliki header atau baris data.")
    return text


def import_komentar_csv_text(
    csv_text: str,
    sumber: str,
) -> dict[str, Any]:
    """Parse, validasi, dan import teks CSV komentar secara idempotent ke PostgreSQL.

    Validasi header dilakukan sebelum membuka transaksi DB sehingga kegagalan header
    tidak pernah menimbulkan import parsial.
    """
    if not csv_text or not csv_text.strip():
        raise CsvImportValidationError("File CSV kosong dan tidak memiliki header atau baris data.")

    source_label = (sumber or "csv:upload").strip()[:MAX_SUMBER_LEN] or "csv:upload"

    reader = csv.DictReader(io.StringIO(csv_text, newline=""))
    try:
        validate_csv_header(reader.fieldnames)

        valid_records: list[dict[str, Any]] = []
        invalid_reasons: Counter[str] = Counter()
        seen_topics: set[str] = set()
        total_rows = 0

        for raw_row in reader:
            total_rows += 1
            row = {
                k.lstrip("\ufeff").strip().lower(): v
                for k, v in raw_row.items()
                if k is not None
            }
            record, reason = validate_and_transform_row(row, source_label)
            if reason is not None or record is None:
                invalid_reasons[reason or "invalid_row"] += 1
                continue
            valid_records.append(record)
            seen_topics.add(record["topik"])
    except csv.Error as exc:
        raise CsvImportValidationError(f"Format CSV tidak valid: {exc}") from exc

    newly_registered_topics: list[str] = []
    inserted = 0
    skipped_duplicate = 0

    with get_write_connection() as conn:
        with conn.cursor() as cur:
            for topik in sorted(seen_topics):
                cur.execute(
                    "INSERT INTO topik_terdaftar (nama, scope, sumber) "
                    "VALUES (%s, 'komentar', 'import') "
                    "ON CONFLICT (nama) DO NOTHING",
                    (topik,),
                )
                if cur.rowcount == 1:
                    newly_registered_topics.append(topik)

            for rec in valid_records:
                cur.execute(
                    "INSERT INTO komentar_terklasifikasi "
                    "(sumber, platform, tanggal, sentimen, topik, username, isi_singkat, external_key) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (external_key) DO NOTHING",
                    (
                        rec["sumber"],
                        rec["platform"],
                        rec["tanggal"],
                        rec["sentimen"],
                        rec["topik"],
                        rec["username"],
                        rec["isi_singkat"],
                        rec["external_key"],
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                else:
                    skipped_duplicate += 1

            cur.execute("SELECT COUNT(*) FROM komentar_terklasifikasi")
            count_row = cur.fetchone()
            total_rows_after = int(count_row[0]) if count_row else 0
        conn.commit()

    skip_reasons = dict(invalid_reasons)
    if skipped_duplicate > 0:
        skip_reasons["duplicate"] = skipped_duplicate

    skipped_invalid = sum(invalid_reasons.values())
    skipped_total = skipped_invalid + skipped_duplicate

    return {
        "sumber": source_label,
        "dropped_columns": list(OPTIONAL_CSV_COLUMNS),
        "total_rows_read": total_rows,
        "valid_rows": len(valid_records),
        "inserted": inserted,
        "skipped": skipped_total,
        "skipped_duplicate": skipped_duplicate,
        "skipped_invalid": skipped_invalid,
        "skip_reasons": skip_reasons,
        "topics_seen": sorted(seen_topics),
        "newly_registered_topics": newly_registered_topics,
        "topics_newly_registered": len(newly_registered_topics),
        "total_rows_after": total_rows_after,
    }


def import_csv_to_postgres(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    sumber: str | None = None,
) -> dict[str, Any]:
    """Import komentar CSV dari path file secara idempotent ke PostgreSQL."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"File CSV tidak ditemukan: {path}")

    source_label = (
        sumber.strip()[:MAX_SUMBER_LEN]
        if sumber and sumber.strip()
        else derive_sumber_from_filename(path.name)
    )
    csv_text = decode_csv_bytes(path.read_bytes())
    result = import_komentar_csv_text(csv_text=csv_text, sumber=source_label)
    result["csv_path"] = str(path)
    return result
