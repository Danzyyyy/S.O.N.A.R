"""Skrip CLI import idempotent komentar CSV ke tabel operasional PostgreSQL S.O.N.A.R.

Cara pakai (di dalam container api):
    docker compose exec -T api python scripts/import_komentar_csv.py
    docker compose exec -T api python scripts/import_komentar_csv.py --csv data/processed/comments_cleaned.csv

Logika import inti berada di ``app/import_komentar.py`` dan dipakai bersama oleh
skrip ini serta endpoint upload UI ``POST /api/data-operasional/komentar/import``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Pastikan root repo ada di sys.path saat dijalankan sebagai skrip langsung.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.import_komentar import (  # noqa: E402, F401
    DEFAULT_CSV_PATH,
    MAX_EXTERNAL_KEY_LEN,
    MAX_SUMBER_LEN,
    MAX_TOPIK_LEN,
    MAX_USERNAME_LEN,
    REQUIRED_CSV_COLUMNS,
    SENTIMENT_MAP,
    CsvImportValidationError,
    build_external_key,
    derive_sumber_from_filename,
    import_csv_to_postgres,
    import_komentar_csv_text,
    map_sentiment,
    validate_and_transform_row,
    validate_csv_header,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import komentar CSV ke tabel operasional komentar_terklasifikasi secara idempotent."
    )
    parser.add_argument(
        "csv_pos",
        nargs="?",
        default=None,
        help=f"Path file CSV (opsional, default: {DEFAULT_CSV_PATH})",
    )
    parser.add_argument(
        "--csv",
        dest="csv_opt",
        default=None,
        help=f"Path file CSV (default: {DEFAULT_CSV_PATH})",
    )
    parser.add_argument(
        "--sumber",
        default=None,
        help="Nilai kolom sumber (default: csv:<nama_file_tanpa_ekstensi>)",
    )
    args = parser.parse_args(argv)
    csv_path = args.csv_opt or args.csv_pos or DEFAULT_CSV_PATH

    result = import_csv_to_postgres(csv_path=csv_path, sumber=args.sumber)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
