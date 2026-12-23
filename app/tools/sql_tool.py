"""Tool SQL terbatasi (whitelisted query-builder) untuk data operasional S.O.N.A.R (Modul 25).

Bukan free text-to-SQL: LLM hanya memilih parameter terstruktur dari whitelist
enum di ``SQL_TOOL_SCHEMA`` (tabel, mode, filter status/sentimen/topik/platform).
Kode Python memvalidasi ulang seluruh parameter terhadap whitelist sebelum
membuka koneksi, lalu menyusun query SQL tetap dengan placeholder ``%s``
(parameterized query). Koneksi memakai ``get_connection()`` dari ``app.db``
yang menggunakan role ``sonar_readonly`` (SELECT-only).
"""

import copy
import logging
from typing import Any

import psycopg

from app.db import get_connection

logger = logging.getLogger(__name__)

ALLOWED_TABLES = ("insiden", "komentar_terklasifikasi")
ALLOWED_MODES = (
    "hitung_per_status",
    "hitung_per_platform",
    "hitung_jumlah",
    "daftar_terbaru",
)
ALLOWED_STATUS = ("baru", "investigasi", "selesai", "ditutup")
ALLOWED_SENTIMEN = ("positif", "netral", "negatif")
ALLOWED_TOPIK = (
    "QRIS timeout",
    "QRIS double debit",
    "bug v2.4",
    "CS lambat",
    "lainnya",
)
ALLOWED_PLATFORM = (
    "YouTube",
    "Instagram",
    "TikTok",
    "X",
    "Facebook",
    "Play Store",
    "App Store",
)

_TABLE_SQL = {
    "insiden": "insiden",
    "komentar_terklasifikasi": "komentar_terklasifikasi",
}
_DATE_COLUMN_SQL = {
    "insiden": "tanggal_kejadian",
    "komentar_terklasifikasi": "tanggal",
}
_STATUS_CANONICAL = {v.lower(): v for v in ALLOWED_STATUS}
_SENTIMEN_CANONICAL = {v.lower(): v for v in ALLOWED_SENTIMEN}
_TOPIK_CANONICAL = {v.lower(): v for v in ALLOWED_TOPIK}
_PLATFORM_CANONICAL = {v.lower(): v for v in ALLOWED_PLATFORM}

_DEFAULT_LIMIT = 5
_MAX_ROWS = 10
_MAX_TEXT_CHARS = 160
_MAX_OUTPUT_CHARS = 1500

SQL_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "query_data_operasional",
        "description": (
            "Mengambil data operasional S.O.N.A.R dari database PostgreSQL "
            "(tabel 'insiden' dan 'komentar_terklasifikasi'). WAJIB digunakan "
            "untuk pertanyaan tentang JUMLAH, STATISTIK, STATUS PENANGANAN, "
            "PERBANDINGAN PLATFORM, atau DAFTAR TERBARU insiden/komentar "
            "operasional (contoh: berapa insiden berstatus baru, berapa "
            "komentar negatif soal QRIS timeout, platform mana paling banyak "
            "keluhan, insiden terbaru apa saja). JANGAN gunakan untuk "
            "pertanyaan prosedur, aturan, SLA, ambang eskalasi, atau kebijakan "
            "SOP — itu tugas tool cari_sop_insiden."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tabel": {
                    "type": "string",
                    "enum": list(ALLOWED_TABLES),
                    "description": (
                        "Tabel operasional yang diquery: 'insiden' untuk daftar "
                        "insiden dan status penanganannya; 'komentar_terklasifikasi' "
                        "untuk komentar netizen terklasifikasi per sentimen/topik."
                    ),
                },
                "mode": {
                    "type": "string",
                    "enum": list(ALLOWED_MODES),
                    "description": (
                        "hitung_per_status: hitung jumlah insiden per status_penanganan "
                        "(khusus tabel insiden). "
                        "hitung_per_platform: hitung jumlah baris per platform diurutkan "
                        "dari terbanyak. "
                        "hitung_jumlah: hitung total baris yang cocok dengan filter "
                        "(mis. komentar negatif topik QRIS timeout). "
                        "daftar_terbaru: ambil daftar baris terbaru (maks 10 baris)."
                    ),
                },
                "status_penanganan": {
                    "type": "string",
                    "enum": list(ALLOWED_STATUS),
                    "description": (
                        "Filter status penanganan insiden (opsional, khusus tabel insiden)."
                    ),
                },
                "sentimen": {
                    "type": "string",
                    "enum": list(ALLOWED_SENTIMEN),
                    "description": "Filter sentimen (opsional: positif, netral, negatif).",
                },
                "topik": {
                    "type": "string",
                    "enum": list(ALLOWED_TOPIK),
                    "description": "Filter topik insiden/komentar (opsional).",
                },
                "platform": {
                    "type": "string",
                    "enum": list(ALLOWED_PLATFORM),
                    "description": "Filter platform media sosial (opsional).",
                },
                "limit": {
                    "type": "integer",
                    "description": (
                        "Jumlah baris maksimum untuk mode daftar_terbaru "
                        "(opsional, default 5, maksimum 10)."
                    ),
                },
            },
            "required": ["tabel", "mode"],
        },
    },
}


def get_registered_topics(scope: str | None = None) -> tuple[str, ...]:
    """Baca daftar topik terdaftar dari tabel ``topik_terdaftar`` (role readonly).

    - ``scope == 'insiden'`` selalu mengembalikan ``ALLOWED_TOPIK`` (5 topik insiden
      bawaan yang tertutup oleh CHECK constraint database).
    - Untuk ``scope == 'komentar'`` atau ``None``: mengembalikan ``ALLOWED_TOPIK``
      UNION seluruh topik dari ``topik_terdaftar`` (urutan bawaan dulu, lalu
      topik tambahan terurut alfabet).
    - Fail-open: bila database/tabel tidak tersedia, fallback ke ``ALLOWED_TOPIK``.
    """
    if scope == "insiden":
        return ALLOWED_TOPIK

    merged: list[str] = list(ALLOWED_TOPIK)
    seen_lower = {t.lower() for t in merged}
    extras: list[str] = []
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                if scope == "komentar":
                    cur.execute(
                        "SELECT nama FROM topik_terdaftar "
                        "WHERE scope IN ('komentar', 'keduanya') "
                        "ORDER BY nama ASC"
                    )
                else:
                    cur.execute(
                        "SELECT nama FROM topik_terdaftar ORDER BY nama ASC"
                    )
                for (nama,) in cur.fetchall():
                    clean = str(nama or "").strip()
                    if clean and clean.lower() not in seen_lower:
                        seen_lower.add(clean.lower())
                        extras.append(clean)
    except psycopg.Error as exc:
        logger.warning(
            "Gagal membaca topik_terdaftar (%s); fallback ke ALLOWED_TOPIK.",
            type(exc).__name__,
        )
    return tuple(merged + extras)


def build_sql_tool_schema(
    allowed_topics: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Bangun salinan SQL_TOOL_SCHEMA dengan enum topik data-driven terbaru."""
    topics = (
        tuple(allowed_topics)
        if allowed_topics is not None
        else get_registered_topics()
    )
    schema = copy.deepcopy(SQL_TOOL_SCHEMA)
    schema["function"]["parameters"]["properties"]["topik"]["enum"] = list(topics)
    return schema


def _normalize_optional(
    value: Any,
    canonical_map: dict[str, str],
    field_name: str,
    allowed_values: tuple[str, ...],
) -> tuple[str | None, str | None]:
    """Validasi parameter opsional terhadap whitelist; kembalikan (nilai, error)."""
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, (
            f"Parameter '{field_name}' harus berupa teks. "
            f"Pilihan valid: {', '.join(allowed_values)}."
        )
    cleaned = value.strip()
    if not cleaned:
        return None, None
    matched = canonical_map.get(cleaned.lower())
    if matched is None:
        return None, (
            f"Nilai {field_name} '{cleaned}' tidak diizinkan/di luar whitelist. "
            f"Pilihan valid: {', '.join(allowed_values)}."
        )
    return matched, None


def _truncate(text: Any, max_len: int) -> str:
    raw = str(text or "").strip().replace("\n", " ")
    if len(raw) <= max_len:
        return raw
    return raw[:max_len].rstrip() + "..."


def _cap_output(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS].rstrip() + "\n... (hasil dipotong agar konteks tetap ringkas)"


def _build_where(
    tabel: str,
    status_penanganan: str | None,
    sentimen: str | None,
    topik: str | None,
    platform: str | None,
) -> tuple[str, list[Any]]:
    """Susun klausa WHERE hanya dari nama kolom tetap dengan placeholder %s."""
    clauses: list[str] = []
    params: list[Any] = []
    if status_penanganan is not None and tabel == "insiden":
        clauses.append("status_penanganan = %s")
        params.append(status_penanganan)
    if sentimen is not None:
        clauses.append("sentimen = %s")
        params.append(sentimen)
    if topik is not None:
        clauses.append("topik = %s")
        params.append(topik)
    if platform is not None:
        clauses.append("LOWER(platform) = LOWER(%s)")
        params.append(platform)
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _describe_filters(
    status_penanganan: str | None,
    sentimen: str | None,
    topik: str | None,
    platform: str | None,
) -> str:
    parts = []
    if status_penanganan:
        parts.append(f"status_penanganan={status_penanganan}")
    if sentimen:
        parts.append(f"sentimen={sentimen}")
    if topik:
        parts.append(f"topik={topik}")
    if platform:
        parts.append(f"platform={platform}")
    return ", ".join(parts) if parts else "tanpa filter"


def query_data_operasional(
    tabel: str,
    mode: str,
    status_penanganan: str | None = None,
    sentimen: str | None = None,
    topik: str | None = None,
    platform: str | None = None,
    limit: int | None = None,
    allowed_topics: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Jalankan query terbatasi ke database operasional lewat role sonar_readonly."""
    if not isinstance(tabel, str) or tabel.strip() not in _TABLE_SQL:
        return (
            f"Tabel '{tabel}' tidak dikenal atau tidak diizinkan. "
            f"Tabel yang diizinkan: {', '.join(ALLOWED_TABLES)}."
        )
    table_key = tabel.strip()
    table_sql = _TABLE_SQL[table_key]

    if not isinstance(mode, str) or mode.strip() not in ALLOWED_MODES:
        return (
            f"Mode '{mode}' tidak dikenal atau tidak diizinkan. "
            f"Mode yang diizinkan: {', '.join(ALLOWED_MODES)}."
        )
    mode_key = mode.strip()

    norm_status, err = _normalize_optional(
        status_penanganan, _STATUS_CANONICAL, "status_penanganan", ALLOWED_STATUS
    )
    if err:
        return err

    norm_sentimen, err = _normalize_optional(
        sentimen, _SENTIMEN_CANONICAL, "sentimen", ALLOWED_SENTIMEN
    )
    if err:
        return err

    if table_key == "insiden":
        effective_topics: tuple[str, ...] = ALLOWED_TOPIK
        topik_map = _TOPIK_CANONICAL
    else:
        if allowed_topics is not None:
            effective_topics = tuple(allowed_topics)
        elif (
            topik is None
            or (
                isinstance(topik, str)
                and (not topik.strip() or topik.strip().lower() in _TOPIK_CANONICAL)
            )
        ):
            effective_topics = ALLOWED_TOPIK
        else:
            effective_topics = get_registered_topics("komentar")
        topik_map = {v.lower(): v for v in effective_topics}

    norm_topik, err = _normalize_optional(
        topik, topik_map, "topik", effective_topics
    )
    if err:
        return err

    norm_platform, err = _normalize_optional(
        platform, _PLATFORM_CANONICAL, "platform", ALLOWED_PLATFORM
    )
    if err:
        return err

    if table_key == "komentar_terklasifikasi":
        if mode_key == "hitung_per_status":
            return (
                "Mode 'hitung_per_status' hanya berlaku untuk tabel 'insiden' "
                "(tabel 'komentar_terklasifikasi' tidak memiliki kolom status_penanganan). "
                "Gunakan tabel='insiden' atau mode 'hitung_jumlah'/'hitung_per_platform'/'daftar_terbaru'."
            )
        if norm_status is not None:
            return (
                "Filter 'status_penanganan' hanya berlaku untuk tabel 'insiden', "
                "bukan 'komentar_terklasifikasi'."
            )

    if limit is None:
        safe_limit = _DEFAULT_LIMIT
    elif isinstance(limit, bool) or not isinstance(limit, int):
        return f"Parameter 'limit' harus berupa bilangan bulat 1 sampai {_MAX_ROWS}."
    else:
        safe_limit = max(1, min(limit, _MAX_ROWS))

    where_sql, params = _build_where(
        table_key, norm_status, norm_sentimen, norm_topik, norm_platform
    )
    filter_desc = _describe_filters(
        norm_status, norm_sentimen, norm_topik, norm_platform
    )

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                if mode_key == "hitung_per_status":
                    sql = (
                        f"SELECT status_penanganan, COUNT(*) "
                        f"FROM {table_sql}{where_sql} "
                        f"GROUP BY status_penanganan "
                        f"ORDER BY COUNT(*) DESC, status_penanganan ASC "
                        f"LIMIT %s"
                    )  # noqa: S608 — table_sql dari whitelist _TABLE_SQL
                    cur.execute(sql, (*params, _MAX_ROWS))
                    rows = cur.fetchall()
                    if not rows:
                        return (
                            f"Data operasional tabel '{table_key}' ({filter_desc}): "
                            "0 baris ditemukan."
                        )
                    total = sum(int(c) for _, c in rows)
                    lines = [
                        f"Ringkasan jumlah per status_penanganan pada tabel '{table_key}' ({filter_desc}):",
                        *(f"- {status_val}: {count}" for status_val, count in rows),
                        f"Total: {total}",
                    ]
                    return _cap_output("\n".join(lines))

                if mode_key == "hitung_per_platform":
                    sql = (
                        f"SELECT platform, COUNT(*) "
                        f"FROM {table_sql}{where_sql} "
                        f"GROUP BY platform "
                        f"ORDER BY COUNT(*) DESC, platform ASC "
                        f"LIMIT %s"
                    )  # noqa: S608 — table_sql dari whitelist _TABLE_SQL
                    cur.execute(sql, (*params, _MAX_ROWS))
                    rows = cur.fetchall()
                    if not rows:
                        return (
                            f"Data operasional tabel '{table_key}' ({filter_desc}): "
                            "0 baris ditemukan."
                        )
                    total = sum(int(c) for _, c in rows)
                    lines = [
                        f"Ringkasan jumlah per platform pada tabel '{table_key}' ({filter_desc}):",
                        *(f"- {plat}: {count}" for plat, count in rows),
                        f"Total: {total}",
                    ]
                    return _cap_output("\n".join(lines))

                if mode_key == "hitung_jumlah":
                    sql = (
                        f"SELECT COUNT(*) FROM {table_sql}{where_sql}"
                    )  # noqa: S608 — table_sql dari whitelist _TABLE_SQL
                    cur.execute(sql, tuple(params))
                    row = cur.fetchone()
                    count = int(row[0]) if row else 0
                    return (
                        f"Jumlah data pada tabel '{table_key}' ({filter_desc}): {count}."
                    )

                if mode_key == "daftar_terbaru":
                    date_col = _DATE_COLUMN_SQL[table_key]
                    if table_key == "insiden":
                        sql = (
                            f"SELECT id, topik, platform, tanggal_kejadian, "
                            f"status_penanganan, sentimen, username, ringkasan "
                            f"FROM {table_sql}{where_sql} "
                            f"ORDER BY {date_col} DESC, id DESC LIMIT %s"
                        )  # noqa: S608 — table_sql & date_col dari whitelist
                        cur.execute(sql, (*params, safe_limit))
                        rows = cur.fetchall()
                        if not rows:
                            return (
                                f"Tidak ditemukan insiden terbaru ({filter_desc})."
                            )
                        lines = [
                            f"Daftar {len(rows)} insiden terbaru ({filter_desc}):"
                        ]
                        for r in rows:
                            row_id, r_topik, r_plat, r_tgl, r_status, r_sent, r_user, r_ring = r
                            lines.append(
                                f"- #{row_id} | tanggal={r_tgl} | topik={r_topik} | "
                                f"platform={r_plat} | status={r_status} | sentimen={r_sent} | "
                                f"username={r_user or '-'} | ringkasan={_truncate(r_ring, _MAX_TEXT_CHARS)}"
                            )
                        return _cap_output("\n".join(lines))

                    sql = (
                        f"SELECT id, sumber, platform, tanggal, sentimen, "
                        f"topik, username, isi_singkat "
                        f"FROM {table_sql}{where_sql} "
                        f"ORDER BY {date_col} DESC, id DESC LIMIT %s"
                    )  # noqa: S608 — table_sql & date_col dari whitelist
                    cur.execute(sql, (*params, safe_limit))
                    rows = cur.fetchall()
                    if not rows:
                        return (
                            f"Tidak ditemukan komentar terklasifikasi terbaru ({filter_desc})."
                        )
                    lines = [
                        f"Daftar {len(rows)} komentar terklasifikasi terbaru ({filter_desc}):"
                    ]
                    for r in rows:
                        row_id, r_sumber, r_plat, r_tgl, r_sent, r_topik, r_user, r_isi = r
                        lines.append(
                            f"- #{row_id} | tanggal={r_tgl} | topik={r_topik} | "
                            f"platform={r_plat} | sentimen={r_sent} | sumber={r_sumber} | "
                            f"username={r_user or '-'} | isi={_truncate(r_isi, _MAX_TEXT_CHARS)}"
                        )
                    return _cap_output("\n".join(lines))

                return f"Mode '{mode_key}' tidak dikenal."
    except psycopg.OperationalError:
        return "Tidak dapat terhubung ke database operasional saat ini."
    except psycopg.Error:
        return "Terjadi kesalahan saat membaca data operasional."
