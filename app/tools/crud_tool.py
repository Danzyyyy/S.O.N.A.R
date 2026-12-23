"""Tool CRUD data operasional dengan konfirmasi human-in-the-loop (Tahap C).

Prinsip keamanan:
- Memakai ulang konstanta whitelist dari ``app.tools.sql_tool`` (single source of truth).
- Bukan free text-to-SQL: hanya 6 aksi terstruktur (tambah/ubah/hapus untuk
  ``insiden`` dan ``komentar_terklasifikasi``) dengan query parameterized.
- Tool ``kelola_data_operasional`` TIDAK langsung menulis ke database.
  Tool hanya memvalidasi input, membaca baris saat ini (role ``sonar_readonly``)
  untuk aksi ubah/hapus, lalu membuat ``pending_action`` dengan token sekali pakai
  berkedaluwarsa singkat (default 5 menit) yang terikat pada payload persis itu.
- Eksekusi tulis hanya terjadi di ``confirm_crud_action`` setelah user klik Setuju
  di UI, memakai role ``sonar_writer`` (bukan admin/superuser).
- Penjaga prompt-injection: aksi tulis hanya boleh diajukan bila pesan terakhir
  user secara eksplisit memuat niat tambah/ubah/hapus.
"""

from __future__ import annotations

import copy
import re
import secrets
import threading
import time
import uuid
from datetime import date, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.db import get_connection, get_write_connection
from app.tools.sql_tool import (
    ALLOWED_PLATFORM,
    ALLOWED_SENTIMEN,
    ALLOWED_STATUS,
    ALLOWED_TOPIK,
    get_registered_topics,
)

ALLOWED_CRUD_ACTIONS = (
    "tambah_insiden",
    "ubah_insiden",
    "hapus_insiden",
    "tambah_komentar",
    "ubah_komentar",
    "hapus_komentar",
)

ACTION_LABELS = {
    "tambah_insiden": "Tambah Insiden",
    "ubah_insiden": "Ubah Insiden",
    "hapus_insiden": "Hapus Insiden (Permanen)",
    "tambah_komentar": "Tambah Komentar Terklasifikasi",
    "ubah_komentar": "Ubah Komentar Terklasifikasi",
    "hapus_komentar": "Hapus Komentar Terklasifikasi (Permanen)",
}

_ACTION_TABLE = {
    "tambah_insiden": "insiden",
    "ubah_insiden": "insiden",
    "hapus_insiden": "insiden",
    "tambah_komentar": "komentar_terklasifikasi",
    "ubah_komentar": "komentar_terklasifikasi",
    "hapus_komentar": "komentar_terklasifikasi",
}

_STATUS_CANONICAL = {v.lower(): v for v in ALLOWED_STATUS}
_SENTIMEN_CANONICAL = {v.lower(): v for v in ALLOWED_SENTIMEN}
_TOPIK_CANONICAL = {v.lower(): v for v in ALLOWED_TOPIK}
_PLATFORM_CANONICAL = {v.lower(): v for v in ALLOWED_PLATFORM}

DEFAULT_ACTION_TTL_SECONDS = 300

_WRITE_INTENT_RE = re.compile(
    r"\b("
    r"tambah(?:kan)?|buat(?:kan)?|catat(?:kan)?|simpan(?:kan)?|input|masukkan|rekam"
    r"|ubah(?:kan)?|update|edit|ganti(?:kan)?|perbarui|koreksi|revisi|set|jadikan"
    r"|hapus(?:kan)?|delete|buang|hilangkan|remove"
    r"|add|create"
    r")\b",
    re.IGNORECASE,
)

CRUD_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "kelola_data_operasional",
        "description": (
            "Mengajukan aksi tambah, ubah, atau hapus pada data operasional "
            "S.O.N.A.R (tabel 'insiden' atau 'komentar_terklasifikasi'). "
            "HANYA panggil tool ini bila user secara eksplisit meminta menambah, "
            "mengubah, atau menghapus data operasional. Tool ini TIDAK langsung "
            "mengeksekusi ke database — tool membuat usulan konfirmasi untuk "
            "disetujui atau dibatalkan oleh user di UI."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "aksi": {
                    "type": "string",
                    "enum": list(ALLOWED_CRUD_ACTIONS),
                    "description": (
                        "Jenis aksi CRUD: tambah_insiden, ubah_insiden, hapus_insiden, "
                        "tambah_komentar, ubah_komentar, atau hapus_komentar."
                    ),
                },
                "id": {
                    "type": "integer",
                    "description": (
                        "ID baris (bilangan bulat positif). Wajib untuk ubah_insiden, "
                        "hapus_insiden, ubah_komentar, dan hapus_komentar."
                    ),
                },
                "topik": {
                    "type": "string",
                    "enum": list(ALLOWED_TOPIK),
                    "description": "Topik insiden/komentar (wajib untuk tambah_*).",
                },
                "platform": {
                    "type": "string",
                    "enum": list(ALLOWED_PLATFORM),
                    "description": "Platform media sosial (wajib untuk tambah_*).",
                },
                "tanggal": {
                    "type": "string",
                    "description": (
                        "Tanggal format YYYY-MM-DD (tanggal_kejadian untuk insiden, "
                        "tanggal untuk komentar). Opsional; default hari ini saat tambah."
                    ),
                },
                "status_penanganan": {
                    "type": "string",
                    "enum": list(ALLOWED_STATUS),
                    "description": (
                        "Status penanganan insiden (khusus tabel insiden; default 'baru' saat tambah)."
                    ),
                },
                "sentimen": {
                    "type": "string",
                    "enum": list(ALLOWED_SENTIMEN),
                    "description": "Sentimen insiden/komentar (default 'negatif' saat tambah).",
                },
                "ringkasan": {
                    "type": "string",
                    "description": "Ringkasan singkat insiden (khusus tabel insiden).",
                },
                "username": {
                    "type": "string",
                    "description": "Username pelapor/komentator (opsional).",
                },
                "sumber": {
                    "type": "string",
                    "description": (
                        "ID/nama sumber postingan atau video (wajib untuk tambah_komentar)."
                    ),
                },
                "isi_singkat": {
                    "type": "string",
                    "description": "Kutipan singkat isi komentar (khusus tabel komentar).",
                },
            },
            "required": ["aksi"],
        },
    },
}


def build_crud_tool_schema(
    allowed_topics: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Bangun salinan CRUD_TOOL_SCHEMA dengan enum topik data-driven terbaru."""
    topics = (
        tuple(allowed_topics)
        if allowed_topics is not None
        else get_registered_topics()
    )
    schema = copy.deepcopy(CRUD_TOOL_SCHEMA)
    schema["function"]["parameters"]["properties"]["topik"]["enum"] = list(topics)
    schema["function"]["parameters"]["properties"]["topik"]["description"] = (
        "Topik insiden (hanya 5 topik insiden bawaan) atau komentar "
        "(seluruh topik terdaftar). Wajib untuk tambah_*."
    )
    return schema


class CrudActionError(RuntimeError):
    """Error terstruktur dengan HTTP status code bersih untuk endpoint konfirmasi."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _valid_date(value: str) -> bool:
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except (ValueError, TypeError):
        return False


def _normalize_enum(
    value: Any,
    canonical_map: dict[str, str],
    field_name: str,
    allowed: tuple[str, ...],
) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, (
            f"Field '{field_name}' harus berupa teks. Pilihan valid: {', '.join(allowed)}."
        )
    cleaned = value.strip()
    if not cleaned:
        return None, None
    matched = canonical_map.get(cleaned.lower())
    if matched is None:
        return None, (
            f"Nilai '{field_name}' = '{cleaned}' di luar whitelist. "
            f"Pilihan valid: {', '.join(allowed)}."
        )
    return matched, None


def _user_explicitly_requested_write(user_query: str) -> bool:
    if not user_query or not isinstance(user_query, str):
        return False
    return bool(_WRITE_INTENT_RE.search(user_query))


def _format_insiden_line(row: dict[str, Any]) -> str:
    return (
        f"Topik: {row.get('topik', '-')}\n"
        f"Platform: {row.get('platform', '-')} | Tanggal: {row.get('tanggal_kejadian', '-')}\n"
        f"Status: {row.get('status_penanganan', '-')} | Sentimen: {row.get('sentimen', '-')}\n"
        f"Ringkasan: {row.get('ringkasan') or '-'}\n"
        f"Username: {row.get('username') or '-'}"
    )


def _format_komentar_line(row: dict[str, Any]) -> str:
    return (
        f"Sumber: {row.get('sumber', '-')}\n"
        f"Platform: {row.get('platform', '-')} | Tanggal: {row.get('tanggal', '-')}\n"
        f"Topik: {row.get('topik', '-')} | Sentimen: {row.get('sentimen', '-')}\n"
        f"Username: {row.get('username') or '-'}\n"
        f"Isi singkat: {row.get('isi_singkat') or '-'}"
    )


def _format_diff(before: dict[str, Any], after: dict[str, Any], fields: tuple[str, ...]) -> str:
    lines = []
    for f in fields:
        old_val = before.get(f) or "-"
        new_val = after.get(f) or "-"
        if str(old_val) != str(new_val):
            lines.append(f"- {f}: {old_val} -> {new_val}")
    if not lines:
        return "(Tidak ada field yang berubah)"
    return "\n".join(lines)


class PendingActionStore:
    """Penyimpanan in-memory thread-safe untuk aksi CRUD menunggu konfirmasi user."""

    def __init__(self, ttl_seconds: int = DEFAULT_ACTION_TTL_SECONDS):
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    def _prune_locked(self, now: float) -> None:
        expired_ids = [
            aid
            for aid, item in self._items.items()
            if item["expires_at"] < now - 600
        ]
        for aid in expired_ids:
            self._items.pop(aid, None)

    def create(
        self,
        *,
        aksi: str,
        tabel: str,
        record_id: int | None,
        payload: dict[str, Any],
        summary: str,
        before: dict[str, Any] | None = None,
        after: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        ttl = self._ttl_seconds if ttl_seconds is None else int(ttl_seconds)
        action_id = uuid.uuid4().hex[:12]
        token = secrets.token_urlsafe(24)
        expires_at = ts + ttl
        entry = {
            "action_id": action_id,
            "token": token,
            "aksi": aksi,
            "label": ACTION_LABELS[aksi],
            "tabel": tabel,
            "record_id": record_id,
            "payload": dict(payload),
            "before": dict(before) if before else None,
            "after": dict(after) if after else None,
            "summary": summary,
            "status": "pending",
            "created_at": ts,
            "expires_at": expires_at,
            "ttl_seconds": ttl,
        }
        with self._lock:
            self._prune_locked(ts)
            self._items[action_id] = entry
        return self._public_view(entry)

    @staticmethod
    def _public_view(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "action_id": entry["action_id"],
            "token": entry["token"],
            "aksi": entry["aksi"],
            "label": entry["label"],
            "tabel": entry["tabel"],
            "record_id": entry["record_id"],
            "summary": entry["summary"],
            "before": entry["before"],
            "after": entry["after"],
            "expires_in_seconds": entry["ttl_seconds"],
            "is_destructive": entry["aksi"].startswith("hapus_"),
        }

    def claim_for_confirm(
        self, action_id: str, token: str, *, now: float | None = None
    ) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            entry = self._items.get(action_id)
            if entry is None:
                raise CrudActionError(
                    "Aksi konfirmasi tidak ditemukan atau sudah dibersihkan.",
                    status_code=404,
                )
            if not token or not secrets.compare_digest(str(token), entry["token"]):
                raise CrudActionError(
                    "Token konfirmasi tidak valid untuk aksi ini.",
                    status_code=403,
                )
            if entry["status"] != "pending":
                raise CrudActionError(
                    f"Aksi ini sudah berstatus '{entry['status']}' dan tidak bisa dipakai ulang.",
                    status_code=409,
                )
            if ts > entry["expires_at"]:
                entry["status"] = "expired"
                raise CrudActionError(
                    "Aksi konfirmasi sudah kedaluwarsa. Ajukan ulang permintaan Anda di chat.",
                    status_code=410,
                )
            entry["status"] = "confirmed"
            return dict(entry)

    def mark_cancelled(
        self, action_id: str, token: str, *, now: float | None = None
    ) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            entry = self._items.get(action_id)
            if entry is None:
                raise CrudActionError(
                    "Aksi konfirmasi tidak ditemukan.", status_code=404
                )
            if not token or not secrets.compare_digest(str(token), entry["token"]):
                raise CrudActionError(
                    "Token pembatalan tidak valid untuk aksi ini.",
                    status_code=403,
                )
            if entry["status"] != "pending":
                raise CrudActionError(
                    f"Aksi ini sudah berstatus '{entry['status']}'.",
                    status_code=409,
                )
            if ts > entry["expires_at"]:
                entry["status"] = "expired"
                raise CrudActionError(
                    "Aksi konfirmasi sudah kedaluwarsa.", status_code=410
                )
            entry["status"] = "cancelled"
            return dict(entry)


PENDING_ACTION_STORE = PendingActionStore()


def _fetch_row_by_id(tabel: str, record_id: int) -> dict[str, Any] | None:
    """Baca satu baris saat ini lewat role sonar_readonly."""
    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            if tabel == "insiden":
                cur.execute(
                    "SELECT id, topik, platform, tanggal_kejadian, status_penanganan, "
                    "sentimen, ringkasan, username FROM insiden WHERE id = %s",
                    (record_id,),
                )
                row = cur.fetchone()
                if row:
                    row["tanggal_kejadian"] = str(row["tanggal_kejadian"])
                return row
            cur.execute(
                "SELECT id, sumber, platform, tanggal, sentimen, topik, username, "
                "isi_singkat FROM komentar_terklasifikasi WHERE id = %s",
                (record_id,),
            )
            row = cur.fetchone()
            if row:
                row["tanggal"] = str(row["tanggal"])
            return row


def prepare_crud_action(
    *,
    aksi: str,
    user_query: str = "",
    id: Any = None,
    topik: Any = None,
    platform: Any = None,
    tanggal: Any = None,
    status_penanganan: Any = None,
    sentimen: Any = None,
    ringkasan: Any = None,
    username: Any = None,
    sumber: Any = None,
    isi_singkat: Any = None,
    store: PendingActionStore | None = None,
    ttl_seconds: int | None = None,
    allowed_topics: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Validasi dan siapkan pending_action tanpa menulis ke database."""
    target_store = store or PENDING_ACTION_STORE

    if not _user_explicitly_requested_write(user_query):
        return {
            "ok": False,
            "error": "no_explicit_write_intent",
            "message": (
                "Aksi tulis ditolak karena pesan terakhir pengguna tidak secara "
                "eksplisit meminta tambah, ubah, atau hapus data operasional."
            ),
        }

    if not isinstance(aksi, str) or aksi.strip() not in ALLOWED_CRUD_ACTIONS:
        return {
            "ok": False,
            "error": "invalid_action",
            "message": (
                f"Aksi '{aksi}' tidak diizinkan/di luar whitelist. "
                f"Pilihan valid: {', '.join(ALLOWED_CRUD_ACTIONS)}."
            ),
        }
    aksi_key = aksi.strip()
    tabel = _ACTION_TABLE[aksi_key]

    # Validasi enum sebelum membuka koneksi DB.
    # Topik insiden tetap tertutup (5 topik bawaan); komentar menerima seluruh topik terdaftar.
    if tabel == "insiden":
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

    norm_topik, err = _normalize_enum(topik, topik_map, "topik", effective_topics)
    if err:
        return {"ok": False, "error": "invalid_enum", "message": err}

    norm_platform, err = _normalize_enum(
        platform, _PLATFORM_CANONICAL, "platform", ALLOWED_PLATFORM
    )
    if err:
        return {"ok": False, "error": "invalid_enum", "message": err}

    norm_status, err = _normalize_enum(
        status_penanganan, _STATUS_CANONICAL, "status_penanganan", ALLOWED_STATUS
    )
    if err:
        return {"ok": False, "error": "invalid_enum", "message": err}

    norm_sentimen, err = _normalize_enum(
        sentimen, _SENTIMEN_CANONICAL, "sentimen", ALLOWED_SENTIMEN
    )
    if err:
        return {"ok": False, "error": "invalid_enum", "message": err}

    norm_tanggal: str | None = None
    if tanggal is not None and str(tanggal).strip():
        t_str = str(tanggal).strip()
        if not _valid_date(t_str):
            return {
                "ok": False,
                "error": "invalid_date",
                "message": f"Format tanggal '{t_str}' tidak valid; harus YYYY-MM-DD.",
            }
        norm_tanggal = t_str

    record_id: int | None = None
    if aksi_key.startswith(("ubah_", "hapus_")):
        if isinstance(id, bool) or not isinstance(id, int) or id <= 0:
            return {
                "ok": False,
                "error": "invalid_id",
                "message": "Field 'id' wajib berupa bilangan bulat positif untuk aksi ubah/hapus.",
            }
        record_id = id

    if tabel == "komentar_terklasifikasi" and norm_status is not None:
        return {
            "ok": False,
            "error": "invalid_field",
            "message": "Field 'status_penanganan' hanya berlaku untuk tabel 'insiden'.",
        }

    # --- TAMBAH INSIDEN ---
    if aksi_key == "tambah_insiden":
        if not norm_topik or not norm_platform:
            return {
                "ok": False,
                "error": "missing_required",
                "message": (
                    "Untuk tambah_insiden, field 'topik' dan 'platform' wajib diisi."
                ),
            }
        payload = {
            "topik": norm_topik,
            "platform": norm_platform,
            "tanggal_kejadian": norm_tanggal or date.today().isoformat(),
            "status_penanganan": norm_status or "baru",
            "sentimen": norm_sentimen or "negatif",
            "ringkasan": str(ringkasan).strip() if ringkasan is not None and str(ringkasan).strip() else None,
            "username": str(username).strip() if username is not None and str(username).strip() else None,
        }
        summary = "Menambahkan insiden baru:\n" + _format_insiden_line(payload)
        pending = target_store.create(
            aksi=aksi_key,
            tabel=tabel,
            record_id=None,
            payload=payload,
            summary=summary,
            after=payload,
            ttl_seconds=ttl_seconds,
        )
        return {"ok": True, "pending_action": pending, "message": summary}

    # --- TAMBAH KOMENTAR ---
    if aksi_key == "tambah_komentar":
        sumber_clean = str(sumber or "").strip()
        if not sumber_clean or not norm_topik or not norm_platform:
            return {
                "ok": False,
                "error": "missing_required",
                "message": (
                    "Untuk tambah_komentar, field 'sumber', 'topik', dan 'platform' wajib diisi."
                ),
            }
        payload = {
            "sumber": sumber_clean,
            "platform": norm_platform,
            "tanggal": norm_tanggal or date.today().isoformat(),
            "sentimen": norm_sentimen or "negatif",
            "topik": norm_topik,
            "username": str(username).strip() if username is not None and str(username).strip() else None,
            "isi_singkat": str(isi_singkat).strip() if isi_singkat is not None and str(isi_singkat).strip() else None,
        }
        summary = "Menambahkan komentar terklasifikasi baru:\n" + _format_komentar_line(payload)
        pending = target_store.create(
            aksi=aksi_key,
            tabel=tabel,
            record_id=None,
            payload=payload,
            summary=summary,
            after=payload,
            ttl_seconds=ttl_seconds,
        )
        return {"ok": True, "pending_action": pending, "message": summary}

    # --- UBAH / HAPUS: baca baris saat ini dulu via sonar_readonly ---
    try:
        current = _fetch_row_by_id(tabel, record_id)  # type: ignore[arg-type]
    except psycopg.Error:
        return {
            "ok": False,
            "error": "db_error",
            "message": "Database operasional tidak dapat diakses saat memeriksa data.",
        }

    if current is None:
        label_entitas = "Insiden" if tabel == "insiden" else "Komentar"
        return {
            "ok": False,
            "not_found": True,
            "error": "not_found",
            "message": f"{label_entitas} #{record_id} tidak ditemukan di database operasional.",
        }

    if aksi_key == "ubah_insiden":
        merged = {
            "topik": norm_topik or current["topik"],
            "platform": norm_platform or current["platform"],
            "tanggal_kejadian": norm_tanggal or current["tanggal_kejadian"],
            "status_penanganan": norm_status or current["status_penanganan"],
            "sentimen": norm_sentimen or current["sentimen"],
            "ringkasan": (
                str(ringkasan).strip() or None
                if ringkasan is not None
                else current["ringkasan"]
            ),
            "username": (
                str(username).strip() or None
                if username is not None
                else current["username"]
            ),
        }
        diff = _format_diff(
            current,
            merged,
            (
                "topik",
                "platform",
                "tanggal_kejadian",
                "status_penanganan",
                "sentimen",
                "ringkasan",
                "username",
            ),
        )
        summary = f"Mengubah Insiden #{record_id}:\n{diff}"
        pending = target_store.create(
            aksi=aksi_key,
            tabel=tabel,
            record_id=record_id,
            payload=merged,
            summary=summary,
            before=current,
            after=merged,
            ttl_seconds=ttl_seconds,
        )
        return {"ok": True, "pending_action": pending, "message": summary}

    if aksi_key == "ubah_komentar":
        sumber_val = (
            str(sumber).strip()
            if sumber is not None and str(sumber).strip()
            else current["sumber"]
        )
        merged = {
            "sumber": sumber_val,
            "platform": norm_platform or current["platform"],
            "tanggal": norm_tanggal or current["tanggal"],
            "sentimen": norm_sentimen or current["sentimen"],
            "topik": norm_topik or current["topik"],
            "username": (
                str(username).strip() or None
                if username is not None
                else current["username"]
            ),
            "isi_singkat": (
                str(isi_singkat).strip() or None
                if isi_singkat is not None
                else current["isi_singkat"]
            ),
        }
        diff = _format_diff(
            current,
            merged,
            ("sumber", "platform", "tanggal", "sentimen", "topik", "username", "isi_singkat"),
        )
        summary = f"Mengubah Komentar #{record_id}:\n{diff}"
        pending = target_store.create(
            aksi=aksi_key,
            tabel=tabel,
            record_id=record_id,
            payload=merged,
            summary=summary,
            before=current,
            after=merged,
            ttl_seconds=ttl_seconds,
        )
        return {"ok": True, "pending_action": pending, "message": summary}

    if aksi_key == "hapus_insiden":
        summary = (
            f"Menghapus permanen Insiden #{record_id}:\n"
            + _format_insiden_line(current)
        )
        pending = target_store.create(
            aksi=aksi_key,
            tabel=tabel,
            record_id=record_id,
            payload={"id": record_id},
            summary=summary,
            before=current,
            ttl_seconds=ttl_seconds,
        )
        return {"ok": True, "pending_action": pending, "message": summary}

    # hapus_komentar
    summary = (
        f"Menghapus permanen Komentar #{record_id}:\n"
        + _format_komentar_line(current)
    )
    pending = target_store.create(
        aksi=aksi_key,
        tabel=tabel,
        record_id=record_id,
        payload={"id": record_id},
        summary=summary,
        before=current,
        ttl_seconds=ttl_seconds,
    )
    return {"ok": True, "pending_action": pending, "message": summary}


def confirm_crud_action(
    action_id: str,
    token: str,
    *,
    store: PendingActionStore | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Eksekusi persis aksi yang disetujui user (sekali pakai, role sonar_writer)."""
    target_store = store or PENDING_ACTION_STORE
    entry = target_store.claim_for_confirm(action_id, token, now=now)
    aksi = entry["aksi"]
    tabel = entry["tabel"]
    record_id = entry["record_id"]
    p = entry["payload"]

    try:
        with get_write_connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                if aksi == "tambah_insiden":
                    cur.execute(
                        "INSERT INTO insiden (topik, platform, tanggal_kejadian, "
                        "status_penanganan, sentimen, ringkasan, username) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "RETURNING id, topik, platform, tanggal_kejadian, "
                        "status_penanganan, sentimen, ringkasan, username",
                        (
                            p["topik"],
                            p["platform"],
                            p["tanggal_kejadian"],
                            p["status_penanganan"],
                            p["sentimen"],
                            p.get("ringkasan"),
                            p.get("username"),
                        ),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    row["tanggal_kejadian"] = str(row["tanggal_kejadian"])
                    return {
                        "status": "executed",
                        "action_id": action_id,
                        "aksi": aksi,
                        "tabel": tabel,
                        "record_id": row["id"],
                        "data": row,
                        "summary": f"Insiden #{row['id']} ({row['topik']}, {row['platform']}, status {row['status_penanganan']}) berhasil ditambahkan.",
                    }

                if aksi == "ubah_insiden":
                    cur.execute(
                        "UPDATE insiden "
                        "SET topik = %s, platform = %s, tanggal_kejadian = %s, "
                        "status_penanganan = %s, sentimen = %s, ringkasan = %s, username = %s "
                        "WHERE id = %s "
                        "RETURNING id, topik, platform, tanggal_kejadian, "
                        "status_penanganan, sentimen, ringkasan, username",
                        (
                            p["topik"],
                            p["platform"],
                            p["tanggal_kejadian"],
                            p["status_penanganan"],
                            p["sentimen"],
                            p.get("ringkasan"),
                            p.get("username"),
                            record_id,
                        ),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    if not row:
                        raise CrudActionError(
                            f"Insiden #{record_id} sudah tidak ditemukan saat eksekusi.",
                            status_code=404,
                        )
                    row["tanggal_kejadian"] = str(row["tanggal_kejadian"])
                    return {
                        "status": "executed",
                        "action_id": action_id,
                        "aksi": aksi,
                        "tabel": tabel,
                        "record_id": row["id"],
                        "data": row,
                        "summary": f"Insiden #{row['id']} berhasil diperbarui (status: {row['status_penanganan']}, topik: {row['topik']}).",
                    }

                if aksi == "hapus_insiden":
                    cur.execute(
                        "DELETE FROM insiden WHERE id = %s "
                        "RETURNING id, topik, platform, tanggal_kejadian, status_penanganan, sentimen",
                        (record_id,),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    if not row:
                        raise CrudActionError(
                            f"Insiden #{record_id} sudah tidak ditemukan saat eksekusi.",
                            status_code=404,
                        )
                    row["tanggal_kejadian"] = str(row["tanggal_kejadian"])
                    return {
                        "status": "executed",
                        "action_id": action_id,
                        "aksi": aksi,
                        "tabel": tabel,
                        "record_id": row["id"],
                        "data": row,
                        "summary": f"Insiden #{row['id']} ({row['topik']}, {row['platform']}) berhasil dihapus permanen.",
                    }

                if aksi == "tambah_komentar":
                    cur.execute(
                        "INSERT INTO komentar_terklasifikasi (sumber, platform, tanggal, "
                        "sentimen, topik, username, isi_singkat) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                        "RETURNING id, sumber, platform, tanggal, sentimen, topik, username, isi_singkat",
                        (
                            p["sumber"],
                            p["platform"],
                            p["tanggal"],
                            p["sentimen"],
                            p["topik"],
                            p.get("username"),
                            p.get("isi_singkat"),
                        ),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    row["tanggal"] = str(row["tanggal"])
                    return {
                        "status": "executed",
                        "action_id": action_id,
                        "aksi": aksi,
                        "tabel": tabel,
                        "record_id": row["id"],
                        "data": row,
                        "summary": f"Komentar #{row['id']} ({row['sumber']}, {row['platform']}) berhasil ditambahkan.",
                    }

                if aksi == "ubah_komentar":
                    cur.execute(
                        "UPDATE komentar_terklasifikasi "
                        "SET sumber = %s, platform = %s, tanggal = %s, sentimen = %s, "
                        "topik = %s, username = %s, isi_singkat = %s "
                        "WHERE id = %s "
                        "RETURNING id, sumber, platform, tanggal, sentimen, topik, username, isi_singkat",
                        (
                            p["sumber"],
                            p["platform"],
                            p["tanggal"],
                            p["sentimen"],
                            p["topik"],
                            p.get("username"),
                            p.get("isi_singkat"),
                            record_id,
                        ),
                    )
                    row = cur.fetchone()
                    conn.commit()
                    if not row:
                        raise CrudActionError(
                            f"Komentar #{record_id} sudah tidak ditemukan saat eksekusi.",
                            status_code=404,
                        )
                    row["tanggal"] = str(row["tanggal"])
                    return {
                        "status": "executed",
                        "action_id": action_id,
                        "aksi": aksi,
                        "tabel": tabel,
                        "record_id": row["id"],
                        "data": row,
                        "summary": f"Komentar #{row['id']} berhasil diperbarui.",
                    }

                # hapus_komentar
                cur.execute(
                    "DELETE FROM komentar_terklasifikasi WHERE id = %s "
                    "RETURNING id, sumber, platform, tanggal, sentimen, topik",
                    (record_id,),
                )
                row = cur.fetchone()
                conn.commit()
                if not row:
                    raise CrudActionError(
                        f"Komentar #{record_id} sudah tidak ditemukan saat eksekusi.",
                        status_code=404,
                    )
                row["tanggal"] = str(row["tanggal"])
                return {
                    "status": "executed",
                    "action_id": action_id,
                    "aksi": aksi,
                    "tabel": tabel,
                    "record_id": row["id"],
                    "data": row,
                    "summary": f"Komentar #{row['id']} ({row['sumber']}, {row['platform']}) berhasil dihapus permanen.",
                }
    except CrudActionError:
        raise
    except psycopg.Error as exc:
        raise CrudActionError(
            f"Gagal mengeksekusi perubahan di database operasional ({type(exc).__name__}).",
            status_code=503,
        ) from exc


def cancel_crud_action(
    action_id: str,
    token: str,
    *,
    store: PendingActionStore | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Batalkan pending_action tanpa menyentuh database."""
    target_store = store or PENDING_ACTION_STORE
    entry = target_store.mark_cancelled(action_id, token, now=now)
    return {
        "status": "cancelled",
        "action_id": action_id,
        "aksi": entry["aksi"],
        "tabel": entry["tabel"],
        "record_id": entry["record_id"],
        "summary": f"Aksi '{entry['label']}' dibatalkan oleh pengguna. Tidak ada perubahan pada database.",
    }
