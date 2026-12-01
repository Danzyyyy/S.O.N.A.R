"""
Preprocessing komentar media sosial S.O.N.A.R — D-04.

Dipakai pipeline ingest komentar (ingest.py::ingest_csv_to_opensearch)
sebelum embedding: normalisasi slang dari D-03 diterapkan konsisten
di sini, bukan di file CSV.

Aturan (sesuai definisi D-04):
1. Lowercase.
2. Hapus URL.
3. Hapus emoji, rapatkan whitespace.
4. Ganti slang/singkatan memakai kamus D-03 dengan pencocokan kata
   utuh (word boundary) dan kunci terpanjang dulu, supaya "dgn"
   tidak kalah dengan "dg" dan "tpi" tidak kalah dengan "tp".

Yang sengaja TIDAK diubah:
- Kata ganti orang ("aku", "gw", "gue", "gua", "lu") dipertahankan
  apa adanya, supaya kutipan komentar tetap sesuai ucapan asli.
- Entri kamus yang memetakan kata ke dirinya sendiri ("jika"->"jika",
  "bisa"->"bisa", dst.) diabaikan saat kamus dimuat.

Chunking komentar panjang — D-05:
- Komentar <= 600 karakter dibiarkan utuh (satu dokumen).
- Komentar > 600 karakter dipecah per kalimat menjadi potongan
  maksimal 600 karakter; satu kalimat yang masih terlalu panjang
  dipotong per kata. Tanpa overlap (konsisten dengan chunking SOP).
"""

from __future__ import annotations

import json
import os
import re

# Kata ganti orang yang dipertahankan apa adanya (lihat docstring).
_PRONOUNS_KEEP = {"aku", "gw", "gue", "gua", "lu"}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emotikon
    "\U0001F300-\U0001F5FF"  # simbol & piktograf
    "\U0001F680-\U0001F6FF"  # transportasi & simbol
    "\U0001F1E0-\U0001F1FF"  # bendera
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def load_slang_dict(path: str | None = None) -> dict:
    """Muat kamus slang D-03, buang entri identitas dan kata ganti."""
    dict_path = path or os.getenv("SLANG_DICT_PATH", "data/slang_dict.json")
    with open(dict_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cleaned = {}
    for key, value in raw.items():
        k = str(key).strip().lower()
        v = str(value).strip().lower()
        if not k or not v:
            continue
        if k == v:
            continue
        if k in _PRONOUNS_KEEP:
            continue
        cleaned[k] = v
    return cleaned


def normalize_comment(text: str, slang_dict: dict) -> str:
    """Normalisasi satu komentar: lowercase, buang URL/emoji, ganti slang."""
    if text is None:
        return ""
    out = str(text).lower()
    out = _URL_RE.sub("", out)
    out = _EMOJI_RE.sub("", out)
    if slang_dict:
        keys = sorted(slang_dict.keys(), key=len, reverse=True)
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b"
        )
        out = pattern.sub(lambda m: slang_dict[m.group(1)], out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def split_long_comment(text: str, max_chars: int = 600) -> list:
    """Pecah komentar panjang menjadi potongan <= max_chars (D-05)."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks: list = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            piece = ""
            for word in sentence.split(" "):
                if piece and len(piece) + 1 + len(word) > max_chars:
                    chunks.append(piece)
                    piece = word
                else:
                    piece = (piece + " " + word).strip()
            if piece:
                chunks.append(piece)
            continue
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = (current + " " + sentence).strip() if current else sentence
    if current:
        chunks.append(current)
    return [c for c in chunks if c]
