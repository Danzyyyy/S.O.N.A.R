import json
import logging
import os
import re
from html import escape as html_escape
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.embeddings import embed_text
from app.ingest import ingest_knowledge_base
from app.reranker import Reranker
from app.vector_store import VectorStore
from app.preprocessing import load_slang_dict, normalize_comment
from psycopg.rows import dict_row

from app.db import get_connection, get_write_connection
from app.agent import (
    DEFAULT_MAX_TOOL_ROUNDS,
    SYSTEM_PROMPT_AGENT,
    AgentProviderError,
    build_agent,
)

logger = logging.getLogger(__name__)
# Fase 2a: log rute router harus terlihat di docker logs (root logger
# bawaan uvicorn menahan INFO, jadi pasang handler INFO di sini).
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
# Redam log library (httpx/opensearch) supaya docker logs tetap bisa dibaca.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("opensearch").setLevel(logging.WARNING)

# Normalisasi query (langkah setelah M18-M20): kamus slang D-04 dimuat
# sekali di level modul. Fail-open: kalau file kamus tidak ada, pakai
# dict kosong dan chat tetap jalan tanpa normalisasi.
# (Diletakkan setelah logger didefinisikan, bukan tepat setelah import,
# supaya logger.warning di except tidak NameError.)
QUERY_NORMALIZE_ENABLED = os.environ.get("QUERY_NORMALIZE_ENABLED", "true").lower() == "true"
try:
    _SLANG_DICT = load_slang_dict() if QUERY_NORMALIZE_ENABLED else {}
except Exception as _slang_err:
    logger.warning(f"Kamus slang gagal dimuat ({_slang_err}); lanjut tanpa normalisasi query.")
    _SLANG_DICT = {}


def normalize_query(query: str) -> str:
    """Normalisasi satu query chat dengan kamus slang D-04.

    Dipakai HANYA untuk retrieval (embedding, BM25, hybrid, rerank).
    Kembalikan query asli bila normalisasi mati atau kamus kosong.
    """
    if not QUERY_NORMALIZE_ENABLED or not _SLANG_DICT:
        return query
    if not query or not query.strip():
        return query
    normalized = normalize_comment(query, _SLANG_DICT)
    return normalized or query

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
# Gemini (saran dosen 15 Des 2026): provider generasi ALTERNATIF tier
# gratis di samping Ollama lokal (default tetap Ollama). Key HANYA dari
# environment (D:\PDS\.env -> docker-compose), tidak pernah ditulis di
# kode/log/respons. Embedding tetap Ollama nomic-embed-text lokal.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
GEMINI_BASE_URL = os.environ.get(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
).rstrip("/")
# Modul 21 — Observability Langfuse v2 self-hosted. Satu request chat =
# satu trace; retrieval/rerank/gerbang relevansi = span; pemanggilan LLM
# = generation. Penolakan deterministik tercatat TANPA generation,
# sebagai bukti pertanyaan di luar konteks tidak sampai ke model.
# Fail-open mutlak: key kosong, LANGFUSE_ENABLED=false, server Langfuse
# mati, atau SDK error tidak boleh menggagalkan jawaban chat. Key hanya
# dari environment (D:\PDS\.env -> docker-compose), dibuat user dari UI
# Langfuse localhost:3000, tidak pernah ditulis di kode/log/respons.
LANGFUSE_ENABLED = os.environ.get("LANGFUSE_ENABLED", "true").lower() == "true"
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
LANGFUSE_HOST = os.environ.get("LANGFUSE_HOST", "http://langfuse:3000").rstrip("/")
langfuse_client = None
if LANGFUSE_ENABLED and LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
    try:
        from langfuse import Langfuse

        langfuse_client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
            timeout=5,
            max_retries=1,
        )
        logger.info("Langfuse tracing aktif (host=%s).", LANGFUSE_HOST)
    except Exception as _lf_err:
        logger.warning(
            "Langfuse gagal diinisialisasi (%s); chat lanjut tanpa tracing.",
            type(_lf_err).__name__,
        )
        langfuse_client = None
elif LANGFUSE_ENABLED:
    logger.info(
        "Langfuse tracing nonaktif: LANGFUSE_PUBLIC_KEY/SECRET_KEY belum "
        "diatur di .env (buat dari UI localhost:3000). Chat tetap jalan."
    )


def _lf_trace(name: str, user_query: str, metadata: dict):
    """Buat trace Langfuse, atau None bila tracing nonaktif/gagal."""
    if langfuse_client is None:
        return None
    try:
        return langfuse_client.trace(
            name=name,
            input={"message": user_query},
            metadata=metadata,
            tags=["sonar", "module-21"],
        )
    except Exception as e:
        logger.warning("Langfuse trace gagal (%s); lanjut tanpa tracing.",
                       type(e).__name__)
        return None


def _lf_span(parent, name: str, span_input: dict | None = None):
    """Span di bawah trace/span induk, atau None bila tracing nonaktif."""
    if parent is None:
        return None
    try:
        return parent.span(name=name, input=span_input or {})
    except Exception as e:
        logger.warning("Langfuse span %s gagal (%s).", name, type(e).__name__)
        return None


def _lf_end(observation, output: dict | None = None,
            level: str | None = None) -> None:
    if observation is None:
        return
    try:
        kwargs = {}
        if output is not None:
            kwargs["output"] = output
        if level is not None:
            kwargs["level"] = level
        observation.end(**kwargs)
    except Exception as e:
        logger.warning("Langfuse end gagal (%s).", type(e).__name__)


def _lf_update(trace, output: dict | None = None,
               metadata: dict | None = None, level: str | None = None) -> None:
    if trace is None:
        return
    try:
        kwargs = {}
        if output is not None:
            kwargs["output"] = output
        if metadata is not None:
            kwargs["metadata"] = metadata
        if level is not None:
            kwargs["level"] = level
        trace.update(**kwargs)
    except Exception as e:
        logger.warning("Langfuse update gagal (%s).", type(e).__name__)


def _lf_generation(trace, name: str, model_id: str, provider: str,
                   messages: List[dict], temperature: float):
    """Generation untuk pemanggilan LLM, atau None bila nonaktif."""
    if trace is None:
        return None
    try:
        return trace.generation(
            name=name,
            model=model_id,
            input=messages,
            model_parameters={
                "temperature": temperature,
                "max_tokens": CHAT_MAX_TOKENS,
            },
            metadata={"provider": provider},
        )
    except Exception as e:
        logger.warning("Langfuse generation gagal (%s).", type(e).__name__)
        return None


def _lf_flush() -> None:
    if langfuse_client is None:
        return
    try:
        langfuse_client.flush()
    except Exception as e:
        logger.warning("Langfuse flush gagal (%s).", type(e).__name__)


def _lf_doc_summary(docs: List[dict], limit: int = 3) -> list:
    """Ringkasan chunk untuk trace: sumber + skor + cuplikan pendek.

    Sengaja bukan dokumen utuh supaya trace tetap ringan dibuka di UI.
    """
    summary = []
    for d in docs[:limit]:
        meta = d.get("metadata", {}) or {}
        summary.append({
            "kind": d.get("kind"),
            "source": meta.get("source") or d.get("id"),
            "score": round(float(d.get("score") or 0.0), 4),
            "rerank_score": (
                round(float(d["rerank_score"]), 6)
                if d.get("rerank_score") is not None else None
            ),
            "snippet": (d.get("text", "") or "")[:120],
        })
    return summary
OPENSEARCH_BASE_URL = os.getenv("OPENSEARCH_BASE_URL", "http://localhost:9200").rstrip("/")
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "knowledge-base")
OPENSEARCH_SOCIAL_INDEX = os.getenv("OPENSEARCH_SOCIAL_INDEX", "social-media-sentiments")
# RAG: SOP (kecil, presisi) + komentar medsos (bukti netizen). Skor di bawah
# RAG_MIN_SCORE dibuang (temuan Modul 15: skor 0.68-0.77 rapat, jadi filter
# longgar saja, jangan asal ambil top-k). Snippet SOP dipotong supaya prompt
# tidak membengkak: satu SOP utuh 15rb karakter bikin prompt ~3100 token dan
# Ollama CPU (~45 tok/detik) kehabisan timeout 60 detik di FastAPI.
RAG_TOP_K_SOP = 3
RAG_TOP_K_COMMENTS = 5
RAG_MIN_SCORE = 0.60
# Gerbang konteks ketat (catatan dosen 15 Des 2026): chunk hanya masuk
# konteks chat bila skor rerank cross-encoder >= ambang ini. Kalibrasi
# live 15 Des: Q05 SOP 0,996; slang QRIS sah 0,0025; presiden 0,000038;
# nasi goreng 0,000037; kasurcraft 0,00073. Ambang 0,001 memisahkan
# pertanyaan insiden sah dari pertanyaan di luar konteks dokumen.
# Kebocoran 15 Des sore: "gimana cara membuat website?" gerbang GAGAL
# (SOP teratas 0,000087) tetapi prompt NO_CONTEXT tetap dikirim ke LLM
# dan model menolak di kalimat pertama lalu melanjutkan jawaban umum.
# Varian "cara membuat website" malah LOLOS gerbang (SOP investigasi
# 0,0118, di atas slang QRIS sah 0,0025) walau chunk-nya tidak memuat
# kata "website"/"membuat" sama sekali. Karena itu: (a) gerbang gagal
# -> penolakan deterministik TANPA memanggil LLM; (b) skor marginal
# (< RAG_CONTEXT_HIGH_RERANK) wajib punya jangkar leksikal, yaitu kata
# isi pertanyaan muncul di chunk relevan (slang QRIS: "qris" ada di
# chunk QRIS; website: tidak ada jangkar -> ditolak deterministik).
RAG_CONTEXT_MIN_RERANK = 0.001
RAG_CONTEXT_HIGH_RERANK = 0.05
SNIPPET_MAX_CHARS = 1200
CONTEXT_MAX_CHARS = 7000
CHAT_TIMEOUT = 180.0
CHAT_MAX_TOKENS = 512
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
KNOWLEDGE_BASE_PATH = os.environ.get("KNOWLEDGE_BASE_PATH", "/app/knowledge-base")
UPLOAD_CSV_DIR = os.environ.get("UPLOAD_CSV_DIR", "data/uploads")
UPLOAD_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_SOP_EXTENSIONS = {".md", ".pdf", ".txt"}
ALLOWED_CSV_EXTENSIONS = {".csv"}
ALLOWED_UPLOAD_EXTENSIONS = ALLOWED_SOP_EXTENSIONS | ALLOWED_CSV_EXTENSIONS

app = FastAPI(
    title="S.O.N.A.R Social Media & Academic Chatbot API",
    description="REST API backend terhubung dengan Ollama LLM & OpenSearch Vector Store untuk analisis media sosial & asisten SOP akademik.",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MessageItem(BaseModel):
    role: str = Field(..., description="Role: 'user', 'assistant', atau 'system'")
    content: str = Field(..., description="Isi teks pesan")


class ChatRequest(BaseModel):
    message: Optional[str] = Field(default=None, description="Pesan atau pertanyaan dari pengguna")
    messages: Optional[List[MessageItem]] = Field(default=None, description="Daftar pesan percakapan")
    history: Optional[List[MessageItem]] = Field(default=[], description="Riwayat percakapan sebelumnya")
    temperature: Optional[float] = Field(default=0.2, ge=0.0, le=1.0, description="Kreativitas model LLM")
    model: Optional[str] = Field(default=None, description="Model generasi: nama model Ollama lokal, atau id model Gemini (mis. gemini-3.5-flash-lite)")
    # Modul 18/19: metode retrieval. "hybrid" (RRF BM25+vector) adalah default.
    # "bm25" leksikal tanpa embedding; "vector" k-NN semantik.
    search_method: Literal["vector", "bm25", "hybrid"] = "hybrid"
    # Modul 20: reranking cross-encoder, independen dari search_method.
    use_reranking: bool = True
    # Normalisasi query dengan kamus slang D-04 sebelum retrieval.
    # Default True; matikan (False) hanya untuk perbandingan evaluasi.
    normalize_query: bool = True
    # M14 grounding: matikan RAG per-request. False = lewati retrieval
    # sepenuhnya (tanpa embed/search) dan jawab dari pengetahuan umum.
    use_rag: bool = True


class ChatResponse(BaseModel):
    response: str
    model: str
    done: bool = True


class AgentChatRequest(BaseModel):
    """Kontrak endpoint agent M24.

    Retrieval tool sengaja tidak bisa diturunkan per-request: tool selalu
    memakai hybrid + reranking + normalisasi query seperti jalur chat final.
    """

    message: Optional[str] = Field(default=None, description="Pesan atau pertanyaan dari pengguna")
    messages: Optional[List[MessageItem]] = Field(default=None, description="Daftar pesan percakapan")
    history: Optional[List[MessageItem]] = Field(default=[], description="Riwayat percakapan sebelumnya")
    temperature: Optional[float] = Field(default=0.2, ge=0.0, le=1.0, description="Kreativitas model LLM")
    model: Optional[str] = Field(default=None, description="Nama model Ollama yang dipilih pengguna")


class AgentChatResponse(BaseModel):
    response: str
    model: str
    provider: str = "ollama"
    done: bool = True
    called_tools: List[str] = Field(default_factory=list)
    tool_rounds: int = 0
    force_answer_used: bool = False
    deterministic_refusal: bool = False
    tool_events: List[dict] = Field(default_factory=list)


class SearchQueryRequest(BaseModel):
    query: str = Field(..., description="Teks kueri pencarian semantik")
    k: Optional[int] = Field(default=3, ge=1, le=20, description="Jumlah dokumen teratas")
    index_name: Optional[str] = Field(default=None, description="Nama index OpenSearch")


class SearchHitItem(BaseModel):
    id: str
    score: float
    text: str
    metadata: dict = Field(default_factory=dict)


class SearchQueryResponse(BaseModel):
    query: str
    total: int
    results: List[SearchHitItem]


class UploadResponse(BaseModel):
    status: str
    filename: str
    saved_path: str
    file_type: str
    index_name: str
    documents_ingested: int
    chunks_ingested: int
    index_count_before: int
    index_count_after: int
    doc_id_prefix: Optional[str] = None
    failed_rows: List[dict] = Field(default_factory=list)


def _truncate(text: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n... (dipotong, dokumen lengkap ada di knowledge-base)"


# Modul 20 — Reranker (instance module-level, dimuat sekali saat api start).
# RERANK_ENABLED=false mematikan reranking di level server (kill-switch),
# menang di atas use_reranking per-request. Bila model gagal dimuat, api
# tetap jalan tanpa reranking (fail-open) dan mencatat warning.
RERANK_ENABLED = os.environ.get("RERANK_ENABLED", "true").lower() == "true"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")
reranker = None
if RERANK_ENABLED:
    try:
        reranker = Reranker(model_name=RERANK_MODEL)
    except Exception as _rerank_err:
        logger.warning(f"Reranker gagal dimuat ({_rerank_err}); lanjut tanpa reranking.")
        reranker = None


def retrieve_relevant_context(
    query: str,
    k_sop: int = RAG_TOP_K_SOP,
    k_comments: int = RAG_TOP_K_COMMENTS,
    min_score: float = RAG_MIN_SCORE,
    search_method: str = "vector",
    use_reranking: bool = False,
    normalize_query_flag: bool = True,
    trace=None,
) -> List[dict]:
    """Mengambil dokumen relevan dari OpenSearch untuk RAG context injection.

    Mencari di dua index sekaligus: SOP di ``knowledge-base`` dan komentar
    netizen di ``social-media-sentiments``. Setiap hasil ditandai ``kind`` =
    "sop" / "comment" dan skor di bawah ``min_score`` dibuang. Kalau satu
    index gagal, index lain tetap dipakai.

    Metode retrieval (Modul 18/19/20):
      - "vector": k-NN semantik (default sampai Modul 19).
      - "bm25": leksikal BM25, TANPA memanggil embed_text().
      - "hybrid": RRF atas BM25 + vector (Modul 19).
    Bila ``use_reranking`` True dan reranker tersedia (Modul 20), tiap index
    diambil pool 20 kandidat lalu di-rerank ke k masing-masing.
    """
    if not query or not query.strip():
        return []
    if search_method not in ("vector", "bm25", "hybrid"):
        raise ValueError(f"search_method tidak dikenal: {search_method!r}")
    # Normalisasi query: query ternormalisasi dipakai untuk SEMUA jalur
    # retrieval di bawah (embed, BM25, hybrid, rerank). Query asli
    # tetap dipakai pemanggil untuk prompt LLM dan router.
    retrieval_query = normalize_query(query) if normalize_query_flag else query
    query_vec = None
    if search_method != "bm25":
        try:
            query_vec = embed_text(retrieval_query, base_url=OLLAMA_BASE_URL, model=EMBED_MODEL)
        except Exception as e:
            logger.debug(f"Retrieval context fallback (Ollama tidak dapat diakses): {e}")
            return []
    do_rerank = bool(use_reranking) and reranker is not None
    results: List[dict] = []
    for index_name, k, kind in (
        (OPENSEARCH_INDEX, k_sop, "sop"),
        (OPENSEARCH_SOCIAL_INDEX, k_comments, "comment"),
    ):
        try:
            vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=index_name)
            pool = 20 if do_rerank else k
            if search_method == "bm25":
                hits = vs.search_bm25(retrieval_query, index_name=index_name, top_k=pool)
            elif search_method == "hybrid":
                hits = vs.search_hybrid(
                    retrieval_query, query_vec, index_name=index_name, top_k=pool
                )
            else:
                hits = vs.search(index_name, query_vec, k=pool)
            if do_rerank:
                # Span rerank per index (Modul 21): waktu aslinya terukur
                # di sini, bukan ditebak sesudah retrieval selesai.
                _rerank_span = _lf_span(trace, f"rerank_{kind}", {
                    "index": index_name,
                    "candidate_count": len(hits),
                    "top_k": k,
                    "model": RERANK_MODEL,
                })
                try:
                    hits = reranker.rerank(retrieval_query, hits, top_k=k)
                except Exception:
                    _lf_end(_rerank_span, output={"error": "rerank_failed"},
                            level="ERROR")
                    raise
                _lf_end(_rerank_span, output={
                    "returned_count": len(hits),
                    "top_rerank_score": (
                        round(float(hits[0]["rerank_score"]), 6)
                        if hits and hits[0].get("rerank_score") is not None
                        else None
                    ),
                })
            for h in hits:
                if float(h.get("score") or 0.0) < min_score:
                    continue
                h = dict(h)
                h["kind"] = kind
                h["text"] = _truncate(h.get("text", ""))
                results.append(h)
        except Exception as e:
            logger.debug(f"Retrieval {kind} gagal ({index_name}): {e}")
    return results


# M14 grounding (RAG Chain): tiga system prompt + label [source].
# - SYSTEM_PROMPT_RAG: jawab HANYA dari konteks yang diberikan.
# - SYSTEM_PROMPT_NO_CONTEXT: retrieval kosong/gagal -> jujur bilang
#   tidak ada data insiden yang relevan, jangan mengarang akar masalah.
# - SYSTEM_PROMPT_RAG_OFF: user sengaja mematikan RAG -> jawab dari
#   pengetahuan umum, jangan berpura-pura tahu detail SOP.
# top_k tetap seperti sekarang: SOP top 3, komentar top 5
# (RAG_TOP_K_SOP / RAG_TOP_K_COMMENTS), chunk-level, bukan dokumen.
SYSTEM_PROMPT_BASE = (
    "Anda adalah S.O.N.A.R AI, asisten analis media sosial dan komunikasi publik profesional. "
    "Berikan jawaban yang jelas, solutif, analitis, dan ramah menggunakan bahasa Indonesia yang baik."
)

SYSTEM_PROMPT_RAG = SYSTEM_PROMPT_BASE + (
    "\n\nMode RAG AKTIF - konteks ketat (WAJIB):\n"
    "- Jawab HANYA berdasarkan konteks referensi di bawah ini (SOP pendukung dan komentar media sosial). "
    "Pengetahuan umum Anda DILARANG dipakai, termasuk untuk fakta yang Anda ketahui seperti nama pejabat, "
    "resep masakan, atau pengetahuan umum lain di luar konteks.\n"
    "- Setiap fakta penting harus bisa ditelusuri ke sumbernya - sebutkan label [source] persis dari konteks "
    "saat menyampaikan fakta tersebut.\n"
    "- Jawablah dari konteks: periksa SELURUH konteks, cari angka, langkah, atau pernyataan yang menjawab "
    "pertanyaan, lalu sampaikan beserta label [source]-nya.\n"
    "- Bila setelah memeriksa seluruh konteks tidak ada bagian yang menjawab pertanyaan, jawab HANYA dengan "
    "penolakan jujur bahwa informasi tersebut tidak ada di dokumen/referensi yang tersedia di S.O.N.A.R. "
    "Jangan menjawab sebagian dari pengetahuan umum, jangan mengarang akar masalah, penyebab, angka, atau solusi.\n"
    "- Komentar media sosial adalah bukti netizen, bukan SOP resmi: bedakan dengan jelas antara apa kata SOP "
    "dan apa kata komentar. Sebutan sepintas di komentar bukan dasar untuk menjawab pertanyaan faktual umum.\n"
    "- Bila konteks berisi SOP dan komentar yang bertentangan, utamakan SOP dan sebutkan perbedaannya."
)

SYSTEM_PROMPT_NO_CONTEXT = SYSTEM_PROMPT_BASE + (
    "\n\nMode RAG AKTIF - konteks ketat (WAJIB): tidak ada dokumen yang relevan ditemukan di SOP maupun "
    "komentar media sosial untuk pertanyaan ini.\n"
    "Aturan (WAJIB):\n"
    "- Jawab HANYA dengan penolakan jujur, contoh: 'Maaf, informasi tersebut tidak ada di dokumen/referensi "
    "yang tersedia di S.O.N.A.R, jadi saya tidak bisa menjawabnya dalam mode RAG.'\n"
    "- DILARANG menjawab pertanyaan itu dari pengetahuan umum, termasuk nama pejabat, resep, atau fakta umum lain, "
    "walaupun Anda mengetahuinya.\n"
    "- Jangan mengarang akar masalah, penyebab, angka, isi SOP, atau langkah penanganan.\n"
    "- Boleh menambahkan satu kalimat arahan netral: matikan RAG untuk jawaban dari pengetahuan umum model, "
    "unggah dokumen terkait, atau ajukan pertanyaan insiden/SOP. Jangan memberi isi jawaban apa pun."
)

# Penolakan deterministik (perbaikan kebocoran 15 Des 2026): dikirim
# langsung oleh backend saat gerbang relevansi gagal, TANPA memanggil
# LLM, supaya model kecil tidak bisa menolak lalu melanjutkan jawaban
# pengetahuan umum. SYSTEM_PROMPT_NO_CONTEXT dipertahankan untuk
# harness evaluasi yang mengimpornya.
RAG_NO_CONTEXT_REPLY = (
    "Maaf, informasi tersebut tidak ada di dokumen/referensi yang "
    "tersedia di S.O.N.A.R, jadi saya tidak bisa menjawabnya dalam "
    "mode RAG. Matikan RAG untuk jawaban dari pengetahuan umum model, "
    "atau unggah dokumen terkait lalu tanyakan lagi."
)

SYSTEM_PROMPT_GREETING = SYSTEM_PROMPT_BASE + (
    "\n\nPengguna hanya menyapa. Balas sapaan dengan singkat dan ramah, lalu arahkan ke topik yang bisa "
    "dibantu: analisis insiden, SOP, dan sentimen media sosial. Jangan menyampaikan fakta apa pun."
)

SYSTEM_PROMPT_RAG_OFF = SYSTEM_PROMPT_BASE + (
    "\n\nMode pencarian dokumen internal sedang DIMATIKAN atas permintaan pengguna saat ini.\n"
    "Aturan (WAJIB):\n"
    "- Jawab berdasarkan pengetahuan umum saja.\n"
    "- Jangan berpura-pura tahu detail SOP, angka, atau kebijakan spesifik S.O.N.A.R - kamu tidak diberi konteks dokumen apa pun.\n"
    "- Bila relevan, ingatkan bahwa jawaban akan lebih akurat dan spesifik kalau mode pencarian dokumen dinyalakan kembali."
)


def _format_rag_context(docs: List[dict]) -> str:
    """Susun konteks RAG dengan label [source] per chunk.

    SOP: nama file sumber (metadata.source). Komentar: id dokumen
    (comment-<id> atau comment-<id>--NN) + platform/sentimen/topik.
    Dipakai chat_endpoint, chat_stream_endpoint, dan harness M22
    (app/run_evaluation.py) supaya format konteks selalu sama.
    """
    sop_docs = [d for d in docs if d.get("kind") == "sop"]
    comment_docs = [d for d in docs if d.get("kind") == "comment"]
    sections = []
    if sop_docs:
        snippets = []
        for i, d in enumerate(sop_docs, 1):
            src = d.get("metadata", {}).get("source", f"Dokumen #{i}")
            snippets.append(
                f"[source: {src} | skor {float(d.get('score') or 0):.2f}]\n{d.get('text', '')}"
            )
        sections.append("SOP pendukung:\n" + "\n\n".join(snippets))
    if comment_docs:
        snippets = []
        for i, d in enumerate(comment_docs, 1):
            m = d.get("metadata", {}) or {}
            doc_id = d.get("id") or m.get("id") or f"komentar #{i}"
            snippets.append(
                f"[source: {doc_id} | {m.get('platform', '?')} | {m.get('sentiment', '?')} | "
                f"{m.get('topic', '?')} | {m.get('likes', 0)} likes | "
                f"@{m.get('username', '?')}] {d.get('text', '')}"
            )
        sections.append(
            "Komentar media sosial (bukti netizen, jangan dikarang di luar ini):\n"
            + "\n".join(snippets)
        )
    rag_context = "\n\n".join(sections)
    if len(rag_context) > CONTEXT_MAX_CHARS:
        rag_context = rag_context[:CONTEXT_MAX_CHARS].rstrip() + "\n... (konteks dipotong)"
    return rag_context


_GREETING_RE = re.compile(
    r"^(halo|hai|hello|hi|hei|permisi|assalamualaikum|selamat\s+"
    r"(pagi|siang|sore|malam)|pagi|siang|sore|malam)"
    r"(\s+(kak|bang|mbak|mas|min|admin|sonar|s\.o\.n\.a\.r))?$"
)

_COMMENT_INTENT_RE = re.compile(
    r"\b(netizen|komentar|sentimen|warga|publik|media\s+sosial|medsos)\b"
)


def _is_greeting(query: str) -> bool:
    """Sapaan singkat murni (bukan pertanyaan faktual)."""
    normalized = re.sub(r"[^a-z\s.]", " ", (query or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip(" .")
    return bool(_GREETING_RE.match(normalized))


_QUERY_STOPWORDS = {
    "apa", "apakah", "bagaimana", "gimana", "kenapa", "mengapa", "kapan",
    "berapa", "siapa", "dimana", "cara", "tolong", "jelaskan", "sebutkan",
    "yang", "dan", "atau", "dari", "untuk", "pada", "dengan", "ini",
    "itu", "saya", "aku", "kamu", "anda", "tidak", "bisa", "ada",
    "adalah", "dalam", "saat", "ketika", "kalau", "jika", "dong",
    "sih", "kok", "lagi", "sudah", "belum", "akan", "harus", "perlu",
    "mau", "ingin", "tentang", "terkait", "soal", "mengenai",
    "berdasarkan", "menurut", "gak", "nggak", "ga", "yg", "di", "ke",
}


def _content_tokens(text: str) -> set:
    """Kata isi (bukan kata tanya/fungsi) dari teks, huruf kecil."""
    return {
        tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) >= 3 and tok not in _QUERY_STOPWORDS
    }


def _has_lexical_anchor(query: str, docs: List[dict]) -> bool:
    """True bila kata isi pertanyaan benar-benar muncul di chunk relevan.

    Skor rerank marginal saja tidak cukup: "cara membuat website"
    mendapat SOP investigasi 0,0118 padahal chunk-nya tidak memuat
    "website"/"membuat". Sebaliknya slang QRIS sah (0,0025) memuat
    "qris" di chunk QRIS. Kecocokan substring >= 4 huruf menangani
    imbuhan sederhana (bayar <-> pembayaran, buat <-> membuat).
    Pertanyaan tanpa kata isi (mis. tindak lanjut "kenapa begitu?")
    tidak dihukum oleh jangkar ini.
    """
    qtokens = _content_tokens(normalize_query(query))
    if not qtokens:
        return True
    for d in docs:
        ctokens = _content_tokens(d.get("text", ""))
        for q in qtokens:
            for c in ctokens:
                if q == c:
                    return True
                if len(q) >= 4 and len(c) >= 4 and (q in c or c in q):
                    return True
    return False


def _gate_passes(query: str, docs: List[dict]) -> bool:
    """Chunk relevan boleh jadi konteks: rerank sangat yakin, atau
    skor marginal dengan jangkar leksikal di chunk-nya."""
    if any(float(d.get("rerank_score") or 0.0) >= RAG_CONTEXT_HIGH_RERANK
           for d in docs):
        return True
    return _has_lexical_anchor(query, docs)


def _evaluate_relevance_gate(query: str, docs: List[dict]) -> dict:
    """Evaluasi gerbang relevansi yang sama dengan prepare_chat_grounding.

    Dipakai tool agent M24 supaya chunk yang diteruskan ke model agent
    memenuhi ambang rerank + jangkar leksikal yang persis sama dengan
    pipeline chat. Mengembalikan chunk terpilih hanya bila gerbang
    lolos; selain itu selected_docs kosong dan pemanggil wajib menolak
    deterministik tanpa generation tambahan.
    """
    if not docs:
        return {
            "gate_passed": False,
            "reason": "retrieval_empty",
            "top_rerank_score": None,
            "selected_docs": [],
        }
    has_rerank = any(d.get("rerank_score") is not None for d in docs)
    if has_rerank:
        relevant = [
            d for d in docs
            if float(d.get("rerank_score") or 0.0) >= RAG_CONTEXT_MIN_RERANK
        ]
    else:
        relevant = list(docs)
    sop_relevant = [d for d in relevant if d.get("kind") == "sop"]
    comment_relevant = [d for d in relevant if d.get("kind") == "comment"]
    comment_intent = bool(_COMMENT_INTENT_RE.search((query or "").lower()))
    top_rerank = max(
        (float(d["rerank_score"]) for d in docs
         if d.get("rerank_score") is not None),
        default=None,
    )
    if sop_relevant and _gate_passes(query, sop_relevant):
        selected = sop_relevant + comment_relevant
        passed, reason = True, "sop_relevant"
    elif comment_intent and comment_relevant and _gate_passes(
        query, comment_relevant
    ):
        selected = comment_relevant
        passed, reason = True, "comment_intent_relevant"
    else:
        selected, passed, reason = [], False, "gate_failed"
    return {
        "gate_passed": passed,
        "reason": reason,
        "top_rerank_score": (
            round(top_rerank, 6) if top_rerank is not None else None
        ),
        "selected_docs": selected,
    }


_REFUSAL_START_MARKERS = (
    "maaf, informasi tersebut tidak ada di dokumen",
    "informasi tersebut tidak ada di dokumen/referensi",
    "tidak ada di dokumen/referensi yang tersedia",
    "tidak memuat jawaban",
)


def _is_refusal_start(text: str) -> bool:
    """True bila jawaban model DIAWALI penolakan grounding.

    Pola kebocoran model kecil: menolak di kalimat pertama lalu
    melanjutkan jawaban pengetahuan umum. Bila pola ini terdeteksi
    pada jalur konteks RAG, seluruh jawaban diganti penolakan
    deterministik (lihat endpoint chat/stream).
    """
    head = (text or "").strip().lower()[:220]
    return any(marker in head for marker in _REFUSAL_START_MARKERS)


def prepare_chat_grounding(
    payload: ChatRequest, user_query: str, route_info: dict | None = None,
    trace=None,
) -> tuple[str, str, str | None]:
    """Tentukan system prompt + konteks RAG untuk satu pertanyaan chat.

    Mengembalikan (system_content, rag_context, deterministic_reply).
    Bila deterministic_reply tidak None, endpoint WAJIB membalas teks
    itu langsung TANPA memanggil LLM. Aturan catatan dosen 15 Des 2026
    (toggle RAG + konteks ketat + penolakan deterministik):
      - use_rag=False -> prompt RAG_OFF, retrieval TIDAK dipanggil,
        model menjawab bebas dari pengetahuan umumnya.
      - use_rag=True + sapaan murni -> prompt sapaan singkat.
      - use_rag=True selain itu -> retrieval SELALU dijalankan; tidak
        ada jalur DIRECT_CHAT/router yang membypass konteks.
      - Chunk hanya masuk konteks bila rerank_score >=
        RAG_CONTEXT_MIN_RERANK DAN (skor >= RAG_CONTEXT_HIGH_RERANK
        atau ada jangkar leksikal kata isi pertanyaan di chunk).
        Konteks dipakai bila ada chunk SOP yang lolos, atau pertanyaan
        eksplisit soal komentar/sentimen netizen dengan chunk komentar
        yang lolos. Selain itu -> penolakan deterministik
        RAG_NO_CONTEXT_REPLY tanpa LLM (perbaikan kebocoran website:
        prompt NO_CONTEXT ke LLM terbukti bisa bocor).
    route_info dipertahankan hanya untuk kompatibilitas pemanggil lama
    dan sengaja diabaikan. retrieve_relevant_context fail-open, jadi
    kegagalan index menghasilkan penolakan deterministik, bukan 500.
    """
    if not payload.use_rag:
        # RAG OFF: trace tetap tercatat di endpoint, tanpa span retrieval.
        _lf_update(trace, metadata={"rag_mode": "off"})
        return SYSTEM_PROMPT_RAG_OFF, "", None
    if not user_query or _is_greeting(user_query):
        _lf_update(trace, metadata={"rag_mode": "greeting"})
        return SYSTEM_PROMPT_GREETING, "", None
    _retrieval_span = _lf_span(trace, "retrieval", {
        "query": user_query,
        "normalized_query": (
            normalize_query(user_query) if payload.normalize_query
            else user_query
        ),
        "search_method": payload.search_method,
        "use_reranking": payload.use_reranking,
    })
    docs = retrieve_relevant_context(
        user_query,
        search_method=payload.search_method,
        use_reranking=payload.use_reranking,
        normalize_query_flag=payload.normalize_query,
        trace=_retrieval_span,
    )
    _lf_end(_retrieval_span, output={
        "candidate_count": len(docs),
        "sop_count": len([d for d in docs if d.get("kind") == "sop"]),
        "comment_count": len(
            [d for d in docs if d.get("kind") == "comment"]),
        "top_chunks": _lf_doc_summary(docs),
    })
    if not docs:
        logger.info(
            "RAG konteks ketat: retrieval kosong -> penolakan "
            "deterministik tanpa LLM (query=%r)", user_query,
        )
        _gate_span = _lf_span(trace, "relevance_gate", {
            "min_rerank": RAG_CONTEXT_MIN_RERANK,
            "high_rerank": RAG_CONTEXT_HIGH_RERANK,
            "candidate_count": 0,
        })
        _lf_end(_gate_span, output={
            "gate_passed": False,
            "reason": "retrieval_empty",
            "deterministic_refusal": True,
            "generation_called": False,
        })
        return SYSTEM_PROMPT_NO_CONTEXT, "", RAG_NO_CONTEXT_REPLY
    # Gerbang relevansi: saring rerank bila reranker benar-benar jalan.
    # Tanpa skor rerank (reranker mati/dimatikan per-request), semua
    # chunk dianggap kandidat tetapi tetap wajib jangkar leksikal,
    # supaya pertanyaan di luar konteks tetap ditolak deterministik.
    has_rerank = any(d.get("rerank_score") is not None for d in docs)
    if has_rerank:
        relevant = [
            d for d in docs
            if float(d.get("rerank_score") or 0.0) >= RAG_CONTEXT_MIN_RERANK
        ]
    else:
        relevant = list(docs)
    sop_relevant = [d for d in relevant if d.get("kind") == "sop"]
    comment_relevant = [d for d in relevant if d.get("kind") == "comment"]
    comment_intent = bool(_COMMENT_INTENT_RE.search(user_query.lower()))
    _gate_span = _lf_span(trace, "relevance_gate", {
        "min_rerank": RAG_CONTEXT_MIN_RERANK,
        "high_rerank": RAG_CONTEXT_HIGH_RERANK,
        "candidate_count": len(docs),
    })
    if sop_relevant and _gate_passes(user_query, sop_relevant):
        docs = sop_relevant + comment_relevant
        _gate_passed, _gate_reason = True, "sop_relevant"
    elif comment_intent and comment_relevant and _gate_passes(
        user_query, comment_relevant
    ):
        docs = comment_relevant
        _gate_passed, _gate_reason = True, "comment_intent_relevant"
    else:
        _gate_passed, _gate_reason = False, "gate_failed"
    _top_rerank = max(
        (float(d["rerank_score"]) for d in docs
         if d.get("rerank_score") is not None),
        default=None,
    )
    _lf_end(_gate_span, output={
        "has_rerank": has_rerank,
        "sop_relevant_count": len(sop_relevant),
        "comment_relevant_count": len(comment_relevant),
        "comment_intent": comment_intent,
        "top_rerank_score": (
            round(_top_rerank, 6) if _top_rerank is not None else None),
        "gate_passed": _gate_passed,
        "reason": _gate_reason,
        "deterministic_refusal": not _gate_passed,
        "generation_called": _gate_passed,
        "selected_chunks": _lf_doc_summary(docs) if _gate_passed else [],
    })
    if not _gate_passed:
        logger.info(
            "RAG konteks ketat: gerbang gagal -> penolakan deterministik "
            "tanpa LLM (query=%r, sop_relevan=%d, komentar_relevan=%d, "
            "intent_komentar=%s, rerank=%s)",
            user_query, len(sop_relevant), len(comment_relevant),
            comment_intent, has_rerank,
        )
        return SYSTEM_PROMPT_NO_CONTEXT, "", RAG_NO_CONTEXT_REPLY
    rag_context = _format_rag_context(docs)
    system_content = (
        SYSTEM_PROMPT_RAG
        + f"\n\nBerikut adalah konteks referensi / SOP pendukung yang relevan:\n{rag_context}\n\n"
        "Gunakan referensi di atas untuk memberikan jawaban yang akurat dan berbasis fakta."
    )
    return system_content, rag_context, None


def _append_source_footer(reply: str, rag_context: str) -> str:
    """Tambahkan label [source] deterministik bila model tidak mengutipnya.

    Label diambil dari konteks yang benar-benar dikirim ke model, bukan
    karangan. Dilewati bila jawaban sudah memuat [source], konteks kosong
    (RAG OFF/sapaan/no-context), atau jawaban berupa penolakan jujur.
    """
    if not reply or not rag_context or "[source" in reply.lower():
        return reply
    low = reply.lower()
    if "tidak ada di dokumen" in low or "tidak memuat jawaban" in low:
        return reply
    labels = []
    for label in re.findall(r"\[source: ([^|\]]+)", rag_context):
        label = label.strip()
        if label and label not in labels:
            labels.append(label)
    if not labels:
        return reply
    footer = ", ".join(f"[source: {label}]" for label in labels)
    return reply.rstrip() + f"\n\nSumber: {footer}"

# ---------------------------------------------------------------------
# Provider generasi: Ollama lokal (default) atau Gemini API (tier gratis)
# Integrasi Gemini memakai httpx yang sudah jadi dependensi, tanpa SDK
# tambahan: permukaan API-nya kecil (generateContent + stream SSE) dan
# laptop user berat, jadi hindari dependensi baru. Key dikirim via
# header x-goog-api-key (bukan query string) supaya tidak masuk log URL,
# dan pesan error disanitasi sebelum sampai UI/log.
# ---------------------------------------------------------------------

def _resolve_provider(selected_model: str) -> tuple[str, str]:
    """(provider, model_id). Model berawalan 'gemini' -> Gemini API;
    'gemini' polos -> GEMINI_MODEL dari env. Selain itu Ollama lokal."""
    name = (selected_model or "").strip()
    if name.lower() == "gemini":
        return "gemini", GEMINI_MODEL
    if name.lower().startswith("gemini"):
        return "gemini", name
    return "ollama", name or OLLAMA_MODEL


def _sanitize_gemini_error(status_code: int, body_text: str) -> str:
    """Pesan error Gemini Bahasa Indonesia, tanpa membocorkan key."""
    detail = ""
    try:
        detail = str(json.loads(body_text).get("error", {}).get("message", ""))
    except Exception:
        detail = ""
    # Buang pola yang mirip API key dari pesan apa pun sebelum ditampilkan.
    detail = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[disembunyikan]", detail)
    detail = re.sub(r"AQ\.[0-9A-Za-z_\-]{10,}", "[disembunyikan]", detail)
    if GEMINI_API_KEY and GEMINI_API_KEY in detail:
        detail = detail.replace(GEMINI_API_KEY, "[disembunyikan]")
    detail = detail.strip()[:300]
    if status_code == 429:
        base = ("Kuota gratis Gemini habis atau rate limit tercapai (429). "
                "Tunggu sebentar atau ganti model ke Ollama lokal.")
    elif status_code in (400, 401, 403):
        base = (f"Gemini menolak permintaan (HTTP {status_code}); "
                "API key mungkin tidak valid atau model tidak tersedia "
                "untuk key ini. Periksa GEMINI_API_KEY/GEMINI_MODEL di "
                ".env, atau ganti model ke Ollama lokal.")
    elif status_code == 404:
        base = (f"Model Gemini tidak ditemukan (HTTP 404). Periksa "
                f"GEMINI_MODEL (sekarang: {GEMINI_MODEL}), atau ganti "
                "model ke Ollama lokal.")
    else:
        base = (f"Gemini API error (HTTP {status_code}). "
                "Coba lagi atau ganti model ke Ollama lokal.")
    return base + (f" Detail: {detail}" if detail else "")


def _gemini_payload(messages: List[dict], temperature: float) -> dict:
    """Konversi messages gaya OpenAI/Ollama ke format Gemini.

    system -> systemInstruction; assistant -> role 'model'; pesan
    berurutan dengan role sama digabung supaya urutan contents valid.
    """
    system_parts = []
    contents = []
    for m in messages:
        role = m.get("role", "user")
        text = str(m.get("content") or "")
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
            continue
        grole = "model" if role == "assistant" else "user"
        if contents and contents[-1]["role"] == grole:
            contents[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            contents.append({"role": grole, "parts": [{"text": text}]})
    if not contents:
        contents = [{"role": "user", "parts": [{"text": ""}]}]
    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature if temperature is not None else 0.2,
            "maxOutputTokens": CHAT_MAX_TOKENS,
        },
    }
    if system_parts:
        payload["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_parts)}]
        }
    return payload


def _gemini_text(data: dict) -> str:
    parts = []
    for cand in data.get("candidates", []) or []:
        for part in (cand.get("content", {}) or {}).get("parts", []) or []:
            if part.get("text"):
                parts.append(part["text"])
    return "".join(parts)


def _require_gemini_key():
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=("Model Gemini dipilih tetapi GEMINI_API_KEY belum "
                    "diatur di D:\\PDS\\.env. Isi key dari Google AI "
                    "Studio lalu restart container api, atau ganti model "
                    "ke Ollama lokal."),
        )


async def _generate_reply(provider: str, model_id: str,
                          messages: List[dict], temperature: float) -> str:
    """Satu jawaban utuh dari provider terpilih (non-stream)."""
    if provider == "gemini":
        _require_gemini_key()
        url = f"{GEMINI_BASE_URL}/models/{model_id}:generateContent"
        try:
            async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
                res = await client.post(
                    url,
                    json=_gemini_payload(messages, temperature),
                    headers={"x-goog-api-key": GEMINI_API_KEY,
                             "Content-Type": "application/json"},
                )
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=503,
                detail=("Tidak dapat terhubung ke Gemini API "
                        f"({type(e).__name__}). Periksa koneksi internet "
                        "laptop, atau ganti model ke Ollama lokal."),
            )
        if res.status_code != 200:
            raise HTTPException(
                status_code=502,
                detail=_sanitize_gemini_error(res.status_code, res.text),
            )
        return _gemini_text(res.json())
    try:
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
            res = await client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": model_id,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": CHAT_MAX_TOKENS,
                    },
                },
            )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Tidak dapat terhubung ke Ollama di {OLLAMA_BASE_URL}: {str(e)}",
        )
    if res.status_code != 200:
        raise HTTPException(
            status_code=res.status_code,
            detail=f"Ollama API error: {res.text}",
        )
    return res.json().get("message", {}).get("content", "")


async def _stream_reply_chunks(provider: str, model_id: str,
                               messages: List[dict], temperature: float):
    """Generator potongan teks jawaban dari provider terpilih.

    Error dilempar sebagai HTTPException berdetail Bahasa Indonesia;
    pemanggil stream mengubahnya jadi event SSE {'error': ...}.
    """
    if provider == "gemini":
        _require_gemini_key()
        url = (f"{GEMINI_BASE_URL}/models/{model_id}"
               ":streamGenerateContent?alt=sse")
        try:
            async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
                async with client.stream(
                    "POST", url,
                    json=_gemini_payload(messages, temperature),
                    headers={"x-goog-api-key": GEMINI_API_KEY,
                             "Content-Type": "application/json"},
                ) as response:
                    if response.status_code != 200:
                        body = (await response.aread()).decode(
                            "utf-8", "replace")
                        raise HTTPException(
                            status_code=502,
                            detail=_sanitize_gemini_error(
                                response.status_code, body),
                        )
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            raw = line[5:].strip()
                            if not raw:
                                continue
                            try:
                                text = _gemini_text(json.loads(raw))
                            except Exception:
                                continue
                            if text:
                                yield text
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=503,
                detail=("Tidak dapat terhubung ke Gemini API "
                        f"({type(e).__name__}). Periksa koneksi internet "
                        "laptop, atau ganti model ke Ollama lokal."),
            )
        return
    try:
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
            async with client.stream(
                "POST", f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": model_id,
                    "messages": messages,
                    "stream": True,
                    "options": {
                        "temperature": temperature,
                        "num_predict": CHAT_MAX_TOKENS,
                    },
                },
            ) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode(
                        "utf-8", "replace")
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=f"Ollama API error: {body[:300]}",
                    )
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except Exception:
                        continue
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        yield text
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Tidak dapat terhubung ke Ollama di {OLLAMA_BASE_URL}: {str(e)}",
        )


@app.get("/health", tags=["Status"])
async def health_check():
    """Memeriksa status API, koneksi ke Ollama, dan OpenSearch."""
    ollama_status = "unreachable"
    available_models = []
    chat_models = []
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            res = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if res.status_code == 200:
                ollama_status = "connected"
                data = res.json()
                for m in data.get("models", []):
                    name = m.get("name", "")
                    available_models.append(name)
                    if "embed" not in name.lower():
                        chat_models.append(name)
    except Exception as e:
        ollama_status = f"error: {str(e)}"

    opensearch_status = "unreachable"
    try:
        vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_INDEX)
        h = vs.health()
        if h.get("status") in ("green", "yellow"):
            opensearch_status = f"connected ({h.get('status')})"
        else:
            opensearch_status = h.get("status", "unknown")
    except Exception as e:
        opensearch_status = f"error: {str(e)}"

    return {
        "status": "healthy",
        "ollama_base_url": OLLAMA_BASE_URL,
        "ollama_status": ollama_status,
        "opensearch_base_url": OPENSEARCH_BASE_URL,
        "opensearch_status": opensearch_status,
        "configured_model": OLLAMA_MODEL,
        "available_models": available_models,
        "chat_models": chat_models or ["llama3.2:3b", "qwen2.5:3b"],
        # Gemini: hanya status terkonfigurasi + nama model, TIDAK
        # pernah nilai key-nya.
        "gemini_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        # Modul 21: hanya status tracing, TIDAK pernah nilai key-nya.
        "langfuse_enabled": LANGFUSE_ENABLED,
        "langfuse_configured": langfuse_client is not None,
        "langfuse_host": LANGFUSE_HOST,
    }


@app.post("/api/search", response_model=SearchQueryResponse, tags=["Search"])
@app.get("/api/search", response_model=SearchQueryResponse, tags=["Search"])
async def search_endpoint(
    q: Optional[str] = None,
    query: Optional[str] = None,
    k: int = 3,
    payload: Optional[SearchQueryRequest] = None
):
    """Pencarian semantik k-NN langsung terhadap dokumen di OpenSearch."""
    search_query = None
    target_k = k
    target_index = OPENSEARCH_INDEX

    if payload:
        search_query = payload.query
        target_k = payload.k or k
        if payload.index_name:
            target_index = payload.index_name
    elif query:
        search_query = query
    elif q:
        search_query = q

    if not search_query:
        raise HTTPException(status_code=400, detail="Query parameter 'q' atau field 'query' wajib diisi.")

    try:
        vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=target_index)
        query_vec = embed_text(search_query, base_url=OLLAMA_BASE_URL, model=EMBED_MODEL)
        hits = vs.search(target_index, query_vec, k=target_k)
        formatted_hits = [
            SearchHitItem(
                id=h["id"],
                score=float(h.get("score") or 0.0),
                text=h.get("text", ""),
                metadata=h.get("metadata", {})
            )
            for h in hits
        ]
        return SearchQueryResponse(query=search_query, total=len(formatted_hits), results=formatted_hits)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Gagal melakukan pencarian di OpenSearch ({OPENSEARCH_BASE_URL}): {str(e)}"
        )


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_endpoint(payload: ChatRequest):
    """Mengirim pesan chat ke Ollama dengan RAG kontekstual dari OpenSearch."""
    # INVARIANT CHECK: messages kosong harus HTTP 400
    if not payload.message and not payload.messages:
        raise HTTPException(status_code=400, detail="messages kosong")
    if payload.messages is not None and len(payload.messages) == 0 and not payload.message:
        raise HTTPException(status_code=400, detail="messages kosong")

    messages = []
    selected_model = payload.model or OLLAMA_MODEL

    # Ekstraksi pertanyaan pengguna untuk retrieval
    user_query = ""
    if payload.message:
        user_query = payload.message
    elif payload.messages:
        for m in reversed(payload.messages):
            if m.role == "user" and m.content:
                user_query = m.content
                break

    # Modul 21: satu request = satu trace. Provider/model ditentukan di
    # awal supaya metadata trace akurat, termasuk untuk penolakan
    # deterministik yang tidak pernah sampai ke provider.
    _provider, _model_id = _resolve_provider(selected_model)
    _trace = _lf_trace("sonar_chat", user_query, {
        "use_rag": payload.use_rag,
        "provider": _provider,
        "model": _model_id,
        "search_method": payload.search_method,
        "use_reranking": payload.use_reranking,
        "normalize_query": payload.normalize_query,
        "endpoint": "/api/chat",
    })
    # Toggle RAG + konteks ketat (catatan dosen 15 Des 2026): tidak ada
    # router/DIRECT_CHAT lagi. use_rag=True selalu retrieval + grounding
    # ketat; use_rag=False melewati retrieval sepenuhnya. Gerbang
    # relevansi gagal -> penolakan deterministik tanpa memanggil LLM.
    system_content, _rag_context, _deterministic = prepare_chat_grounding(
        payload, user_query, trace=_trace
    )
    if _deterministic is not None:
        # Trace tercatat TANPA generation: bukti gerbang menghentikan
        # pertanyaan sebelum model dipanggil.
        _lf_update(_trace, output={
            "reply": _deterministic,
            "deterministic_refusal": True,
            "generation_called": False,
        })
        _lf_flush()
        return ChatResponse(
            response=_deterministic, model=selected_model, done=True
        )

    # Tambahkan system prompt
    messages.append({
        "role": "system",
        "content": system_content
    })

    # Tambahkan history
    if payload.history:
        for item in payload.history:
            messages.append({"role": item.role, "content": item.content})

    if payload.messages:
        for item in payload.messages:
            messages.append({"role": item.role, "content": item.content})
    elif payload.message:
        messages.append({"role": "user", "content": payload.message})

    # Provider generasi: Ollama lokal (default) atau Gemini API bila
    # model terpilih berawalan "gemini". Penolakan deterministik di atas
    # sudah kembali sebelum titik ini, jadi pertanyaan di luar konteks
    # tidak pernah sampai ke provider mana pun, termasuk Gemini.
    _generation = _lf_generation(
        _trace, "llm_generate", _model_id, _provider,
        messages, payload.temperature,
    )
    try:
        reply = await _generate_reply(
            _provider, _model_id, messages, payload.temperature
        )
    except HTTPException as e:
        _lf_end(_generation, output={"error": str(e.detail)}, level="ERROR")
        _lf_update(_trace, output={"error": str(e.detail)}, level="ERROR")
        _lf_flush()
        raise
    # Guard tolak-lalu-bocor: jawaban jalur konteks yang diawali
    # penolakan diganti penolakan deterministik seutuhnya.
    _refusal_guard = bool(_rag_context and _is_refusal_start(reply))
    if _refusal_guard:
        logger.info(
            "RAG konteks ketat: jawaban model diawali penolakan "
            "-> diganti penolakan deterministik (query=%r)",
            user_query,
        )
        reply = RAG_NO_CONTEXT_REPLY
    else:
        reply = _append_source_footer(reply, _rag_context)
    _lf_end(_generation, output={
        "reply": reply,
        "refusal_guard_applied": _refusal_guard,
    })
    _lf_update(_trace, output={
        "reply": reply,
        "deterministic_refusal": False,
        "generation_called": True,
        "refusal_guard_applied": _refusal_guard,
    })
    _lf_flush()
    return ChatResponse(response=reply, model=selected_model, done=True)


@app.post("/api/agent/chat", response_model=AgentChatResponse, tags=["Agent"])
def agent_chat_endpoint(payload: AgentChatRequest):
    """Chat agent LangGraph M24 dengan satu tool: cari_sop_insiden.

    Endpoint ini terpisah dari /api/chat dan /api/chat/stream supaya
    perilaku agent bisa dibandingkan berdampingan dengan jalur lama.
    Fungsi sync (bukan async) supaya FastAPI menjalankannya di threadpool;
    graph berisi panggilan model + reranking CPU yang blocking.

    Model mengikuti pilihan yang sama dengan jalur chat: nama model
    Ollama lokal, atau id Gemini untuk function calling via Gemini API.
    Satu request = satu trace Langfuse ``sonar_agent`` dengan generation
    per panggilan model dan span per eksekusi tool (checkpoint M24).
    Hasil tool melewati gerbang relevansi jalur chat; gerbang gagal
    berhenti sebagai penolakan deterministik tanpa generation tambahan.
    """
    if not payload.message and not payload.messages:
        raise HTTPException(status_code=400, detail="messages kosong")
    if payload.messages is not None and len(payload.messages) == 0 and not payload.message:
        raise HTTPException(status_code=400, detail="messages kosong")

    selected_model = payload.model or OLLAMA_MODEL
    provider, model_id = _resolve_provider(selected_model)
    user_query = payload.message or ""
    if not user_query and payload.messages:
        for item in reversed(payload.messages):
            if item.role == "user" and item.content:
                user_query = item.content
                break

    messages = [{"role": "system", "content": SYSTEM_PROMPT_AGENT}]
    if payload.history:
        for item in payload.history:
            messages.append({"role": item.role, "content": item.content})
    if payload.messages:
        for item in payload.messages:
            messages.append({"role": item.role, "content": item.content})
    elif payload.message:
        messages.append({"role": "user", "content": payload.message})

    trace = _lf_trace("sonar_agent", user_query, {
        "provider": provider,
        "model": model_id,
        "endpoint": "/api/agent/chat",
        "module": 24,
        "max_tool_rounds": DEFAULT_MAX_TOOL_ROUNDS,
    })

    agent = build_agent(
        ollama_base_url=OLLAMA_BASE_URL,
        model=model_id,
        provider=provider,
        gemini_base_url=GEMINI_BASE_URL,
        gemini_api_key=GEMINI_API_KEY,
        retrieve_context=retrieve_relevant_context,
        format_context=_format_rag_context,
        gate_evaluator=_evaluate_relevance_gate,
        refusal_text=RAG_NO_CONTEXT_REPLY,
        trace=trace,
        temperature=payload.temperature if payload.temperature is not None else 0.2,
        max_tokens=256,
        timeout=240.0,
        max_tool_rounds=DEFAULT_MAX_TOOL_ROUNDS,
    )

    try:
        final_state = agent.invoke(
            {
                "messages": messages,
                "tool_rounds": 0,
                "called_tools": [],
                "tool_events": [],
                "seen_tool_queries": [],
                "force_answer_used": False,
                "deterministic_refusal": False,
            },
            config={
                "recursion_limit": max(10, DEFAULT_MAX_TOOL_ROUNDS * 3 + 5),
            },
        )
    except AgentProviderError as e:
        _lf_update(trace, output={"error": str(e)}, level="ERROR")
        _lf_flush()
        raise HTTPException(status_code=e.status_code, detail=str(e))
    except httpx.RequestError as e:
        _lf_update(trace, output={"error": type(e).__name__}, level="ERROR")
        _lf_flush()
        raise HTTPException(
            status_code=503,
            detail=f"Tidak dapat terhubung ke Ollama di {OLLAMA_BASE_URL}: {str(e)}",
        )
    except httpx.HTTPStatusError as e:
        _lf_update(trace, output={"error": type(e).__name__}, level="ERROR")
        _lf_flush()
        raise HTTPException(
            status_code=502,
            detail=f"Ollama API error: {e.response.text}",
        )

    final_messages = final_state.get("messages") or []
    reply = ""
    for item in reversed(final_messages):
        if item.get("role") == "assistant":
            reply = str(item.get("content") or "").strip()
            break

    # Guard tolak-lalu-bocor + footer sumber, sama seperti jalur chat:
    # jawaban agent sesudah tool yang diawali penolakan diganti utuh,
    # dan label [source] ditambahkan deterministik bila model lupa.
    tool_events = final_state.get("tool_events") or []
    tool_context = "\n".join(
        str(item.get("content") or "")
        for item in final_messages
        if item.get("role") == "tool"
    )
    deterministic = bool(final_state.get("deterministic_refusal"))
    if reply and tool_events and not deterministic:
        if _is_refusal_start(reply):
            reply = RAG_NO_CONTEXT_REPLY
            deterministic = True
        else:
            reply = _append_source_footer(reply, tool_context)

    done = bool(reply)
    if not reply:
        reply = (
            "Model tidak menghasilkan jawaban final untuk pertanyaan ini. "
            "Silakan coba lagi atau gunakan jalur chat biasa."
        )

    _lf_update(trace, output={
        "reply": reply,
        "called_tools": final_state.get("called_tools") or [],
        "tool_rounds": int(final_state.get("tool_rounds") or 0),
        "force_answer_used": bool(final_state.get("force_answer_used")),
        "deterministic_refusal": deterministic,
        "generation_called": not deterministic,
    })
    _lf_flush()

    return AgentChatResponse(
        response=reply,
        model=model_id,
        provider=provider,
        done=done,
        called_tools=final_state.get("called_tools") or [],
        tool_rounds=int(final_state.get("tool_rounds") or 0),
        force_answer_used=bool(final_state.get("force_answer_used")),
        deterministic_refusal=deterministic,
        tool_events=tool_events,
    )


@app.post("/api/chat/stream", tags=["Chat"])
@app.post("/chat/stream", tags=["Chat"])
async def chat_stream_endpoint(payload: ChatRequest):
    """Streaming respons chat dari Ollama secara real-time via Server-Sent Events (SSE)."""
    # INVARIANT CHECK: messages kosong harus HTTP 400
    if not payload.message and not payload.messages:
        raise HTTPException(status_code=400, detail="messages kosong")
    if payload.messages is not None and len(payload.messages) == 0 and not payload.message:
        raise HTTPException(status_code=400, detail="messages kosong")

    messages = []
    selected_model = payload.model or OLLAMA_MODEL

    # Ekstraksi pertanyaan pengguna untuk retrieval
    user_query = ""
    if payload.message:
        user_query = payload.message
    elif payload.messages:
        for m in reversed(payload.messages):
            if m.role == "user" and m.content:
                user_query = m.content
                break

    # Modul 21: satu request stream = satu trace. Span retrieval/rerank/
    # gerbang selesai sebelum token pertama; generation ditutup di dalam
    # generator sesudah token terakhir (pola modul), bukan di badan
    # endpoint yang sudah return duluan.
    _provider, _model_id = _resolve_provider(selected_model)
    _trace = _lf_trace("sonar_chat_stream", user_query, {
        "use_rag": payload.use_rag,
        "provider": _provider,
        "model": _model_id,
        "search_method": payload.search_method,
        "use_reranking": payload.use_reranking,
        "normalize_query": payload.normalize_query,
        "endpoint": "/api/chat/stream",
    })
    # Toggle RAG + konteks ketat (catatan dosen 15 Des 2026): tidak ada
    # router/DIRECT_CHAT lagi. use_rag=True selalu retrieval + grounding
    # ketat; use_rag=False melewati retrieval sepenuhnya. Gerbang
    # relevansi gagal -> penolakan deterministik sebagai jawaban utuh,
    # tanpa memanggil LLM.
    system_content, _rag_context, _deterministic = prepare_chat_grounding(
        payload, user_query, trace=_trace
    )
    if _deterministic is not None:
        async def deterministic_generator():
            try:
                yield f"data: {json.dumps({'content': _deterministic})}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
            finally:
                # Tanpa generation: gerbang menghentikan pertanyaan
                # sebelum model dipanggil.
                _lf_update(_trace, output={
                    "reply": _deterministic,
                    "deterministic_refusal": True,
                    "generation_called": False,
                })
                _lf_flush()

        return StreamingResponse(
            deterministic_generator(), media_type="text/event-stream"
        )

    messages.append({
        "role": "system",
        "content": system_content
    })
    if payload.history:
        for item in payload.history:
            messages.append({"role": item.role, "content": item.content})
    if payload.messages:
        for item in payload.messages:
            messages.append({"role": item.role, "content": item.content})
    elif payload.message:
        messages.append({"role": "user", "content": payload.message})

    async def event_generator():
        accumulated = ""
        final_reply = ""
        error_message = None
        refusal_guard_applied = False
        # Guard tolak-lalu-bocor jalur konteks: tahan potongan awal
        # jawaban sampai cukup untuk memutuskan apakah model membuka
        # dengan penolakan. Bila ya, buang seluruh keluaran model dan
        # kirim penolakan deterministik saja. Jawaban normal diteruskan
        # sesudah buffer awal lolos pemeriksaan.
        guard_buffer = ""
        guard_decided = not _rag_context
        # Provider generasi: Ollama lokal (default) atau Gemini API.
        # Penolakan deterministik sudah kembali sebelum generator ini,
        # jadi pertanyaan di luar konteks tidak sampai ke Gemini.
        # Generation dibuat DI DALAM generator (Modul 21) dan ditutup di
        # finally sesudah token terakhir / saat stream terputus.
        _generation = _lf_generation(
            _trace, "llm_generate_stream", _model_id, _provider,
            messages, payload.temperature,
        )
        try:
            async for text_chunk in _stream_reply_chunks(
                _provider, _model_id, messages, payload.temperature
            ):
                accumulated += text_chunk
                if guard_decided:
                    yield f"data: {json.dumps({'content': text_chunk})}\n\n"
                else:
                    guard_buffer += text_chunk
                    head = guard_buffer.strip()
                    if _is_refusal_start(head):
                        logger.info(
                            "RAG konteks ketat: stream diawali penolakan "
                            "-> penolakan deterministik (query=%r)",
                            user_query,
                        )
                        refusal_guard_applied = True
                        final_reply = RAG_NO_CONTEXT_REPLY
                        yield f"data: {json.dumps({'content': RAG_NO_CONTEXT_REPLY})}\n\n"
                        yield f"data: {json.dumps({'done': True})}\n\n"
                        return
                    if len(head) >= 220 or (
                        len(head) >= 40 and head[-1] in ".!?\n"
                    ):
                        guard_decided = True
                        yield f"data: {json.dumps({'content': guard_buffer})}\n\n"
                        guard_buffer = ""
            if not guard_decided and guard_buffer:
                if _is_refusal_start(guard_buffer):
                    refusal_guard_applied = True
                    final_reply = RAG_NO_CONTEXT_REPLY
                    yield f"data: {json.dumps({'content': RAG_NO_CONTEXT_REPLY})}\n\n"
                    yield f"data: {json.dumps({'done': True})}\n\n"
                    return
                yield f"data: {json.dumps({'content': guard_buffer})}\n\n"
                guard_buffer = ""
            footer_reply = _append_source_footer(accumulated, _rag_context)
            final_reply = footer_reply
            if footer_reply != accumulated:
                yield f"data: {json.dumps({'content': footer_reply[len(accumulated):]})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except HTTPException as e:
            error_message = str(e.detail)
            yield f"data: {json.dumps({'error': error_message})}\n\n"
        except Exception as e:
            error_message = str(e)
            yield f"data: {json.dumps({'error': error_message})}\n\n"
        finally:
            # Modul 21: generation + trace ditutup di dalam generator,
            # sesudah token terakhir terkirim (atau stream terputus),
            # lalu flush supaya trace tidak hilang di buffer SDK.
            _reply_out = final_reply or accumulated
            if error_message:
                _lf_end(_generation, output={"error": error_message},
                        level="ERROR")
                _lf_update(_trace, output={"error": error_message},
                           level="ERROR")
            else:
                _lf_end(_generation, output={
                    "reply": _reply_out,
                    "refusal_guard_applied": refusal_guard_applied,
                })
                _lf_update(_trace, output={
                    "reply": _reply_out,
                    "deterministic_refusal": False,
                    "generation_called": True,
                    "refusal_guard_applied": refusal_guard_applied,
                })
            _lf_flush()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _slugify_filename(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return slug or "upload"


@app.post("/api/upload", response_model=UploadResponse, tags=["Upload"])
async def upload_file(file: UploadFile = File(...)):
    """
    Upload satu file SOP (.md, .pdf, .txt) atau dataset komentar (.csv)
    dan langsung memasukkannya ke pipeline ingest OpenSearch.
    """
    raw_filename = (file.filename or "").strip()
    safe_filename = os.path.basename(raw_filename)
    if not safe_filename:
        raise HTTPException(status_code=400, detail="Nama file tidak valid atau kosong.")

    ext = os.path.splitext(safe_filename)[1].lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Ekstensi file '{ext or '(tanpa ekstensi)'}' tidak didukung. "
                f"Hanya menerima file: .md, .pdf, .txt, dan .csv."
            ),
        )

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="File kosong (0 byte) tidak dapat diproses.")

    if len(content) > UPLOAD_MAX_BYTES:
        size_mb = len(content) / (1024 * 1024)
        raise HTTPException(
            status_code=400,
            detail=f"Ukuran file ({size_mb:.2f} MB) melebihi batas maksimal 10 MB.",
        )

    # Routing berdasarkan ekstensi
    if ext in ALLOWED_SOP_EXTENSIONS:
        os.makedirs(KNOWLEDGE_BASE_PATH, exist_ok=True)
        saved_path = os.path.join(KNOWLEDGE_BASE_PATH, safe_filename)
        with open(saved_path, "wb") as out_f:
            out_f.write(content)

        vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_INDEX)
        vs.ensure_index(index_name=OPENSEARCH_INDEX)
        count_before = vs.count(index_name=OPENSEARCH_INDEX)

        failed_rows: List[dict] = []
        chunks_ingested = ingest_knowledge_base(
            file_path=saved_path,
            vector_store=vs,
            base_url=OLLAMA_BASE_URL,
            embed_model=EMBED_MODEL,
            index_name=OPENSEARCH_INDEX,
            errors=failed_rows,
        )
        count_after = vs.count(index_name=OPENSEARCH_INDEX)
        documents_ingested = 1 if chunks_ingested > 0 else 0

        return UploadResponse(
            status="success" if chunks_ingested > 0 else "partial_or_empty",
            filename=safe_filename,
            saved_path=saved_path,
            file_type="sop",
            index_name=OPENSEARCH_INDEX,
            documents_ingested=documents_ingested,
            chunks_ingested=chunks_ingested,
            index_count_before=count_before,
            index_count_after=count_after,
            doc_id_prefix=None,
            failed_rows=failed_rows,
        )

    # CSV upload
    from ingest import (
        REQUIRED_CSV_COLUMNS,
        ingest_csv_to_opensearch,
        validate_csv_columns,
    )

    os.makedirs(UPLOAD_CSV_DIR, exist_ok=True)
    slug = _slugify_filename(safe_filename)
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")[:17]
    saved_csv_name = f"{slug}-{timestamp_tag}.csv"
    saved_path = os.path.join(UPLOAD_CSV_DIR, saved_csv_name)

    with open(saved_path, "wb") as out_f:
        out_f.write(content)

    # Validasi header CSV sebelum ingest
    try:
        missing_cols = validate_csv_columns(saved_path)
    except Exception as e:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        raise HTTPException(
            status_code=400,
            detail=f"File CSV tidak dapat dibaca atau format tidak valid: {e}",
        )

    if missing_cols:
        if os.path.exists(saved_path):
            os.remove(saved_path)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Kolom wajib CSV tidak lengkap. Kolom yang hilang: {', '.join(missing_cols)}. "
                f"Kolom wajib: {', '.join(REQUIRED_CSV_COLUMNS)}."
            ),
        )

    vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_SOCIAL_INDEX)
    vs.ensure_index(index_name=OPENSEARCH_SOCIAL_INDEX)
    count_before = vs.count(index_name=OPENSEARCH_SOCIAL_INDEX)

    doc_id_prefix = f"comment-{slug}-{timestamp_tag}"
    report: dict = {}
    ingest_csv_to_opensearch(
        csv_path=saved_path,
        index_name=OPENSEARCH_SOCIAL_INDEX,
        base_url=OPENSEARCH_BASE_URL,
        ollama_url=OLLAMA_BASE_URL,
        doc_id_prefix=doc_id_prefix,
        report=report,
    )
    count_after = vs.count(index_name=OPENSEARCH_SOCIAL_INDEX)

    return UploadResponse(
        status="success" if report.get("chunks_ingested", 0) > 0 else "partial_or_empty",
        filename=safe_filename,
        saved_path=saved_path,
        file_type="csv",
        index_name=OPENSEARCH_SOCIAL_INDEX,
        documents_ingested=int(report.get("documents_ingested", 0)),
        chunks_ingested=int(report.get("chunks_ingested", 0)),
        index_count_before=count_before,
        index_count_after=count_after,
        doc_id_prefix=doc_id_prefix,
        failed_rows=report.get("failed_rows", []),
    )


# ---------------------------------------------------------------------------
# API Dokumen Knowledge Base (redesain UI 16 Des 2026)
# ---------------------------------------------------------------------------
# Daftar + hapus dokumen SOP di index knowledge-base, dipakai panel
# Knowledge Base di halaman utama. SOP inti (3 SOP asli proyek) ditandai
# dan dilindungi dari penghapusan, di UI maupun API. Nama file inti bisa
# diubah lewat env CORE_SOP_FILES (pisah koma) tanpa edit kode.
CORE_SOP_FILES = {
    name.strip()
    for name in os.environ.get(
        "CORE_SOP_FILES",
        "sop-investigasi-insiden.md,sop-penanganan-insiden-qris.md,sop-penanganan-keluhan-aplikasi.md",
    ).split(",")
    if name.strip()
}


def _kb_documents_snapshot() -> dict:
    """Agregasi chunk knowledge-base per file sumber + info filesystem.

    Index kecil (puluhan chunk), jadi agregasi dilakukan di sisi aplikasi
    dari hasil search, tidak bergantung mapping keyword untuk agregasi.
    """
    vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_INDEX)
    chunks_by_source: dict = {}
    total_chunks = 0
    if vs.client is not None:
        res = vs.client.search(
            index=OPENSEARCH_INDEX,
            body={"size": 1000, "query": {"match_all": {}},
                  "_source": ["metadata.source", "metadata.sop"]},
        )
        for hit in res.get("hits", {}).get("hits", []):
            total_chunks += 1
            metadata = (hit.get("_source") or {}).get("metadata") or {}
            source = metadata.get("source") or "(tanpa sumber)"
            entry = chunks_by_source.setdefault(
                source, {"name": source, "chunk_count": 0, "sop_title": metadata.get("sop")}
            )
            entry["chunk_count"] += 1
    else:
        total_chunks = vs.count(index_name=OPENSEARCH_INDEX)

    documents = []
    for source, entry in chunks_by_source.items():
        file_path = os.path.join(KNOWLEDGE_BASE_PATH, os.path.basename(source))
        size_bytes = None
        added_at = None
        file_present = os.path.isfile(file_path)
        if file_present:
            stat = os.stat(file_path)
            size_bytes = stat.st_size
            added_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        documents.append({
            "name": source,
            "sop_title": entry.get("sop_title"),
            "chunk_count": entry["chunk_count"],
            "is_core": source in CORE_SOP_FILES,
            "status": "indexed",
            "size_bytes": size_bytes,
            "added_at": added_at,
            "file_present": file_present,
        })
    # SOP inti dulu, lalu alfabetis.
    documents.sort(key=lambda d: (not d["is_core"], d["name"].lower()))

    vs_social = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_SOCIAL_INDEX)
    try:
        comment_documents = vs_social.count(index_name=OPENSEARCH_SOCIAL_INDEX)
    except Exception:
        comment_documents = 0
    return {
        "documents": documents,
        "knowledge_base_chunks": total_chunks,
        "comment_documents": comment_documents,
        "core_sop_files": sorted(CORE_SOP_FILES),
    }


@app.get("/api/documents", tags=["Documents"])
async def list_documents():
    """Daftar dokumen SOP terindeks di knowledge base, per file sumber."""
    try:
        return _kb_documents_snapshot()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Gagal membaca daftar dokumen: {e}")


@app.delete("/api/documents/{name}", tags=["Documents"])
async def delete_document(name: str):
    """Hapus satu dokumen dari knowledge base: chunk di index + file-nya.

    SOP inti ditolak (403). Hanya file di dalam folder knowledge-base
    yang boleh dihapus (basename saja, anti path traversal).
    """
    safe_name = os.path.basename(name or "")
    if not safe_name or safe_name != name:
        raise HTTPException(status_code=400, detail="Nama dokumen tidak valid.")
    if safe_name in CORE_SOP_FILES:
        raise HTTPException(
            status_code=403,
            detail=f"'{safe_name}' adalah SOP inti S.O.N.A.R dan tidak bisa dihapus.",
        )

    vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=OPENSEARCH_INDEX)
    if vs.client is None:
        raise HTTPException(status_code=503, detail="OpenSearch tidak terhubung.")

    # Cari id chunk milik dokumen ini, lalu hapus per id. Index kecil,
    # cara ini persis dan tidak bergantung mapping keyword.
    res = vs.client.search(
        index=OPENSEARCH_INDEX,
        body={"size": 1000, "query": {"match_all": {}},
              "_source": ["metadata.source"]},
    )
    doc_ids = [
        hit["_id"]
        for hit in res.get("hits", {}).get("hits", [])
        if ((hit.get("_source") or {}).get("metadata") or {}).get("source") == safe_name
    ]
    kb_root = Path(KNOWLEDGE_BASE_PATH).resolve()
    file_path = (
        next((entry for entry in kb_root.iterdir() if entry.name == safe_name), None)
        if kb_root.is_dir()
        else None
    )
    if file_path is not None:
        file_path = file_path.resolve()
        try:
            file_path.relative_to(kb_root)
        except ValueError:
            raise HTTPException(status_code=400, detail="Nama dokumen tidak valid.")
    file_present = file_path is not None and file_path != kb_root and file_path.is_file()
    if not doc_ids and not file_present:
        raise HTTPException(status_code=404, detail=f"Dokumen '{safe_name}' tidak ditemukan di knowledge base.")

    for doc_id in doc_ids:
        vs.client.delete(index=OPENSEARCH_INDEX, id=doc_id, refresh=True)

    file_removed = False
    if file_present:
        file_path.unlink()
        file_removed = True

    logger.info(
        "Dokumen knowledge base dihapus: %s (%d chunk, file_removed=%s)",
        safe_name, len(doc_ids), file_removed,
    )
    return {
        "status": "deleted",
        "name": safe_name,
        "chunks_deleted": len(doc_ids),
        "file_removed": file_removed,
        "knowledge_base_chunks": vs.count(index_name=OPENSEARCH_INDEX),
    }


# ---------------------------------------------------------------------------
# UI Upload Dokumen
# ---------------------------------------------------------------------------
# Halaman web sederhana untuk endpoint POST /api/upload yang sudah ada.
# UI hanya mengirim multipart/form-data dengan field "file"; validasi dan
# pipeline ingest tetap sepenuhnya ditangani endpoint tersebut.
_UPLOAD_HTML = """<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>S.O.N.A.R — Upload Dokumen</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background: #131314;
            color: #e3e3e3;
            font-family: 'Plus Jakarta Sans', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            padding: 28px 20px 48px;
        }
        .container { max-width: 880px; margin: 0 auto; }
        .brand { display: flex; align-items: center; gap: 10px; margin-bottom: 28px; }
        .brand-mark {
            width: 34px; height: 34px; border-radius: 9px;
            background: linear-gradient(135deg, #4285f4 0%, #9b72cb 100%);
            display: flex; align-items: center; justify-content: center;
            color: #fff; font-weight: 800; box-shadow: 0 4px 14px rgba(66, 133, 244, 0.35);
        }
        .brand strong { display: block; font-size: 15px; color: #fff; }
        .brand span { display: block; font-size: 11px; color: #9aa0a6; margin-top: 1px; }
        nav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 28px; }
        nav a {
            color: #c9d7f5; text-decoration: none; font-size: 13px; font-weight: 600;
            border: 1px solid rgba(255,255,255,0.12); border-radius: 999px; padding: 7px 12px;
            background: rgba(255,255,255,0.04);
        }
        nav a:hover { background: rgba(255,255,255,0.09); color: #fff; }
        h1 { font-size: 30px; line-height: 1.2; margin-bottom: 10px; color: #fff; }
        .desc { color: #b8bcc2; font-size: 15px; line-height: 1.65; max-width: 720px; margin-bottom: 24px; }
        .card {
            background: #1e1f20; border: 1px solid rgba(255,255,255,0.09);
            border-radius: 18px; padding: 22px; box-shadow: 0 18px 50px rgba(0,0,0,0.22);
        }
        .dropzone {
            display: flex; flex-direction: column; align-items: center; justify-content: center;
            gap: 8px; min-height: 210px; padding: 28px 20px; text-align: center; cursor: pointer;
            border: 1.5px dashed rgba(255,255,255,0.24); border-radius: 16px;
            background: rgba(255,255,255,0.025); transition: border-color .18s, background .18s, transform .18s;
        }
        .dropzone:hover, .dropzone.dragover {
            border-color: #4285f4; background: rgba(66,133,244,0.09); transform: translateY(-1px);
        }
        .upload-icon {
            width: 52px; height: 52px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
            background: linear-gradient(135deg, rgba(66,133,244,.22), rgba(155,114,203,.22)); color: #a8c7fa;
            margin-bottom: 4px;
        }
        .dropzone strong { font-size: 16px; color: #fff; }
        #file-meta { color: #c9d7f5; font-size: 13.5px; font-weight: 600; overflow-wrap: anywhere; }
        .hint { color: #9aa0a6; font-size: 12.5px; line-height: 1.55; }
        input[type="file"] { position: absolute; width: 1px; height: 1px; opacity: 0; pointer-events: none; }
        button[type="submit"] {
            width: 100%; margin-top: 16px; padding: 13px 18px; border: 0; border-radius: 12px;
            background: linear-gradient(135deg, #4285f4 0%, #7b61c9 100%); color: #fff;
            font: inherit; font-size: 14.5px; font-weight: 700; cursor: pointer;
            transition: opacity .18s, transform .18s;
        }
        button[type="submit"]:hover:not(:disabled) { transform: translateY(-1px); }
        button[type="submit"]:disabled { opacity: .45; cursor: not-allowed; }
        .status { margin-top: 16px; padding: 12px 14px; border-radius: 12px; font-size: 14px; line-height: 1.55; }
        .status.loading { background: rgba(66,133,244,.13); border: 1px solid rgba(66,133,244,.45); color: #c9d7f5; }
        .status.success { background: rgba(34,197,94,.12); border: 1px solid rgba(34,197,94,.45); color: #bbf7d0; }
        .status.warning { background: rgba(245,158,11,.12); border: 1px solid rgba(245,158,11,.45); color: #fde68a; }
        .status.error { background: rgba(234,67,53,.12); border: 1px solid rgba(234,67,53,.5); color: #fecaca; }
        .result { margin-top: 18px; border-top: 1px solid rgba(255,255,255,0.09); padding-top: 8px; }
        .result-row {
            display: grid; grid-template-columns: 190px 1fr; gap: 16px;
            padding: 10px 0; border-bottom: 1px solid rgba(255,255,255,0.06); font-size: 14px;
        }
        .result-row dt { color: #9aa0a6; }
        .result-row dd { color: #fff; font-weight: 600; overflow-wrap: anywhere; }
        .failed { margin-top: 18px; }
        .failed h2 { font-size: 16px; margin-bottom: 10px; color: #fde68a; }
        .failed pre {
            white-space: pre-wrap; overflow-wrap: anywhere; background: #131314;
            border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 14px;
            color: #e3e3e3; font-size: 12.5px; line-height: 1.55; max-height: 280px; overflow: auto;
        }
        .info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
        .info-card { background: #1a1b1c; border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 18px; }
        .info-card h2 { font-size: 16px; color: #fff; margin-bottom: 8px; }
        .info-card p { color: #b8bcc2; font-size: 13.5px; line-height: 1.65; }
        code { color: #a8c7fa; overflow-wrap: anywhere; }
        [hidden] { display: none !important; }
        @media (max-width: 680px) {
            body { padding: 20px 14px 36px; }
            h1 { font-size: 25px; }
            .card { padding: 16px; }
            .info-grid { grid-template-columns: 1fr; }
            .result-row { grid-template-columns: 1fr; gap: 3px; }
        }
    </style>
</head>
<body>
    <main class="container">
        <div class="brand">
            <div class="brand-mark">S</div>
            <div>
                <strong>S.O.N.A.R AI</strong>
                <span>Social Net Analyst</span>
            </div>
        </div>

        <nav aria-label="Navigasi S.O.N.A.R">
            <a href="/">Chat</a>
            <a href="/upload" aria-current="page">Upload Dokumen</a>
            <a href="/data-operasional">Data Operasional</a>
            <a href="/docs" target="_blank" rel="noopener">Dokumentasi API (Swagger)</a>
        </nav>

        <h1>Upload Dokumen</h1>
        <p class="desc">
            Unggah SOP berformat <code>.md</code>, <code>.txt</code>, atau <code>.pdf</code> ke knowledge base,
            atau dataset komentar berformat <code>.csv</code> ke index sentimen media sosial.
            File langsung diproses dan diindeks ke OpenSearch, maksimal 10 MB.
        </p>

        <section class="card" aria-labelledby="upload-heading">
            <h2 id="upload-heading" hidden>Form upload dokumen</h2>
            <form id="upload-form">
                <label class="dropzone" id="dropzone" for="file-input">
                    <span class="upload-icon" aria-hidden="true">
                        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                            <polyline points="17 8 12 3 7 8"></polyline>
                            <line x1="12" y1="3" x2="12" y2="15"></line>
                        </svg>
                    </span>
                    <strong>Pilih file atau seret ke sini</strong>
                    <span id="file-meta">Belum ada file dipilih</span>
                    <span class="hint">SOP: .md, .txt, .pdf &nbsp;•&nbsp; Komentar: .csv &nbsp;•&nbsp; Maksimal 10 MB</span>
                </label>
                <input id="file-input" name="file" type="file" accept=".md,.txt,.pdf,.csv" required>
                <button id="submit-button" type="submit" disabled>Upload &amp; Ingest ke OpenSearch</button>
            </form>

            <div id="status" class="status" role="status" aria-live="polite" hidden></div>

            <dl id="result" class="result" hidden>
                <div class="result-row"><dt>Nama file</dt><dd id="result-filename"></dd></div>
                <div class="result-row"><dt>Jenis file</dt><dd id="result-file-type"></dd></div>
                <div class="result-row"><dt>Index tujuan</dt><dd id="result-index"></dd></div>
                <div class="result-row"><dt>Dokumen terindeks</dt><dd id="result-documents"></dd></div>
                <div class="result-row"><dt>Chunk terindeks</dt><dd id="result-chunks"></dd></div>
                <div class="result-row"><dt>Jumlah index</dt><dd id="result-count"></dd></div>
                <div class="result-row" id="result-prefix-row" hidden><dt>Prefix ID dokumen</dt><dd id="result-prefix"></dd></div>
                <div class="result-row"><dt>Lokasi tersimpan</dt><dd id="result-saved-path"></dd></div>
            </dl>

            <div id="failed" class="failed" hidden>
                <h2>Baris CSV yang gagal diproses</h2>
                <pre id="failed-rows"></pre>
            </div>
        </section>

        <section class="info-grid" aria-label="Keterangan format upload">
            <article class="info-card">
                <h2>Dokumen SOP</h2>
                <p>File <code>.md</code>, <code>.txt</code>, dan <code>.pdf</code> dipecah menjadi chunk per bagian lalu masuk ke index <code>knowledge-base</code> untuk dipakai sebagai referensi jawaban chat.</p>
            </article>
            <article class="info-card">
                <h2>Dataset komentar CSV</h2>
                <p>CSV wajib memiliki kolom <code>id</code>, <code>comment</code>, <code>timestamp</code>, <code>platform</code>, <code>username</code>, <code>sentiment</code>, <code>topic</code>, dan <code>likes</code>. Kolom <code>timestamp</code> memakai format <code>YYYY-MM-DD</code>. Komentar masuk ke index <code>social-media-sentiments</code>.</p>
            </article>
        </section>
    </main>

    <script>
        const form = document.getElementById('upload-form');
        const fileInput = document.getElementById('file-input');
        const dropzone = document.getElementById('dropzone');
        const fileMeta = document.getElementById('file-meta');
        const submitButton = document.getElementById('submit-button');
        const statusBox = document.getElementById('status');
        const resultBox = document.getElementById('result');
        const failedBox = document.getElementById('failed');
        let selectedFile = null;

        function formatBytes(bytes) {
            if (bytes < 1024) return bytes + ' byte';
            if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
            return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
        }

        function showStatus(kind, message) {
            statusBox.className = 'status ' + kind;
            statusBox.textContent = message;
            statusBox.hidden = false;
        }

        function clearResult() {
            statusBox.hidden = true;
            resultBox.hidden = true;
            failedBox.hidden = true;
        }

        function setFile(file) {
            selectedFile = file || null;
            clearResult();
            if (!selectedFile) {
                fileMeta.textContent = 'Belum ada file dipilih';
                submitButton.disabled = true;
                return;
            }
            fileMeta.textContent = selectedFile.name + ' • ' + formatBytes(selectedFile.size);
            submitButton.disabled = false;
        }

        fileInput.addEventListener('change', () => setFile(fileInput.files[0]));

        ['dragenter', 'dragover'].forEach((eventName) => {
            dropzone.addEventListener(eventName, (event) => {
                event.preventDefault();
                dropzone.classList.add('dragover');
            });
        });
        ['dragleave', 'drop'].forEach((eventName) => {
            dropzone.addEventListener(eventName, (event) => {
                event.preventDefault();
                dropzone.classList.remove('dragover');
            });
        });
        dropzone.addEventListener('drop', (event) => {
            const file = event.dataTransfer.files[0];
            if (file) setFile(file);
        });

        form.addEventListener('submit', async (event) => {
            event.preventDefault();
            if (!selectedFile) return;

            clearResult();
            submitButton.disabled = true;
            submitButton.textContent = 'Mengunggah dan mengindeks...';
            showStatus('loading', 'File sedang diunggah dan diproses. Embedding chunk dapat memerlukan beberapa saat, jangan tutup halaman ini.');

            const formData = new FormData();
            formData.append('file', selectedFile);

            try {
                const response = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                const payload = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(payload.detail || ('Upload gagal dengan status HTTP ' + response.status + '.'));
                }

                document.getElementById('result-filename').textContent = payload.filename || selectedFile.name;
                document.getElementById('result-file-type').textContent = payload.file_type === 'csv' ? 'Dataset komentar CSV' : 'Dokumen SOP';
                document.getElementById('result-index').textContent = payload.index_name || '-';
                document.getElementById('result-documents').textContent = payload.documents_ingested;
                document.getElementById('result-chunks').textContent = payload.chunks_ingested;
                document.getElementById('result-count').textContent = payload.index_count_before + ' → ' + payload.index_count_after;
                document.getElementById('result-saved-path').textContent = payload.saved_path || '-';

                const prefixRow = document.getElementById('result-prefix-row');
                if (payload.doc_id_prefix) {
                    document.getElementById('result-prefix').textContent = payload.doc_id_prefix;
                    prefixRow.hidden = false;
                } else {
                    prefixRow.hidden = true;
                }

                resultBox.hidden = false;
                if (payload.status === 'success') {
                    showStatus('success', 'Upload berhasil. File sudah diproses dan chunk-nya terindeks di OpenSearch.');
                } else {
                    showStatus('warning', 'Upload selesai, tetapi tidak ada chunk yang terindeks. Periksa isi file lalu coba lagi.');
                }

                if (Array.isArray(payload.failed_rows) && payload.failed_rows.length > 0) {
                    document.getElementById('failed-rows').textContent = JSON.stringify(payload.failed_rows, null, 2);
                    failedBox.hidden = false;
                }
            } catch (error) {
                resultBox.hidden = true;
                failedBox.hidden = true;
                showStatus('error', error.message || 'Upload gagal. Periksa koneksi ke server lalu coba lagi.');
            } finally {
                submitButton.disabled = !selectedFile;
                submitButton.textContent = 'Upload & Ingest ke OpenSearch';
            }
        });
    </script>
</body>
</html>
"""


@app.get("/upload", response_class=HTMLResponse, tags=["Web UI"])
async def upload_page():
    """Halaman upload dokumen; form-nya memanggil POST /api/upload."""
    return HTMLResponse(content=_UPLOAD_HTML)


# ---------------------------------------------------------------------------
# Modul 23 / M23 — Data Operasional PostgreSQL
# ---------------------------------------------------------------------------
# Data operasional (transaksional, berubah harian) dipisah dari knowledge
# base (SOP di OpenSearch). Dua role least-privilege sejak awal:
# sonar_readonly (SELECT saja, untuk tampilan + SQL tool M25) dan
# sonar_writer (INSERT saja, untuk form di bawah).
# Pola halaman: S.O.N.A.R tidak memakai Jinja2 (tidak ada app/templates;
# UI chat juga HTML inline), jadi halaman ini mengikuti pola yang sama —
# string HTML + .replace() untuk bagian dinamis (bukan f-string, supaya
# kurung kurawal CSS tidak bentrok).
# ---------------------------------------------------------------------------
INSIDEN_TOPIK = ("QRIS timeout", "QRIS double debit", "bug v2.4", "CS lambat", "lainnya")
INSIDEN_STATUS = ("baru", "investigasi", "selesai", "ditutup")
SENTIMEN_VALUES = ("positif", "netral", "negatif")

_DATA_OPS_HTML = """<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>S.O.N.A.R — Data Operasional</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: #131314; color: #e3e3e3; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; padding: 24px; }
        .container { max-width: 1100px; margin: 0 auto; }
        h1 { font-size: 24px; margin-bottom: 6px; }
        h2 { font-size: 18px; margin: 28px 0 12px; }
        p.desc { color: #9aa0a6; font-size: 14px; margin-bottom: 16px; }
        nav { margin-bottom: 20px; font-size: 14px; }
        nav a { color: #4285f4; text-decoration: none; margin-right: 16px; }
        .success { background: #14532d; border: 1px solid #22c55e; color: #bbf7d0; padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; font-size: 14px; }
        form { display: flex; flex-direction: column; gap: 8px; max-width: 480px; margin-bottom: 20px; }
        form label { font-size: 13px; color: #9aa0a6; }
        form input, form select { padding: 9px 10px; font-size: 14px; background: #282a2c; color: #e3e3e3; border: 1px solid rgba(255,255,255,0.14); border-radius: 8px; }
        form button { padding: 10px; font-size: 14px; font-weight: 600; background: #4285f4; color: #fff; border: none; border-radius: 8px; cursor: pointer; }
        form button:hover { background: #3367d6; }
        table { width: 100%; border-collapse: collapse; margin-bottom: 8px; font-size: 13px; }
        th, td { border: 1px solid rgba(255,255,255,0.14); padding: 7px 10px; text-align: left; vertical-align: top; }
        th { background: #1e1f20; }
        td { background: #1a1b1c; }
        .count { color: #9aa0a6; font-size: 13px; margin-bottom: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Data Operasional</h1>
        <p class="desc">Insiden dan komentar terklasifikasi (PostgreSQL). Data ini dipakai SQL tool (M25) dan agent (M24) — bukan knowledge base SOP.</p>
        <nav><a href="/">Chat</a><a href="/upload">Upload Dokumen</a><a href="/docs" target="_blank">Dokumentasi API (Swagger)</a></nav>
        __MESSAGE_HTML__
        <h2>Tambah Insiden</h2>
        <form action="/data-operasional/insiden" method="post">
            <label>Topik</label>
            <select name="topik" required>
                <option value="QRIS timeout">QRIS timeout</option>
                <option value="QRIS double debit">QRIS double debit</option>
                <option value="bug v2.4">bug v2.4</option>
                <option value="CS lambat">CS lambat</option>
                <option value="lainnya">lainnya</option>
            </select>
            <label>Platform</label>
            <input type="text" name="platform" placeholder="mis. YouTube / Instagram / TikTok" required>
            <label>Tanggal kejadian</label>
            <input type="date" name="tanggal_kejadian" required>
            <label>Status penanganan</label>
            <select name="status_penanganan" required>
                <option value="baru">baru</option>
                <option value="investigasi">investigasi</option>
                <option value="selesai">selesai</option>
                <option value="ditutup">ditutup</option>
            </select>
            <label>Sentimen</label>
            <select name="sentimen" required>
                <option value="negatif">negatif</option>
                <option value="netral">netral</option>
                <option value="positif">positif</option>
            </select>
            <label>Ringkasan (opsional)</label>
            <input type="text" name="ringkasan" placeholder="Ringkasan singkat insiden">
            <label>Username (opsional)</label>
            <input type="text" name="username" placeholder="mis. @rudi_pratama">
            <button type="submit">Tambah Insiden</button>
        </form>
        <h2>Daftar Insiden</h2>
        <table>
            <thead><tr><th>ID</th><th>Topik</th><th>Platform</th><th>Tanggal</th><th>Status</th><th>Sentimen</th><th>Ringkasan</th><th>Username</th></tr></thead>
            <tbody>__ROWS_INSIDEN__</tbody>
        </table>
        <p class="count">Total: __COUNT_INSIDEN__ insiden</p>

        <h2>Tambah Komentar Terklasifikasi</h2>
        <form action="/data-operasional/komentar" method="post">
            <label>Sumber (ID video/postingan)</label>
            <input type="text" name="sumber" placeholder="mis. video-youtube-qris-002" required>
            <label>Platform</label>
            <input type="text" name="platform" placeholder="mis. YouTube / Instagram / TikTok" required>
            <label>Tanggal</label>
            <input type="date" name="tanggal" required>
            <label>Sentimen</label>
            <select name="sentimen" required>
                <option value="negatif">negatif</option>
                <option value="netral">netral</option>
                <option value="positif">positif</option>
            </select>
            <label>Topik</label>
            <select name="topik" required>
                <option value="QRIS timeout">QRIS timeout</option>
                <option value="QRIS double debit">QRIS double debit</option>
                <option value="bug v2.4">bug v2.4</option>
                <option value="CS lambat">CS lambat</option>
                <option value="lainnya">lainnya</option>
            </select>
            <label>Username (opsional)</label>
            <input type="text" name="username" placeholder="mis. @sinta_aja">
            <label>Isi singkat (opsional)</label>
            <input type="text" name="isi_singkat" placeholder="Kutipan singkat komentar">
            <button type="submit">Tambah Komentar</button>
        </form>
        <h2>Daftar Komentar Terklasifikasi</h2>
        <table>
            <thead><tr><th>ID</th><th>Sumber</th><th>Platform</th><th>Tanggal</th><th>Sentimen</th><th>Topik</th><th>Username</th><th>Isi Singkat</th></tr></thead>
            <tbody>__ROWS_KOMENTAR__</tbody>
        </table>
        <p class="count">Total: __COUNT_KOMENTAR__ komentar</p>
    </div>
</body>
</html>
"""


def _valid_date(value: str) -> bool:
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except (ValueError, TypeError):
        return False


def fetch_insiden() -> list[dict]:
    """Daftar insiden terbaru dulu (role readonly)."""
    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT id, topik, platform, tanggal_kejadian, status_penanganan, "
                "sentimen, ringkasan, username FROM insiden ORDER BY id DESC"
            )
            return cur.fetchall()


def fetch_komentar_terklasifikasi() -> list[dict]:
    """Daftar komentar terklasifikasi terbaru dulu (role readonly)."""
    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT id, sumber, platform, tanggal, sentimen, topik, username, "
                "isi_singkat FROM komentar_terklasifikasi ORDER BY id DESC"
            )
            return cur.fetchall()


def _insiden_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr><td colspan="8">Belum ada data insiden.</td></tr>'
    out = []
    for r in rows:
        out.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>"
            "<td>{}</td><td>{}</td><td>{}</td></tr>".format(
                r["id"],
                html_escape(str(r["topik"])),
                html_escape(str(r["platform"])),
                html_escape(str(r["tanggal_kejadian"])),
                html_escape(str(r["status_penanganan"])),
                html_escape(str(r["sentimen"])),
                html_escape(str(r["ringkasan"] or "")),
                html_escape(str(r["username"] or "")),
            )
        )
    return "\n".join(out)


def _komentar_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr><td colspan="8">Belum ada data komentar.</td></tr>'
    out = []
    for r in rows:
        out.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>"
            "<td>{}</td><td>{}</td><td>{}</td></tr>".format(
                r["id"],
                html_escape(str(r["sumber"])),
                html_escape(str(r["platform"])),
                html_escape(str(r["tanggal"])),
                html_escape(str(r["sentimen"])),
                html_escape(str(r["topik"])),
                html_escape(str(r["username"] or "")),
                html_escape(str(r["isi_singkat"] or "")),
            )
        )
    return "\n".join(out)


def _render_data_ops_page(message: Optional[str], insiden: list[dict], komentar: list[dict]) -> str:
    message_html = f'<p class="success">{html_escape(message)}</p>' if message else ""
    return (
        _DATA_OPS_HTML.replace("__MESSAGE_HTML__", message_html)
        .replace("__ROWS_INSIDEN__", _insiden_rows(insiden))
        .replace("__ROWS_KOMENTAR__", _komentar_rows(komentar))
        .replace("__COUNT_INSIDEN__", str(len(insiden)))
        .replace("__COUNT_KOMENTAR__", str(len(komentar)))
    )


@app.get("/data-operasional", response_class=HTMLResponse, tags=["Web UI"])
async def data_operasional_page():
    """Halaman data operasional: form tambah + tabel daftar (baca via readonly)."""
    try:
        insiden = fetch_insiden()
        komentar = fetch_komentar_terklasifikasi()
    except Exception as e:
        logger.warning(f"Gagal membaca data operasional: {e}")
        raise HTTPException(status_code=503, detail="Database operasional tidak tersedia")
    return HTMLResponse(content=_render_data_ops_page(None, insiden, komentar))


@app.post("/data-operasional/insiden", response_class=HTMLResponse, tags=["Web UI"])
async def add_insiden(
    topik: str = Form(...),
    platform: str = Form(...),
    tanggal_kejadian: str = Form(...),
    status_penanganan: str = Form(...),
    sentimen: str = Form(...),
    ringkasan: str = Form(""),
    username: str = Form(""),
):
    """Tambah insiden lewat form (tulis via role writer, INSERT saja)."""
    if (
        topik not in INSIDEN_TOPIK
        or status_penanganan not in INSIDEN_STATUS
        or sentimen not in SENTIMEN_VALUES
    ):
        raise HTTPException(status_code=400, detail="Nilai topik/status/sentimen tidak valid")
    if not platform.strip() or not _valid_date(tanggal_kejadian):
        raise HTTPException(status_code=400, detail="Platform wajib diisi dan tanggal harus format YYYY-MM-DD")
    with get_write_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO insiden (topik, platform, tanggal_kejadian, status_penanganan, sentimen, ringkasan, username) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    topik,
                    platform.strip(),
                    tanggal_kejadian,
                    status_penanganan,
                    sentimen,
                    ringkasan.strip() or None,
                    username.strip() or None,
                ),
            )
        conn.commit()
    return HTMLResponse(
        content=_render_data_ops_page(
            f"Insiden '{topik}' berhasil ditambahkan.",
            fetch_insiden(),
            fetch_komentar_terklasifikasi(),
        )
    )


@app.post("/data-operasional/komentar", response_class=HTMLResponse, tags=["Web UI"])
async def add_komentar(
    sumber: str = Form(...),
    platform: str = Form(...),
    tanggal: str = Form(...),
    sentimen: str = Form(...),
    topik: str = Form(...),
    username: str = Form(""),
    isi_singkat: str = Form(""),
):
    """Tambah komentar terklasifikasi lewat form (tulis via role writer)."""
    if topik not in INSIDEN_TOPIK or sentimen not in SENTIMEN_VALUES:
        raise HTTPException(status_code=400, detail="Nilai topik/sentimen tidak valid")
    if not sumber.strip() or not platform.strip() or not _valid_date(tanggal):
        raise HTTPException(status_code=400, detail="Sumber dan platform wajib diisi, tanggal harus format YYYY-MM-DD")
    with get_write_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO komentar_terklasifikasi (sumber, platform, tanggal, sentimen, topik, username, isi_singkat) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    sumber.strip(),
                    platform.strip(),
                    tanggal,
                    sentimen,
                    topik,
                    username.strip() or None,
                    isi_singkat.strip() or None,
                ),
            )
        conn.commit()
    return HTMLResponse(
        content=_render_data_ops_page(
            f"Komentar dari '{sumber.strip()}' berhasil ditambahkan.",
            fetch_insiden(),
            fetch_komentar_terklasifikasi(),
        )
    )

@app.get("/", response_class=HTMLResponse, tags=["Web UI"])
async def serve_chatbot_ui():
    """Tampilan web interaktif Chatbot S.O.N.A.R — Modern Documents & AI Dashboard."""
    html_content = (
        Path(__file__)
        .with_name("ui.html")
        .read_text(encoding="utf-8")
        .replace("__OLLAMA_MODEL__", OLLAMA_MODEL)
    )
    return HTMLResponse(content=html_content)


# HTML halaman utama (inline, tanpa build step). Token
# __OLLAMA_MODEL__/__GEMINI_MODEL__ diganti saat request.
_CHAT_UI_HTML = r"""<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>S.O.N.A.R — Social Media AI Analyst</title>
    <!-- Komponen UI diadaptasi dari rag-web-ui (Apache-2.0,
         github.com/rag-web-ui/rag-web-ui): token shadcn/ui slate
         dark + button/badge/card/table/switch/input/breadcrumb,
         dashboard-layout, document-list, document-upload-steps,
         chat/answer. Layout tiga kolom dari Dribbble shot
         26860058 (adaptasi gelap). Tanpa build step. -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark-dimmed.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
    <script src="https://unpkg.com/lucide@latest"></script>
    <style>
        /* ============================================================
           Design tokens: shadcn/ui slate dark (CSS variables), sama
           seperti frontend rag-web-ui (Apache-2.0,
           github.com/rag-web-ui/rag-web-ui): components.json
           baseColor slate, cssVariables true, .dark di globals.css.
           Komponen di bawah memporting struktur/kelas komponen
           aslinya ke CSS biasa: ui/button, ui/badge, ui/card,
           ui/table, ui/switch, ui/input, ui/breadcrumb,
           layout/dashboard-layout, knowledge-base/document-list,
           knowledge-base/document-upload-steps, chat/answer.
           Layout tiga kolom mengikuti referensi Dribbble shot
           26860058 (adaptasi gelap).
           ============================================================ */
        :root {
            --background: hsl(222.2 84% 4.9%);
            --foreground: hsl(210 40% 98%);
            --card: hsl(222.2 84% 4.9%);
            --card-foreground: hsl(210 40% 98%);
            --popover: hsl(222.2 84% 4.9%);
            --primary: hsl(210 40% 98%);
            --primary-foreground: hsl(222.2 47.4% 11.2%);
            --secondary: hsl(217.2 32.6% 17.5%);
            --secondary-foreground: hsl(210 40% 98%);
            --muted: hsl(217.2 32.6% 17.5%);
            --muted-foreground: hsl(215 20.2% 65.1%);
            --accent: hsl(217.2 32.6% 17.5%);
            --accent-foreground: hsl(210 40% 98%);
            --destructive: hsl(0 62.8% 50.6%);
            --border: hsl(217.2 32.6% 17.5%);
            --input: hsl(217.2 32.6% 17.5%);
            --ring: hsl(212.7 26.8% 83.9%);
            --radius: 0.5rem;
            /* aksen status dari referensi Dribbble (pill Indexed mint,
               Processing amber) */
            --mint: #34d399;
            --mint-bg: rgba(52,211,153,0.12);
            --amber: #fbbf24;
            --amber-bg: rgba(251,191,36,0.12);
            --blue: #60a5fa;
            /* alias lama supaya JS inline-style tetap jalan */
            --text: var(--foreground);
            --text-2: var(--muted-foreground);
            --text-3: hsl(215 16% 52%);
            --danger: #f87171;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; border-color: var(--border); font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; -webkit-font-smoothing: antialiased; }
        body { background: var(--background); color: var(--foreground); display: flex; height: 100vh; width: 100vw; overflow: hidden; font-size: 14px; }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: hsl(217.2 32.6% 24%); border-radius: 4px; }
        .section-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted-foreground); }
        [hidden] { display: none !important; }

        /* ===== ui/button (rag-web-ui) ===== */
        .btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px; white-space: nowrap; border-radius: calc(var(--radius) - 2px); font-size: 14px; font-weight: 500; height: 36px; padding: 0 12px; border: 1px solid transparent; cursor: pointer; transition: background .15s, color .15s; background: var(--primary); color: var(--primary-foreground); }
        .btn:hover { background: hsl(210 40% 90%); }
        .btn-outline { background: var(--background); border-color: var(--input); color: var(--foreground); }
        .btn-outline:hover { background: var(--accent); color: var(--accent-foreground); }
        .btn-ghost { background: transparent; color: var(--muted-foreground); }
        .btn-ghost:hover { background: var(--accent); color: var(--accent-foreground); }
        .btn-icon { background: transparent; border: none; color: var(--muted-foreground); cursor: pointer; height: 36px; width: 36px; border-radius: calc(var(--radius) - 2px); display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; }
        .btn-icon:hover { background: var(--accent); color: var(--accent-foreground); }

        /* ===== ui/badge (rag-web-ui) ===== */
        .badge { display: inline-flex; align-items: center; gap: 5px; border-radius: 999px; border: 1px solid transparent; padding: 2px 10px; font-size: 12px; font-weight: 600; white-space: nowrap; line-height: 1.5; }
        .badge-indexed { background: var(--mint-bg); color: var(--mint); border-color: rgba(52,211,153,0.35); }
        .badge-processing { background: var(--amber-bg); color: var(--amber); border-color: rgba(251,191,36,0.35); }
        .badge-secondary { background: var(--secondary); color: var(--secondary-foreground); }
        .badge-core { background: var(--mint); color: hsl(222.2 47.4% 11.2%); font-size: 10px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; padding: 1px 7px; flex-shrink: 0; }

        /* ===== ui/card (rag-web-ui) ===== */
        .card { border-radius: var(--radius); border: 1px solid var(--border); background: var(--card); color: var(--card-foreground); box-shadow: 0 1px 2px rgba(0,0,0,0.4); }

        /* ===== ui/breadcrumb (rag-web-ui) ===== */
        .breadcrumb { display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted-foreground); }
        .breadcrumb .crumb-current { color: var(--foreground); font-weight: 500; }
        .breadcrumb .crumb-sep { color: hsl(215 16% 42%); }

        /* ===== layout/dashboard-layout: sidebar w-64 bg-card border-r,
               header h-16 border-b, nav px-4 py-6 space-y-2, item
               rounded-lg px-4 py-3 text-sm font-medium, aktif gradien
               primary/10 + titik penanda ===== */
        .sidebar { width: 256px; min-width: 256px; background: var(--card); border-right: 1px solid var(--border); display: flex; flex-direction: column; }
        .brand { display: flex; align-items: center; gap: 10px; height: 64px; padding: 0 16px 0 24px; border-bottom: 1px solid var(--border); text-decoration: none; color: inherit; flex-shrink: 0; }
        .brand-mark { width: 36px; height: 36px; border-radius: var(--radius); background: var(--primary); display: flex; align-items: center; justify-content: center; color: var(--primary-foreground); flex-shrink: 0; }
        .brand-title { font-weight: 600; font-size: 16px; color: var(--foreground); letter-spacing: -0.01em; line-height: 1.2; }
        .brand-tag { font-size: 12px; color: var(--muted-foreground); }
        .nav { padding: 20px 16px 8px; display: flex; flex-direction: column; gap: 8px; }
        .nav .section-label { padding: 0 16px 2px; }
        .nav-item { display: flex; align-items: center; gap: 12px; padding: 10px 16px; border-radius: var(--radius); color: var(--muted-foreground); text-decoration: none; font-size: 14px; font-weight: 500; border: none; background: none; cursor: pointer; text-align: left; width: 100%; transition: background .2s, color .2s; }
        .nav-item svg, .nav-item i { flex-shrink: 0; }
        .nav-item:hover { background: hsl(217.2 32.6% 17.5% / 0.5); color: var(--foreground); }
        .nav-item.active { background: linear-gradient(to right, hsl(210 40% 98% / 0.12), hsl(210 40% 98% / 0.05)); color: var(--foreground); box-shadow: 0 1px 2px rgba(0,0,0,0.4); }
        .nav-item .nav-dot { margin-left: auto; height: 6px; width: 6px; border-radius: 999px; background: var(--mint); flex-shrink: 0; }
        .history-section { flex: 1; overflow-y: auto; padding: 12px 16px; display: flex; flex-direction: column; gap: 2px; min-height: 60px; }
        .history-section .section-label { padding: 8px 16px 6px; }
        .history-item { display: flex; align-items: center; gap: 8px; padding: 8px 12px; border-radius: calc(var(--radius) - 2px); color: var(--muted-foreground); font-size: 13px; cursor: pointer; min-width: 0; }
        .history-item:hover, .history-item.active { background: var(--accent); color: var(--foreground); }
        .history-item.active { font-weight: 500; }
        .history-title { display: flex; align-items: center; gap: 8px; flex: 1; min-width: 0; }
        .history-title span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .history-actions { display: none; flex-shrink: 0; }
        .history-item:hover .history-actions { display: flex; }
        .history-btn { background: none; border: none; color: var(--muted-foreground); cursor: pointer; padding: 3px; border-radius: 4px; display: flex; }
        .history-btn:hover { color: var(--danger); background: hsl(0 62.8% 30.6% / 0.25); }
        .sidebar-status { border-top: 1px solid var(--border); padding: 16px 24px; display: flex; flex-direction: column; gap: 10px; flex-shrink: 0; }
        .status-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; font-size: 13px; color: var(--muted-foreground); min-width: 0; }
        .status-left { display: inline-flex; align-items: center; gap: 8px; font-weight: 500; min-width: 0; }
        .status-left > span:last-child { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .status-dot { width: 8px; height: 8px; border-radius: 999px; background: hsl(215 16% 47%); flex-shrink: 0; }
        .status-dot.online { background: var(--mint); box-shadow: 0 0 8px rgba(52,211,153,0.55); }
        .status-dot.offline { background: #ef4444; }
        .status-value { color: hsl(215 16% 56%); font-size: 12px; text-align: right; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 110px; flex-shrink: 0; }

        /* ===== Panel tengah Knowledge Base (Dribbble: Upload Knowledge,
               drop zone putus-putus, breadcrumb, tombol + Add New,
               tabel file; rag-web-ui: document-list Table + Badge,
               document-upload-steps dropzone) ===== */
        .kb-panel { width: 448px; min-width: 448px; background: hsl(222.2 84% 6.5%); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
        .kb-scroll { flex: 1; overflow-y: auto; padding: 24px; }
        .kb-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
        .kb-head h2 { font-size: 20px; font-weight: 600; letter-spacing: -0.02em; color: var(--foreground); }
        .kb-sub { font-size: 14px; color: var(--muted-foreground); line-height: 1.55; margin-bottom: 20px; }
        .dropzone { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; padding: 32px 24px; text-align: center; cursor: pointer; border: 2px dashed var(--input); border-radius: var(--radius); background: transparent; transition: border-color .18s, background .18s; }
        .dropzone:hover, .dropzone.dragover { border-color: var(--ring); background: hsl(217.2 32.6% 17.5% / 0.45); }
        .dropzone-icon { width: 48px; height: 48px; border-radius: 999px; display: flex; align-items: center; justify-content: center; background: var(--muted); color: var(--muted-foreground); margin-bottom: 4px; }
        .dropzone strong { font-size: 14px; font-weight: 500; color: var(--foreground); }
        .dropzone .hint { font-size: 12px; color: var(--muted-foreground); line-height: 1.6; }
        #kb-file-meta { font-size: 13px; color: var(--blue); font-weight: 500; max-width: 100%; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .kb-status { margin-top: 16px; padding: 12px 16px; border-radius: var(--radius); border: 1px solid var(--border); font-size: 13px; line-height: 1.6; overflow-wrap: anywhere; }
        .kb-status.loading { background: rgba(96,165,250,0.1); border-color: rgba(96,165,250,0.4); color: #bfdbfe; }
        .kb-status.success { background: var(--mint-bg); border-color: rgba(52,211,153,0.4); color: #a7f3d0; }
        .kb-status.warning { background: var(--amber-bg); border-color: rgba(251,191,36,0.4); color: #fde68a; }
        .kb-status.error { background: hsl(0 62.8% 30.6% / 0.2); border-color: rgba(248,113,113,0.45); color: #fecaca; }
        .kb-table-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin: 28px 0 12px; }
        /* ui/table: w-full text-sm, header border-b, sel p-4 align-middle;
           di panel sempit dipadatkan jadi baris kartu ala Dribbble */
        .doc-cols { display: grid; grid-template-columns: minmax(0,1fr) 104px 52px 36px; gap: 12px; align-items: center; padding: 0 16px 10px; border-bottom: 1px solid var(--border); margin-bottom: 12px; }
        .doc-cols .section-label { font-size: 11px; }
        .doc-list { display: flex; flex-direction: column; gap: 10px; }
        .doc-card { display: grid; grid-template-columns: minmax(0,1fr) 104px 52px 36px; gap: 12px; align-items: center; border: 1px solid var(--border); border-radius: var(--radius); background: var(--card); box-shadow: 0 1px 2px rgba(0,0,0,0.4); padding: 14px 16px; transition: background .15s; }
        .doc-card:hover { background: hsl(217.2 32.6% 13%); }
        .doc-main { display: flex; align-items: center; gap: 12px; min-width: 0; }
        .doc-icon { width: 36px; height: 36px; border-radius: calc(var(--radius) - 2px); display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
        .doc-icon.blue { background: rgba(96,165,250,0.14); color: var(--blue); }
        .doc-icon.orange { background: rgba(251,146,60,0.14); color: #fb923c; }
        .doc-icon.mint { background: var(--mint-bg); color: var(--mint); }
        .doc-text { min-width: 0; flex: 1; }
        .doc-name-row { display: flex; align-items: center; gap: 8px; min-width: 0; }
        .doc-name { font-size: 14px; font-weight: 500; color: var(--foreground); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .doc-meta { font-size: 12px; color: var(--muted-foreground); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .doc-chunks { font-size: 14px; color: var(--foreground); font-weight: 500; text-align: left; }
        .doc-chunks small { display: block; font-size: 11px; color: var(--muted-foreground); font-weight: 400; }
        .btn-delete { background: none; border: none; color: var(--muted-foreground); cursor: pointer; height: 36px; width: 36px; border-radius: calc(var(--radius) - 2px); display: inline-flex; align-items: center; justify-content: center; }
        .btn-delete:hover:not(:disabled) { color: var(--danger); background: hsl(0 62.8% 30.6% / 0.25); }
        .btn-delete:disabled { opacity: 0.3; cursor: not-allowed; }
        .kb-empty { font-size: 14px; color: var(--muted-foreground); text-align: center; padding: 32px 16px; }
        .kb-foot { border-top: 1px solid var(--border); padding: 14px 24px; display: flex; gap: 24px; font-size: 13px; color: var(--muted-foreground); flex-shrink: 0; }
        .kb-foot b { color: var(--foreground); font-weight: 600; }

        /* ===== Panel kanan Chat (Dribbble: header AI Assistant + RAG
               Active, kartu asisten, bubble user gelap/terang kontras,
               input membulat + tombol kirim kotak, disclaimer;
               rag-web-ui chat: bubble max-w-[80%] rounded-lg px-4 py-2,
               avatar h-8 w-8 rounded-full, input h-10 rounded-md
               border-input, tombol bg-primary) ===== */
        .chat-panel { flex: 1; display: flex; flex-direction: column; background: hsl(222.2 84% 5.8%); min-width: 0; }
        .chat-header { height: 64px; padding: 0 24px; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-shrink: 0; }
        .chat-title-box { display: flex; align-items: center; gap: 12px; min-width: 0; }
        .chat-avatar { width: 36px; height: 36px; border-radius: 999px; background: var(--secondary); border: 1px solid var(--border); display: flex; align-items: center; justify-content: center; color: var(--foreground); flex-shrink: 0; }
        .chat-title { font-size: 15px; font-weight: 600; color: var(--foreground); line-height: 1.25; }
        .rag-indicator { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted-foreground); margin-top: 2px; white-space: nowrap; }
        .rag-dot { width: 8px; height: 8px; border-radius: 999px; background: var(--mint); box-shadow: 0 0 8px rgba(52,211,153,0.6); flex-shrink: 0; }
        .rag-indicator.off .rag-dot { background: hsl(215 16% 47%); box-shadow: none; }
        .chat-controls { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }
        /* ui/select + ui/input: h-10 rounded-md border border-input
           bg-background px-3 text-sm */
        .model-select-wrapper { position: relative; display: inline-flex; align-items: center; height: 40px; background: var(--background); border: 1px solid var(--input); border-radius: calc(var(--radius) - 2px); padding: 0 32px 0 12px; }
        .model-select-wrapper:focus-within { outline: 2px solid var(--ring); outline-offset: 2px; }
        .model-select-dropdown { background: transparent; border: none; color: var(--foreground); font-size: 14px; font-weight: 500; cursor: pointer; outline: none; appearance: none; -webkit-appearance: none; }
        .model-select-dropdown option { background: var(--popover); color: var(--foreground); }
        .model-select-arrow { position: absolute; right: 10px; pointer-events: none; color: var(--muted-foreground); display: flex; }
        .rag-toggle-wrapper { display: inline-flex; align-items: center; gap: 10px; height: 40px; background: var(--background); border: 1px solid var(--input); border-radius: calc(var(--radius) - 2px); padding: 0 12px; cursor: pointer; user-select: none; font-size: 14px; font-weight: 500; }
        /* ui/switch: h-6 w-11 rounded-full, thumb h-5 w-5
           translate-x-5 saat checked */
        .rag-toggle-switch { position: relative; width: 44px; height: 24px; flex-shrink: 0; }
        .rag-toggle-switch input { opacity: 0; width: 0; height: 0; position: absolute; }
        .rag-toggle-slider { position: absolute; inset: 0; background: var(--input); border: 2px solid transparent; border-radius: 999px; transition: background .18s; }
        .rag-toggle-slider::before { content: ''; position: absolute; width: 20px; height: 20px; border-radius: 999px; background: var(--background); box-shadow: 0 4px 10px rgba(0,0,0,0.45); top: 0; left: 0; transition: transform .18s; }
        .rag-toggle-switch input:checked + .rag-toggle-slider { background: var(--mint); }
        .rag-toggle-switch input:checked + .rag-toggle-slider::before { transform: translateX(20px); background: #fff; }
        .rag-toggle-state { color: var(--mint); min-width: 32px; }
        .rag-toggle-wrapper.rag-off .rag-toggle-state { color: var(--muted-foreground); }
        .chat-scroll { flex: 1; overflow-y: auto; padding: 32px 32px 24px; }
        .chat-inner { max-width: 768px; margin: 0 auto; }
        .zero-state { display: flex; flex-direction: column; align-items: center; text-align: center; padding-top: 4vh; }
        .zero-icon { width: 56px; height: 56px; border-radius: 999px; background: var(--muted); border: 1px solid var(--border); display: flex; align-items: center; justify-content: center; color: var(--foreground); margin-bottom: 20px; }
        .zero-title { font-size: 24px; font-weight: 600; letter-spacing: -0.02em; color: var(--foreground); line-height: 1.3; max-width: 560px; }
        .zero-sub { font-size: 14px; color: var(--muted-foreground); line-height: 1.65; max-width: 560px; margin: 12px 0 32px; }
        .suggestions { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; width: 100%; }
        .prompt-card { border: 1px solid var(--border); border-radius: var(--radius); background: var(--card); box-shadow: 0 1px 2px rgba(0,0,0,0.4); padding: 20px; text-align: left; cursor: pointer; transition: background .15s; color: inherit; }
        .prompt-card:hover { background: hsl(217.2 32.6% 12%); }
        .prompt-card-icon { color: var(--muted-foreground); margin-bottom: 12px; display: flex; }
        .prompt-card-title { font-size: 15px; font-weight: 600; letter-spacing: -0.01em; color: var(--foreground); margin-bottom: 6px; }
        .prompt-card-desc { font-size: 13px; color: var(--muted-foreground); line-height: 1.6; }
        #messages-feed { display: none; flex-direction: column; gap: 24px; }
        .turn-row { display: flex; gap: 12px; }
        .turn-row.user { flex-direction: row-reverse; }
        .avatar-box { width: 32px; height: 32px; border-radius: 999px; background: var(--muted); border: 1px solid var(--border); display: flex; align-items: center; justify-content: center; color: var(--muted-foreground); flex-shrink: 0; margin-top: 2px; }
        .turn-row.user .avatar-box { background: var(--primary); color: var(--primary-foreground); border: none; }
        .message-body { max-width: 80%; min-width: 0; }
        .turn-row.user .message-body { display: flex; flex-direction: column; align-items: flex-end; }
        .user-bubble { background: var(--primary); color: var(--primary-foreground); border-radius: var(--radius); padding: 10px 16px; font-size: 14px; line-height: 1.65; overflow-wrap: anywhere; white-space: pre-wrap; }
        .assistant-card { border: 1px solid var(--border); border-radius: var(--radius); background: var(--card); box-shadow: 0 1px 2px rgba(0,0,0,0.4); padding: 16px 20px; }
        .assistant-card.refusal { border-color: rgba(251,191,36,0.5); background: rgba(251,191,36,0.05); }
        .refusal-label { display: flex; align-items: center; gap: 7px; font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--amber); margin-bottom: 10px; }
        .msg-time { font-size: 11px; color: hsl(215 16% 52%); margin-top: 8px; }
        .assistant-content { font-size: 14px; line-height: 1.7; color: var(--foreground); overflow-wrap: anywhere; }
        .assistant-content p { margin-bottom: 10px; }
        .assistant-content p:last-child { margin-bottom: 0; }
        .assistant-content ul, .assistant-content ol { margin: 6px 0 10px 20px; }
        .assistant-content li { margin-bottom: 4px; }
        .assistant-content strong { color: var(--foreground); font-weight: 600; }
        .assistant-content a { color: var(--blue); text-underline-offset: 4px; }
        .assistant-content code { background: var(--muted); border-radius: 4px; padding: 2px 6px; font-size: 13px; font-family: ui-monospace, Consolas, monospace; }
        .assistant-content pre { background: hsl(222.2 84% 3.5%); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px; overflow-x: auto; margin: 12px 0; }
        .assistant-content pre code { background: none; padding: 0; }
        .code-container { margin: 12px 0; }
        .code-header { display: flex; justify-content: space-between; align-items: center; background: var(--muted); border: 1px solid var(--border); border-bottom: none; border-radius: var(--radius) var(--radius) 0 0; padding: 8px 16px; font-size: 12px; font-weight: 500; color: var(--muted-foreground); }
        .code-container pre { margin: 0; border-radius: 0 0 var(--radius) var(--radius); }
        .copy-code-btn { background: none; border: none; color: var(--muted-foreground); cursor: pointer; font-size: 12px; font-weight: 500; display: inline-flex; align-items: center; gap: 5px; }
        .copy-code-btn:hover { color: var(--foreground); }
        /* chat/answer: sitasi sebagai chip/tautan sumber di bawah jawaban */
        .citations { margin-top: 16px; border-top: 1px solid var(--border); padding-top: 12px; }
        .citations .section-label { display: block; margin-bottom: 10px; }
        .citation-chips { display: flex; flex-wrap: wrap; gap: 8px; }
        .citation-chip { display: inline-flex; align-items: center; gap: 7px; max-width: 100%; background: hsl(217.2 32.6% 17.5% / 0.6); border: 1px solid var(--border); color: var(--blue); border-radius: calc(var(--radius) - 2px); padding: 6px 10px; font-size: 12px; font-weight: 500; }
        .citation-chip span { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .message-action-bar { display: flex; gap: 4px; margin-top: 10px; }
        .action-chip-btn { background: none; border: none; color: var(--muted-foreground); cursor: pointer; padding: 6px 8px; border-radius: calc(var(--radius) - 2px); font-size: 12px; font-weight: 500; display: inline-flex; align-items: center; gap: 5px; }
        .action-chip-btn:hover, .action-chip-btn.active { background: var(--accent); color: var(--accent-foreground); }
        .thinking { display: flex; align-items: center; gap: 10px; font-size: 14px; color: var(--muted-foreground); padding: 6px 2px; }
        .dot-flashing { display: inline-flex; gap: 4px; }
        .dot-flashing span { width: 8px; height: 8px; border-radius: 999px; background: var(--primary); animation: bounce 1s infinite; }
        .dot-flashing span:nth-child(2) { animation-delay: 0.15s; }
        .dot-flashing span:nth-child(3) { animation-delay: 0.3s; }
        @keyframes bounce { 0%, 100% { transform: translateY(0); opacity: 0.5; } 50% { transform: translateY(-4px); opacity: 1; } }
        .input-zone { padding: 16px 32px 18px; flex-shrink: 0; }
        .input-inner { max-width: 768px; margin: 0 auto; }
        .input-box { display: flex; align-items: flex-end; gap: 8px; background: var(--background); border: 1px solid var(--input); border-radius: 12px; padding: 8px; box-shadow: 0 10px 30px rgba(0,0,0,0.4); }
        .input-box:focus-within { outline: 2px solid var(--ring); outline-offset: 2px; }
        .btn-attach { background: none; border: none; color: var(--muted-foreground); cursor: pointer; height: 40px; width: 40px; border-radius: calc(var(--radius) - 2px); display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; }
        .btn-attach:hover { background: var(--accent); color: var(--accent-foreground); }
        #chat-input { flex: 1; background: none; border: none; outline: none; resize: none; color: var(--foreground); font-size: 14px; line-height: 1.55; max-height: 170px; padding: 10px 4px; min-width: 0; }
        #chat-input::placeholder { color: var(--muted-foreground); }
        .btn-send { width: 40px; height: 40px; border-radius: calc(var(--radius) - 2px); border: none; background: var(--primary); color: var(--primary-foreground); cursor: pointer; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; transition: background .15s, opacity .15s; }
        .btn-send:hover:not(:disabled) { background: hsl(210 40% 90%); }
        .btn-send:disabled { opacity: 0.5; cursor: not-allowed; }
        .btn-send.is-streaming { background: hsl(0 62.8% 50.6%); color: #fff; opacity: 1; }
        .disclaimer { font-size: 12px; color: hsl(215 16% 52%); text-align: center; margin-top: 12px; }
        @media (max-width: 1280px) { .kb-panel { width: 400px; min-width: 400px; } }
        @media (max-width: 1080px) {
            .sidebar { display: none; }
            .kb-panel { display: none; }
            .kb-panel.open { display: flex; position: absolute; left: 0; top: 0; bottom: 0; z-index: 60; box-shadow: 16px 0 40px rgba(0,0,0,0.55); }
            .suggestions { grid-template-columns: 1fr; }
            .chat-scroll, .input-zone { padding-left: 16px; padding-right: 16px; }
        }
    </style>
</head>
<body>

    <!-- ============ SIDEBAR KIRI ============ -->
    <aside class="sidebar" id="sidebar">
        <a href="/" class="brand">
            <div class="brand-mark"><i data-lucide="sparkles" style="width:18px;height:18px;"></i></div>
            <div>
                <div class="brand-title">S.O.N.A.R AI</div>
                <div class="brand-tag">Social Net Analyst</div>
            </div>
        </a>
        <nav class="nav" aria-label="Navigasi S.O.N.A.R">
            <div class="section-label">Workspace</div>
            <a href="/" class="nav-item active"><i data-lucide="message-square" style="width:20px;height:20px;"></i> <span>Chat</span><span class="nav-dot"></span></a>
            <button class="nav-item" onclick="focusKnowledgeBase()"><i data-lucide="library" style="width:20px;height:20px;"></i> Knowledge Base</button>
            <a href="/data-operasional" class="nav-item"><i data-lucide="database" style="width:20px;height:20px;"></i> Data Operasional</a>
            <a href="/docs" target="_blank" rel="noopener" class="nav-item"><i data-lucide="book-open" style="width:20px;height:20px;"></i> Dokumentasi API</a>
            <a href="http://localhost:5601" target="_blank" rel="noopener" class="nav-item"><i data-lucide="layout-dashboard" style="width:20px;height:20px;"></i> OpenSearch Dashboards</a>
        </nav>
        <div class="history-section" id="history-list">
            <div class="section-label">Riwayat Analisis</div>
        </div>
        <div class="sidebar-status">
            <div class="section-label">Status Sistem</div>
            <div class="status-row">
                <span class="status-left"><span class="status-dot" id="ollama-dot"></span><span id="ollama-text">Ollama</span></span>
                <span class="status-value" id="sidebar-model-badge">__OLLAMA_MODEL__</span>
            </div>
            <div class="status-row">
                <span class="status-left"><span class="status-dot" id="gemini-dot"></span><span>Gemini</span></span>
                <span class="status-value" id="gemini-state">memeriksa...</span>
            </div>
            <div class="status-row">
                <span class="status-left"><span class="status-dot" id="opensearch-dot"></span><span>OpenSearch</span></span>
                <span class="status-value" id="opensearch-state">memeriksa...</span>
            </div>
        </div>
    </aside>

    <!-- ============ PANEL TENGAH: KNOWLEDGE BASE ============ -->
    <section class="kb-panel" id="kb-panel" aria-label="Knowledge Base">
        <div class="kb-scroll">
            <nav class="breadcrumb" aria-label="Breadcrumb" style="margin-bottom:14px;">
                <span>Beranda</span><span class="crumb-sep">›</span><span class="crumb-current">Knowledge Base</span>
            </nav>
            <div class="kb-head">
                <h2>Upload Knowledge</h2>
                <button class="btn-icon" onclick="loadDocuments()" title="Muat ulang daftar dokumen"><i data-lucide="refresh-cw" style="width:15px;height:15px;"></i></button>
            </div>
            <p class="kb-sub">Dokumen SOP yang jadi referensi jawaban RAG. Unggah dokumen baru, chat langsung bisa menjawab dari isinya.</p>

            <label class="dropzone" id="dropzone" for="kb-file-input">
                <span class="dropzone-icon"><i data-lucide="upload-cloud" style="width:22px;height:22px;"></i></span>
                <strong>Klik untuk unggah atau seret file ke sini</strong>
                <span id="kb-file-meta" hidden></span>
                <span class="hint">SOP .md, .txt, .pdf masuk knowledge base<br>Dataset komentar .csv masuk index sentimen<br>Maksimal 10 MB</span>
            </label>
            <input id="kb-file-input" type="file" accept=".md,.txt,.pdf,.csv" hidden>
            <div id="kb-status" class="kb-status" role="status" aria-live="polite" hidden></div>

            <div class="kb-table-head">
                <span class="section-label">Dokumen</span>
                <button class="btn" onclick="document.getElementById('kb-file-input').click()"><i data-lucide="plus" style="width:16px;height:16px;"></i> Tambah Baru</button>
            </div>
            <div class="doc-cols">
                <span class="section-label">Nama File</span>
                <span class="section-label">Status</span>
                <span class="section-label">Chunk</span>
                <span></span>
            </div>
            <div class="doc-list" id="doc-list">
                <div class="kb-empty">Memuat daftar dokumen...</div>
            </div>
        </div>
        <div class="kb-foot">
            <span><b id="kb-chunk-count">–</b> chunk SOP</span>
            <span><b id="kb-comment-count">–</b> komentar terindeks</span>
        </div>
    </section>

    <!-- ============ PANEL KANAN: CHAT ============ -->
    <main class="chat-panel">
        <header class="chat-header">
            <div class="chat-title-box">
                <div class="chat-avatar"><i data-lucide="bot" style="width:18px;height:18px;"></i></div>
                <div>
                    <div class="chat-title">Asisten S.O.N.A.R</div>
                    <div class="rag-indicator" id="rag-indicator">
                        <span class="rag-dot"></span><span id="rag-indicator-text">RAG Aktif — jawaban hanya dari dokumen</span>
                    </div>
                </div>
            </div>
            <div class="chat-controls">
                <div class="model-select-wrapper" title="Ganti model AI">
                    <select id="model-selector" class="model-select-dropdown" onchange="onModelChange(this.value)">
                        <option value="llama3.2:3b">Meta Llama 3.2 (3B)</option>
                        <option value="qwen2.5:3b">Qwen 2.5 (3B)</option>
                        <option value="__GEMINI_MODEL__">Gemini Flash (gratis)</option>
                    </select>
                    <span class="model-select-arrow"><i data-lucide="chevron-down" style="width:14px;height:14px;"></i></span>
                </div>
                <label class="rag-toggle-wrapper" id="agent-toggle-wrapper" title="Mode Agent (LangGraph): model memutuskan sendiri kapan memanggil tool pencarian SOP. Mode Chat: pipeline RAG biasa.">
                    <span>Agent</span>
                    <span class="rag-toggle-switch">
                        <input type="checkbox" id="agent-toggle" onchange="onAgentToggle(this.checked)">
                        <span class="rag-toggle-slider"></span>
                    </span>
                    <span class="rag-toggle-state" id="agent-toggle-state">Mati</span>
                </label>
                <label class="rag-toggle-wrapper" id="rag-toggle-wrapper" title="RAG aktif: jawaban hanya dari dokumen/SOP. RAG mati: jawaban bebas dari pengetahuan model.">
                    <span>RAG</span>
                    <span class="rag-toggle-switch">
                        <input type="checkbox" id="rag-toggle" checked onchange="onRagToggle(this.checked)">
                        <span class="rag-toggle-slider"></span>
                    </span>
                    <span class="rag-toggle-state" id="rag-toggle-state">Aktif</span>
                </label>
                <button class="btn-icon" onclick="startNewChat()" title="Obrolan baru"><i data-lucide="square-pen" style="width:18px;height:18px;"></i></button>
            </div>
        </header>

        <div class="chat-scroll" id="chat-scroll-area">
            <div class="chat-inner">
                <div class="zero-state" id="zero-state">
                    <div class="zero-icon"><i data-lucide="compass" style="width:28px;height:28px;"></i></div>
                    <h1 class="zero-title">Mau analisis isu media sosial apa hari ini?</h1>
                    <p class="zero-sub">Investigasi sentimen publik, akar masalah keluhan pelanggan, dan rekomendasi respons mitigasi krisis komunikasi. Mode RAG aktif berarti jawaban hanya dari dokumen di knowledge base.</p>
                    <div class="suggestions">
                        <button class="prompt-card" onclick="sendSuggestion('Apa akar penyebab utama lonjakan keluhan transaksi QRIS yang timeout dan gagal belakangan ini?')">
                            <span class="prompt-card-icon"><i data-lucide="credit-card" style="width:19px;height:19px;"></i></span>
                            <div class="prompt-card-title">Isu Transaksi QRIS Gagal</div>
                            <div class="prompt-card-desc">Analisis faktor pemicu kegagalan payment gateway dan sentimen saldo terpotong.</div>
                        </button>
                        <button class="prompt-card" onclick="sendSuggestion('Bagaimana respon netizen terhadap update aplikasi v2.4 dan keluhan performa lag atau force close?')">
                            <span class="prompt-card-icon"><i data-lucide="smartphone" style="width:19px;height:19px;"></i></span>
                            <div class="prompt-card-title">Respon Update App v2.4</div>
                            <div class="prompt-card-desc">Review keluhan bug, crash, dan perubahan UX pasca pembaruan versi.</div>
                        </button>
                        <button class="prompt-card" onclick="sendSuggestion('Mengapa netizen banyak mengeluhkan respon Customer Service yang lambat dan jawaban bot yang berulang?')">
                            <span class="prompt-card-icon"><i data-lucide="headphones" style="width:19px;height:19px;"></i></span>
                            <div class="prompt-card-title">Analisis Komplain CS</div>
                            <div class="prompt-card-desc">Kajian waktu respon layanan pelanggan dan sentimen penanganan tiket kendala.</div>
                        </button>
                        <button class="prompt-card" onclick="sendSuggestion('Berikan rekomendasi rencana holding statement dan strategi mitigasi krisis komunikasi untuk meredakan komplain massal.')">
                            <span class="prompt-card-icon"><i data-lucide="shield" style="width:19px;height:19px;"></i></span>
                            <div class="prompt-card-title">Mitigasi Krisis Komunikasi</div>
                            <div class="prompt-card-desc">Rekomendasi pernyataan resmi dan mitigasi taktis lintas tim teknis dan PR.</div>
                        </button>
                    </div>
                </div>
                <div id="messages-feed"></div>
            </div>
        </div>

        <div class="input-zone">
            <div class="input-inner">
                <div class="input-box">
                    <button class="btn-attach" title="Unggah dokumen ke knowledge base" onclick="document.getElementById('kb-file-input').click()">
                        <i data-lucide="paperclip" style="width:18px;height:18px;"></i>
                    </button>
                    <textarea id="chat-input" placeholder="Tanyakan soal insiden, SOP, atau sentimen netizen... (Shift + Enter untuk baris baru)" rows="1"></textarea>
                    <button id="btn-send" class="btn-send" title="Kirim pesan (Enter)" onclick="handleSendClick()">
                        <i data-lucide="arrow-up" style="width:18px;height:18px;"></i>
                    </button>
                </div>
                <div class="disclaimer">S.O.N.A.R dapat membuat kesalahan. Verifikasi informasi penting dari dokumen sumbernya.</div>
            </div>
        </div>
    </main>

    <script>
        const chatInput = document.getElementById('chat-input');
        const btnSend = document.getElementById('btn-send');
        const chatScrollArea = document.getElementById('chat-scroll-area');
        const zeroState = document.getElementById('zero-state');
        const messagesFeed = document.getElementById('messages-feed');
        const historyList = document.getElementById('history-list');

        let isStreaming = false;
        let currentAbortController = null;
        let activeSessionId = null;
        let sessions = [];
        let currentSelectedModel = localStorage.getItem('sonar_selected_model') || '__OLLAMA_MODEL__';
        let useRag = localStorage.getItem('sonar_use_rag') !== 'false';
        let agentMode = localStorage.getItem('sonar_agent_mode') === 'true';

        // Penolakan deterministik backend (gerbang relevansi gagal, tanpa
        // LLM). Dikenali dari awal teks persisnya supaya tampil sebagai
        // kartu peringatan, bukan jawaban model biasa.
        const REFUSAL_PREFIX = 'Maaf, informasi tersebut tidak ada di dokumen';

        function refreshIcons() { if (window.lucide) window.lucide.createIcons(); }
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text == null ? '' : String(text);
            return div.innerHTML;
        }
        function formatTime(ts) {
            if (!ts) return '';
            const d = new Date(ts);
            if (isNaN(d)) return '';
            return d.toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' });
        }

        // ================= RAG TOGGLE & MODEL =================
        function onRagToggle(checked) {
            useRag = checked;
            localStorage.setItem('sonar_use_rag', checked ? 'true' : 'false');
            updateRagToggle();
        }
        function updateRagToggle() {
            const toggle = document.getElementById('rag-toggle');
            const wrapper = document.getElementById('rag-toggle-wrapper');
            const state = document.getElementById('rag-toggle-state');
            const indicator = document.getElementById('rag-indicator');
            const indicatorText = document.getElementById('rag-indicator-text');
            if (toggle) toggle.checked = useRag;
            if (wrapper) wrapper.classList.toggle('rag-off', !useRag);
            if (state) state.textContent = useRag ? 'Aktif' : 'Mati';
            if (indicator) indicator.classList.toggle('off', !useRag);
            if (indicatorText && !agentMode) indicatorText.textContent = useRag
                ? 'RAG Aktif — jawaban hanya dari dokumen'
                : 'RAG Mati — jawaban bebas dari pengetahuan model';
        }
        function onAgentToggle(checked) {
            agentMode = checked;
            localStorage.setItem('sonar_agent_mode', checked ? 'true' : 'false');
            updateAgentToggle();
        }
        function updateAgentToggle() {
            const toggle = document.getElementById('agent-toggle');
            const wrapper = document.getElementById('agent-toggle-wrapper');
            const state = document.getElementById('agent-toggle-state');
            const indicator = document.getElementById('rag-indicator');
            const indicatorText = document.getElementById('rag-indicator-text');
            if (toggle) toggle.checked = agentMode;
            if (wrapper) wrapper.classList.toggle('rag-off', !agentMode);
            if (state) state.textContent = agentMode ? 'Aktif' : 'Mati';
            if (agentMode && indicatorText) {
                indicatorText.textContent = 'Mode Agent — model memutuskan kapan mencari SOP';
                if (indicator) indicator.classList.remove('off');
            } else {
                updateRagToggle();
            }
        }
        function onModelChange(newModel) {
            currentSelectedModel = newModel;
            localStorage.setItem('sonar_selected_model', newModel);
            updateModelBadges();
        }
        function updateModelBadges() {
            const selector = document.getElementById('model-selector');
            if (selector && selector.value !== currentSelectedModel) selector.value = currentSelectedModel;
            const badge = document.getElementById('sidebar-model-badge');
            if (badge) badge.textContent = currentSelectedModel;
        }

        marked.setOptions({
            breaks: true,
            gfm: true,
            highlight: function(code, lang) {
                if (lang && hljs.getLanguage(lang)) return hljs.highlight(code, { language: lang }).value;
                return hljs.highlightAuto(code).value;
            }
        });

        // ================= SITASI & PENOLAKAN =================
        // Footer sumber deterministik backend berbentuk:
        //   \n\nSumber: [source: nama-file.md], [source: comment-...]
        // Pisahkan dari isi jawaban lalu tampilkan sebagai kartu sitasi.
        // Label [source: ...] inline di tengah jawaban juga dikumpulkan.
        function splitCitations(rawText) {
            let text = rawText || '';
            const labels = [];
            const footerMatch = text.match(/\n+Sumber:\s*((?:\[source:[^\]]+\][,\s]*)+)\s*$/);
            if (footerMatch) {
                text = text.slice(0, footerMatch.index).trimEnd();
            }
            const re = /\[source:\s*([^|\]]+?)(?:\s*\|[^\]]*)?\]/g;
            let m;
            const scanText = footerMatch ? footerMatch[1] : text;
            while ((m = re.exec(scanText)) !== null) {
                const label = m[1].trim();
                if (label && !labels.includes(label)) labels.push(label);
            }
            // Label inline di badan jawaban diganti penanda ringkas.
            text = text.replace(/\[source:\s*([^|\]]+?)(?:\s*\|[^\]]*)?\]/g, (full, label) => {
                const clean = label.trim();
                if (clean && !labels.includes(clean)) labels.push(clean);
                return '';
            }).replace(/[ \t]{2,}/g, ' ').trim();
            return { text, labels };
        }
        function isRefusal(rawText) {
            return (rawText || '').trimStart().startsWith(REFUSAL_PREFIX);
        }
        function renderAssistantHtml(rawText) {
            const { text, labels } = splitCitations(rawText);
            let html = formatMarkdownWithCodeCopy(text);
            if (labels.length > 0) {
                const chips = labels.map(label =>
                    `<span class="citation-chip" title="${escapeHtml(label)}"><i data-lucide="file-text" style="width:13px;height:13px;flex-shrink:0;"></i><span>${escapeHtml(label)}</span></span>`
                ).join('');
                html += `<div class="citations"><span class="section-label">Sumber Dokumen</span><div class="citation-chips">${chips}</div></div>`;
            }
            return html;
        }

        function formatMarkdownWithCodeCopy(rawText) {
            if (!rawText) return '';
            const temp = document.createElement('div');
            temp.innerHTML = marked.parse(rawText);
            temp.querySelectorAll('pre').forEach(pre => {
                const codeEl = pre.querySelector('code');
                const langClass = codeEl ? Array.from(codeEl.classList).find(c => c.startsWith('language-')) : null;
                const langName = langClass ? langClass.replace('language-', '') : 'CODE';
                const container = document.createElement('div');
                container.className = 'code-container';
                const header = document.createElement('div');
                header.className = 'code-header';
                header.innerHTML = `<span>${escapeHtml(langName)}</span><button class="copy-code-btn" onclick="copyCodeSnippet(this)"><i data-lucide="copy" style="width:13px;height:13px;"></i> Salin Kode</button>`;
                pre.parentNode.insertBefore(container, pre);
                container.appendChild(header);
                container.appendChild(pre);
            });
            return temp.innerHTML;
        }
        window.copyCodeSnippet = function(button) {
            const pre = button.closest('.code-container').querySelector('pre code');
            if (!pre) return;
            navigator.clipboard.writeText(pre.innerText).then(() => {
                const original = button.innerHTML;
                button.innerHTML = '<i data-lucide="check" style="width:13px;height:13px;color:#34d399;"></i> Tersalin!';
                refreshIcons();
                setTimeout(() => { button.innerHTML = original; refreshIcons(); }, 2000);
            });
        };
        // ================= SESI & RIWAYAT =================
        function loadSessionsFromStorage() {
            try {
                const stored = localStorage.getItem('sonar_sessions');
                sessions = stored ? JSON.parse(stored) : [];
            } catch (e) { sessions = []; }
        }
        function saveSessionsToStorage() {
            try { localStorage.setItem('sonar_sessions', JSON.stringify(sessions)); } catch (e) {}
        }
        function getActiveSession() { return sessions.find(s => s.id === activeSessionId); }
        function renderSessionsList() {
            historyList.innerHTML = '<div class="section-label">Riwayat Analisis</div>';
            if (sessions.length === 0) {
                const empty = document.createElement('div');
                empty.style.cssText = 'font-size:12px;color:var(--text-3);padding:6px 10px;font-style:italic;';
                empty.textContent = 'Belum ada riwayat obrolan.';
                historyList.appendChild(empty);
                return;
            }
            sessions.forEach(sess => {
                const item = document.createElement('div');
                item.className = 'history-item' + (sess.id === activeSessionId ? ' active' : '');
                item.onclick = (e) => { if (!e.target.closest('.history-btn')) switchSession(sess.id); };
                const titleBox = document.createElement('div');
                titleBox.className = 'history-title';
                titleBox.title = sess.title;
                titleBox.innerHTML = `<i data-lucide="message-square" style="width:14px;height:14px;flex-shrink:0;"></i><span>${escapeHtml(sess.title)}</span>`;
                const actions = document.createElement('div');
                actions.className = 'history-actions';
                const del = document.createElement('button');
                del.className = 'history-btn';
                del.title = 'Hapus obrolan';
                del.innerHTML = '<i data-lucide="trash-2" style="width:13px;height:13px;"></i>';
                del.onclick = (e) => { e.stopPropagation(); deleteSession(sess.id); };
                actions.appendChild(del);
                item.appendChild(titleBox);
                item.appendChild(actions);
                historyList.appendChild(item);
            });
            refreshIcons();
        }
        function switchSession(sessionId) {
            if (isStreaming) return;
            activeSessionId = sessionId;
            renderSessionsList();
            renderActiveSessionMessages();
        }
        function deleteSession(sessionId) {
            if (!confirm('Hapus sesi obrolan ini?')) return;
            sessions = sessions.filter(s => s.id !== sessionId);
            saveSessionsToStorage();
            if (activeSessionId === sessionId) activeSessionId = sessions.length > 0 ? sessions[0].id : null;
            renderSessionsList();
            renderActiveSessionMessages();
        }
        function startNewChat() {
            if (isStreaming && currentAbortController) currentAbortController.abort();
            activeSessionId = null;
            renderSessionsList();
            renderActiveSessionMessages();
            chatInput.value = '';
            autoResizeTextarea();
            chatInput.focus();
        }
        function renderActiveSessionMessages() {
            const current = getActiveSession();
            messagesFeed.innerHTML = '';
            if (!current || current.messages.length === 0) {
                zeroState.style.display = 'flex';
                messagesFeed.style.display = 'none';
            } else {
                zeroState.style.display = 'none';
                messagesFeed.style.display = 'flex';
                current.messages.forEach(msg => renderMessageBubble(msg.role, msg.content, msg.ts));
                chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
            }
            refreshIcons();
        }

        // ================= RENDER PESAN =================
        function renderMessageBubble(role, content, ts) {
            const turnRow = document.createElement('div');
            turnRow.className = 'turn-row ' + role;
            const avatar = document.createElement('div');
            avatar.className = 'avatar-box';
            avatar.innerHTML = role === 'assistant'
                ? '<i data-lucide="sparkles" style="width:15px;height:15px;"></i>'
                : '<i data-lucide="user" style="width:15px;height:15px;"></i>';
            const body = document.createElement('div');
            body.className = 'message-body';
            if (role === 'user') {
                const bubble = document.createElement('div');
                bubble.className = 'user-bubble';
                bubble.textContent = content;
                body.appendChild(bubble);
            } else {
                const card = document.createElement('div');
                card.className = 'assistant-card' + (isRefusal(content) ? ' refusal' : '');
                if (isRefusal(content)) {
                    card.innerHTML = '<div class="refusal-label"><i data-lucide="alert-triangle" style="width:14px;height:14px;"></i> Di luar konteks dokumen</div>';
                }
                const contentEl = document.createElement('div');
                contentEl.className = 'assistant-content';
                contentEl.innerHTML = renderAssistantHtml(content);
                card.appendChild(contentEl);
                body.appendChild(card);
                body.appendChild(createMessageActionBar(content));
            }
            const time = formatTime(ts);
            if (time) {
                const timeEl = document.createElement('div');
                timeEl.className = 'msg-time';
                timeEl.textContent = time;
                body.appendChild(timeEl);
            }
            turnRow.appendChild(avatar);
            turnRow.appendChild(body);
            messagesFeed.appendChild(turnRow);
            refreshIcons();
            return { turnRow, body };
        }
        function createMessageActionBar(text) {
            const bar = document.createElement('div');
            bar.className = 'message-action-bar';
            const btnCopy = document.createElement('button');
            btnCopy.className = 'action-chip-btn';
            btnCopy.innerHTML = '<i data-lucide="copy" style="width:14px;height:14px;"></i><span>Salin</span>';
            btnCopy.onclick = () => {
                navigator.clipboard.writeText(text).then(() => {
                    btnCopy.innerHTML = '<i data-lucide="check" style="width:14px;height:14px;color:#34d399;"></i><span>Tersalin!</span>';
                    refreshIcons();
                    setTimeout(() => {
                        btnCopy.innerHTML = '<i data-lucide="copy" style="width:14px;height:14px;"></i><span>Salin</span>';
                        refreshIcons();
                    }, 2000);
                });
            };
            const btnRegen = document.createElement('button');
            btnRegen.className = 'action-chip-btn';
            btnRegen.innerHTML = '<i data-lucide="rotate-ccw" style="width:14px;height:14px;"></i><span>Buat Ulang</span>';
            btnRegen.onclick = () => {
                const current = getActiveSession();
                if (current && current.messages.length >= 2) {
                    const lastUser = [...current.messages].reverse().find(m => m.role === 'user');
                    if (lastUser) { chatInput.value = lastUser.content; handleSendClick(); }
                }
            };
            const btnUp = document.createElement('button');
            btnUp.className = 'action-chip-btn';
            btnUp.innerHTML = '<i data-lucide="thumbs-up" style="width:14px;height:14px;"></i>';
            const btnDown = document.createElement('button');
            btnDown.className = 'action-chip-btn';
            btnDown.innerHTML = '<i data-lucide="thumbs-down" style="width:14px;height:14px;"></i>';
            btnUp.onclick = () => { btnUp.classList.toggle('active'); btnDown.classList.remove('active'); };
            btnDown.onclick = () => { btnDown.classList.toggle('active'); btnUp.classList.remove('active'); };
            bar.appendChild(btnCopy);
            bar.appendChild(btnRegen);
            bar.appendChild(btnUp);
            bar.appendChild(btnDown);
            return bar;
        }

        // ================= KIRIM & STREAMING =================
        function sendSuggestion(text) {
            chatInput.value = text;
            autoResizeTextarea();
            handleSendClick();
        }
        function setStreamingState(streaming) {
            isStreaming = streaming;
            if (streaming) {
                btnSend.disabled = false;
                btnSend.classList.add('is-streaming');
                btnSend.title = 'Stop generating';
                btnSend.innerHTML = '<i data-lucide="square" style="width:16px;height:16px;"></i>';
            } else {
                btnSend.classList.remove('is-streaming');
                btnSend.title = 'Kirim pesan (Enter)';
                btnSend.innerHTML = '<i data-lucide="arrow-up" style="width:18px;height:18px;"></i>';
                autoResizeTextarea();
            }
            refreshIcons();
        }
        async function handleSendClick() {
            if (isStreaming) {
                if (currentAbortController) currentAbortController.abort();
                setStreamingState(false);
                return;
            }
            const query = chatInput.value.trim();
            if (!query) return;
            let current = getActiveSession();
            if (!current) {
                const newId = 'sess_' + Date.now();
                current = {
                    id: newId,
                    title: query.length > 32 ? query.substring(0, 32) + '...' : query,
                    createdAt: new Date().toISOString(),
                    messages: []
                };
                sessions.unshift(current);
                activeSessionId = newId;
                saveSessionsToStorage();
                renderSessionsList();
            }
            current.messages.push({ role: 'user', content: query, ts: Date.now() });
            saveSessionsToStorage();
            chatInput.value = '';
            autoResizeTextarea();
            zeroState.style.display = 'none';
            messagesFeed.style.display = 'flex';
            renderMessageBubble('user', query, Date.now());

            const turnRow = document.createElement('div');
            turnRow.className = 'turn-row assistant';
            const avatar = document.createElement('div');
            avatar.className = 'avatar-box';
            avatar.innerHTML = '<i data-lucide="sparkles" style="width:15px;height:15px;"></i>';
            const body = document.createElement('div');
            body.className = 'message-body';
            const thinking = document.createElement('div');
            thinking.className = 'thinking';
            thinking.innerHTML = `<span class="dot-flashing"><span></span><span></span><span></span></span><span>S.O.N.A.R (${escapeHtml(currentSelectedModel)}) ${agentMode ? 'mode Agent, memutuskan perlu tool atau tidak...' : (useRag ? 'sedang memproses konteks dokumen...' : 'menjawab tanpa RAG...')}</span>`;
            body.appendChild(thinking);
            const card = document.createElement('div');
            card.className = 'assistant-card';
            card.style.display = 'none';
            const contentEl = document.createElement('div');
            contentEl.className = 'assistant-content';
            card.appendChild(contentEl);
            body.appendChild(card);
            turnRow.appendChild(avatar);
            turnRow.appendChild(body);
            messagesFeed.appendChild(turnRow);
            refreshIcons();
            chatScrollArea.scrollTop = chatScrollArea.scrollHeight;

            setStreamingState(true);
            currentAbortController = new AbortController();
            let accumulated = '';
            const finishAssistant = (finalText) => {
                thinking.remove();
                card.style.display = 'block';
                card.classList.toggle('refusal', isRefusal(finalText));
                let prefix = '';
                if (isRefusal(finalText)) {
                    prefix = '<div class="refusal-label"><i data-lucide="alert-triangle" style="width:14px;height:14px;"></i> Di luar konteks dokumen</div>';
                }
                card.innerHTML = prefix;
                const el = document.createElement('div');
                el.className = 'assistant-content';
                el.innerHTML = renderAssistantHtml(finalText);
                card.appendChild(el);
                body.appendChild(createMessageActionBar(finalText));
                const timeEl = document.createElement('div');
                timeEl.className = 'msg-time';
                timeEl.textContent = formatTime(Date.now());
                body.appendChild(timeEl);
                refreshIcons();
                chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
            };
            try {
                const historyPayload = current.messages.slice(0, -1).map(m => ({ role: m.role, content: m.content }));
                if (agentMode) {
                    const agentRes = await fetch('/api/agent/chat', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            message: query,
                            history: historyPayload,
                            temperature: 0.2,
                            model: currentSelectedModel
                        }),
                        signal: currentAbortController.signal
                    });
                    if (!agentRes.ok) {
                        let detail = 'Server status ' + agentRes.status;
                        try {
                            const errBody = await agentRes.json();
                            if (errBody && errBody.detail) detail = errBody.detail;
                        } catch (e) {}
                        throw new Error(detail);
                    }
                    const agentData = await agentRes.json();
                    accumulated = agentData.response || '';
                    const toolsUsed = (agentData.called_tools || []).join(', ');
                    if (toolsUsed) {
                        accumulated += '\n\n*(Mode Agent — tool dipanggil: ' + toolsUsed + ', ' + (agentData.tool_rounds || 0) + ' putaran)*';
                    } else {
                        accumulated += '\n\n*(Mode Agent — dijawab langsung tanpa tool)*';
                    }
                    current.messages.push({ role: 'assistant', content: accumulated, ts: Date.now() });
                    saveSessionsToStorage();
                    finishAssistant(accumulated);
                    return;
                }
                const response = await fetch('/api/chat/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: query,
                        history: historyPayload,
                        temperature: 0.2,
                        model: currentSelectedModel,
                        use_rag: useRag
                    }),
                    signal: currentAbortController.signal
                });
                if (!response.ok) {
                    let detail = 'Server status ' + response.status;
                    try {
                        const errBody = await response.json();
                        if (errBody && errBody.detail) detail = errBody.detail;
                    } catch (e) {}
                    throw new Error(detail);
                }
                const reader = response.body.getReader();
                const decoder = new TextDecoder('utf-8');
                let buffer = '';
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\n');
                    buffer = lines.pop();
                    for (const line of lines) {
                        if (!line.startsWith('data: ')) continue;
                        const dataJson = line.substring(6).trim();
                        if (!dataJson) continue;
                        let parsed;
                        try { parsed = JSON.parse(dataJson); } catch (e) { continue; }
                        if (parsed.error) throw new Error(parsed.error);
                        if (parsed.content) {
                            accumulated += parsed.content;
                            thinking.remove();
                            card.style.display = 'block';
                            contentEl.innerHTML = renderAssistantHtml(accumulated);
                            refreshIcons();
                            chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
                        }
                    }
                }
                current.messages.push({ role: 'assistant', content: accumulated, ts: Date.now() });
                saveSessionsToStorage();
                finishAssistant(accumulated);
            } catch (err) {
                if (err.name === 'AbortError') {
                    if (accumulated) {
                        const finalText = accumulated + '\n\n*(Respons dihentikan oleh pengguna)*';
                        current.messages.push({ role: 'assistant', content: finalText, ts: Date.now() });
                        saveSessionsToStorage();
                        finishAssistant(finalText);
                    } else {
                        turnRow.remove();
                    }
                } else {
                    thinking.remove();
                    card.style.display = 'block';
                    contentEl.innerHTML = `<span style="color:#f87171;">Gagal mendapatkan jawaban: ${escapeHtml(err.message)}. Pastikan backend FastAPI dan Ollama aktif.</span>`;
                }
            } finally {
                setStreamingState(false);
                chatInput.focus();
            }
        }

        // ================= KNOWLEDGE BASE =================
        function focusKnowledgeBase() {
            const panel = document.getElementById('kb-panel');
            panel.classList.toggle('open');
            panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
        function formatSize(bytes) {
            if (bytes == null) return '';
            if (bytes < 1024) return bytes + ' B';
            if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1).replace('.', ',') + ' KB';
            return (bytes / (1024 * 1024)).toFixed(1).replace('.', ',') + ' MB';
        }
        function formatDate(iso) {
            if (!iso) return '';
            const d = new Date(iso);
            if (isNaN(d)) return '';
            return d.toLocaleDateString('id-ID', { day: 'numeric', month: 'short', year: 'numeric' });
        }
        function docIconClass(name) {
            const ext = (name.split('.').pop() || '').toLowerCase();
            if (ext === 'pdf') return 'orange';
            if (ext === 'md') return 'blue';
            return 'mint';
        }
        async function loadDocuments() {
            const list = document.getElementById('doc-list');
            try {
                const res = await fetch('/api/documents');
                if (!res.ok) throw new Error('Server status ' + res.status);
                const data = await res.json();
                document.getElementById('kb-chunk-count').textContent = data.knowledge_base_chunks;
                document.getElementById('kb-comment-count').textContent = data.comment_documents.toLocaleString('id-ID');
                if (!data.documents || data.documents.length === 0) {
                    list.innerHTML = '<div class="kb-empty">Belum ada dokumen. Unggah SOP pertamamu di atas.</div>';
                    return;
                }
                list.innerHTML = '';
                data.documents.forEach(doc => {
                    const card = document.createElement('div');
                    card.className = 'doc-card';
                    const metaParts = [];
                    if (doc.added_at) metaParts.push(formatDate(doc.added_at));
                    if (doc.size_bytes != null) metaParts.push(formatSize(doc.size_bytes));
                    if (!doc.file_present) metaParts.push('file tidak ada di folder');
                    card.innerHTML = `
                        <div class="doc-main">
                            <span class="doc-icon ${docIconClass(doc.name)}"><i data-lucide="file-text" style="width:17px;height:17px;"></i></span>
                            <div class="doc-text">
                                <div class="doc-name-row"><span class="doc-name" title="${escapeHtml(doc.name)}">${escapeHtml(doc.name)}</span>${doc.is_core ? '<span class="badge badge-core">SOP Inti</span>' : ''}</div>
                                <div class="doc-meta" title="${escapeHtml(metaParts.join(' • '))}">${escapeHtml(metaParts.join(' • '))}</div>
                            </div>
                        </div>
                        <span class="badge badge-indexed"><i data-lucide="check-circle-2" style="width:12px;height:12px;"></i>Terindeks</span>
                        <span class="doc-chunks">${doc.chunk_count}<small>chunk</small></span>
                    `;
                    const del = document.createElement('button');
                    del.className = 'btn-delete';
                    del.innerHTML = '<i data-lucide="trash-2" style="width:15px;height:15px;"></i>';
                    if (doc.is_core) {
                        del.disabled = true;
                        del.title = 'SOP inti tidak bisa dihapus';
                    } else {
                        del.title = 'Hapus dokumen ini dari knowledge base';
                        del.onclick = () => deleteDocument(doc);
                    }
                    card.appendChild(del);
                    list.appendChild(card);
                });
                refreshIcons();
            } catch (err) {
                list.innerHTML = `<div class="kb-empty">Gagal memuat daftar dokumen: ${escapeHtml(err.message)}</div>`;
            }
        }
        async function deleteDocument(doc) {
            const ok = confirm(`Hapus "${doc.name}" dari knowledge base?\n\n${doc.chunk_count} chunk akan dihapus dari index dan file-nya dihapus dari folder knowledge-base. Chat tidak akan bisa lagi menjawab dari dokumen ini.`);
            if (!ok) return;
            showKbStatus('loading', `Menghapus ${doc.name}...`);
            try {
                const res = await fetch('/api/documents/' + encodeURIComponent(doc.name), { method: 'DELETE' });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) throw new Error(data.detail || ('Server status ' + res.status));
                showKbStatus('success', `${data.name} terhapus: ${data.chunks_deleted} chunk dihapus dari index${data.file_removed ? ' dan file dihapus dari folder' : ''}. Total chunk sekarang ${data.knowledge_base_chunks}.`);
                loadDocuments();
            } catch (err) {
                showKbStatus('error', 'Gagal menghapus dokumen: ' + err.message);
            }
        }
        function showKbStatus(kind, message) {
            const el = document.getElementById('kb-status');
            el.className = 'kb-status ' + kind;
            el.textContent = message;
            el.hidden = false;
        }
        async function uploadKbFile(file) {
            if (!file) return;
            const meta = document.getElementById('kb-file-meta');
            meta.textContent = file.name + ' (' + formatSize(file.size) + ')';
            meta.hidden = false;
            showKbStatus('loading', `Mengunggah dan mengindeks ${file.name}... proses embedding bisa makan waktu, tunggu sebentar.`);
            const form = new FormData();
            form.append('file', file);
            try {
                const res = await fetch('/api/upload', { method: 'POST', body: form });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) throw new Error(data.detail || ('Server status ' + res.status));
                let msg = `${data.filename} masuk index ${data.index_name}: ${data.chunks_ingested} chunk terindeks (total index ${data.index_count_before} → ${data.index_count_after}).`;
                if (data.failed_rows && data.failed_rows.length > 0) {
                    msg += ` ${data.failed_rows.length} baris CSV gagal diproses, periksa format tanggalnya (YYYY-MM-DD).`;
                    showKbStatus('warning', msg);
                } else {
                    showKbStatus('success', msg);
                }
                loadDocuments();
            } catch (err) {
                showKbStatus('error', 'Upload gagal: ' + err.message);
            } finally {
                document.getElementById('kb-file-input').value = '';
            }
        }
        const kbFileInput = document.getElementById('kb-file-input');
        const dropzone = document.getElementById('dropzone');
        kbFileInput.addEventListener('change', () => uploadKbFile(kbFileInput.files[0]));
        ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropzone.classList.add('dragover');
        }));
        ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
        }));
        dropzone.addEventListener('drop', (e) => {
            const file = e.dataTransfer.files && e.dataTransfer.files[0];
            if (file) uploadKbFile(file);
        });

        // ================= HEALTH =================
        async function checkBackendHealth() {
            const dot = document.getElementById('ollama-dot');
            const text = document.getElementById('ollama-text');
            const selector = document.getElementById('model-selector');
            try {
                const res = await fetch('/health');
                const data = await res.json();
                const osDot = document.getElementById('opensearch-dot');
                const osState = document.getElementById('opensearch-state');
                if ((data.opensearch_status || '').startsWith('connected')) {
                    osDot.className = 'status-dot online';
                    osState.textContent = data.opensearch_status.replace('connected ', '');
                } else {
                    osDot.className = 'status-dot offline';
                    osState.textContent = 'terputus';
                }
                const gemDot = document.getElementById('gemini-dot');
                const gemState = document.getElementById('gemini-state');
                if (data.gemini_configured) {
                    gemDot.className = 'status-dot online';
                    gemState.textContent = data.gemini_model || 'siap';
                } else {
                    gemDot.className = 'status-dot offline';
                    gemState.textContent = 'key belum diatur';
                }
                if (data.ollama_status === 'connected') {
                    dot.className = 'status-dot online';
                    text.textContent = 'Ollama Terhubung';
                    if (data.chat_models && data.chat_models.length > 0) {
                        const currentVal = currentSelectedModel;
                        selector.innerHTML = '';
                        data.chat_models.forEach(m => {
                            const opt = document.createElement('option');
                            opt.value = m;
                            opt.textContent = m.includes('llama3.2') ? 'Meta Llama 3.2 (3B)'
                                : m.includes('qwen2.5') ? 'Qwen 2.5 (3B)' : m;
                            selector.appendChild(opt);
                        });
                        const geminiModel = data.gemini_model || 'gemini-3.5-flash-lite';
                        const gopt = document.createElement('option');
                        gopt.value = geminiModel;
                        gopt.textContent = data.gemini_configured ? 'Gemini Flash (gratis)' : 'Gemini Flash (API key belum diatur)';
                        selector.appendChild(gopt);
                        const allVals = [...data.chat_models, geminiModel];
                        if (allVals.includes(currentVal)) {
                            selector.value = currentVal;
                        } else {
                            currentSelectedModel = data.chat_models[0];
                            selector.value = currentSelectedModel;
                        }
                    }
                } else {
                    dot.className = 'status-dot offline';
                    text.textContent = 'Ollama Terputus';
                }
            } catch (e) {
                dot.className = 'status-dot offline';
                text.textContent = 'Backend Offline';
            }
            updateModelBadges();
        }

        // ================= INPUT =================
        function autoResizeTextarea() {
            chatInput.style.height = 'auto';
            chatInput.style.height = Math.min(chatInput.scrollHeight, 170) + 'px';
            btnSend.disabled = !chatInput.value.trim() && !isStreaming;
        }
        chatInput.addEventListener('input', autoResizeTextarea);
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (!btnSend.disabled) handleSendClick();
            }
        });
        window.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
                e.preventDefault();
                chatInput.focus();
            }
        });

        // ================= INIT =================
        loadSessionsFromStorage();
        if (sessions.length > 0) activeSessionId = sessions[0].id;
        renderSessionsList();
        renderActiveSessionMessages();
        checkBackendHealth();
        loadDocuments();
        updateRagToggle();
        updateAgentToggle();
        autoResizeTextarea();
        refreshIcons();
    </script>
</body>
</html>
"""
