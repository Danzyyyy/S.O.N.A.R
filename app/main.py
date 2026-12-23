import json
import logging
import os
import re
from html import escape as html_escape
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

import httpx
import redis as redis_lib
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from app.embeddings import embed_text
from app.ingest import ingest_knowledge_base
from app.reranker import Reranker
from app.vector_store import VectorStore
from app.preprocessing import load_slang_dict, normalize_comment
from psycopg.rows import dict_row

from app.db import get_connection, get_write_connection
from app.audit import log_audit, summarize_tool_event_for_audit
from app.cache import (
    check_redis_health,
    get_cached_answer,
    invalidate_answer_cache,
    set_cached_answer,
)
from app.queue import (
    enqueue_csv_ingest,
    enqueue_sop_ingest,
    get_ingest_job_status,
)
from app.rate_limit import (
    RATE_LIMIT_DATA_OPS_MAX,
    RATE_LIMIT_UPLOAD_MAX,
    check_rate_limit,
)
from app.auth import (
    can_view_data_ops,
    can_write_data_ops,
    get_current_user,
    get_session_secret,
    verify_user,
)
from app.import_komentar import (
    CSV_IMPORT_MAX_BYTES,
    CsvImportValidationError,
    decode_csv_bytes,
    derive_sumber_from_filename,
    import_komentar_csv_text,
)
from app.agent import (
    DEFAULT_MAX_TOOL_ROUNDS,
    SYSTEM_PROMPT_AGENT,
    AgentProviderError,
    build_agent,
)
from app.tools.crud_tool import (
    CrudActionError,
    cancel_crud_action,
    confirm_crud_action,
)
from app.tools.sql_tool import (
    ALLOWED_PLATFORM,
    ALLOWED_SENTIMEN,
    ALLOWED_STATUS,
    ALLOWED_TOPIK,
    get_registered_topics,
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
            level: str | None = None, usage: dict | None = None) -> None:
    if observation is None:
        return
    try:
        kwargs = {}
        if output is not None:
            kwargs["output"] = output
        if level is not None:
            kwargs["level"] = level
        if usage is not None:
            kwargs["usage"] = usage
        observation.end(**kwargs)
    except Exception as e:
        logger.warning("Langfuse end gagal (%s).", type(e).__name__)


def _is_non_neg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _extract_gemini_usage(data: dict) -> dict | None:
    """Ekstrak token usage dari usageMetadata respons Gemini generateContent/SSE."""
    if not isinstance(data, dict):
        return None
    meta = data.get("usageMetadata")
    if not isinstance(meta, dict):
        return None
    prompt = meta.get("promptTokenCount")
    output = meta.get("candidatesTokenCount")
    total = meta.get("totalTokenCount")
    has_prompt = _is_non_neg_int(prompt)
    has_output = _is_non_neg_int(output)
    has_total = _is_non_neg_int(total)
    if not (has_prompt or has_output or has_total):
        return None
    usage: dict = {"unit": "TOKENS"}
    if has_prompt:
        usage["input"] = prompt
    if has_output:
        usage["output"] = output
    if has_total:
        usage["total"] = total
    elif has_prompt and has_output:
        usage["total"] = prompt + output
    return usage


def _extract_ollama_usage(data: dict) -> dict | None:
    """Ekstrak token usage dari prompt_eval_count & eval_count respons Ollama."""
    if not isinstance(data, dict):
        return None
    prompt = data.get("prompt_eval_count")
    output = data.get("eval_count")
    has_prompt = _is_non_neg_int(prompt)
    has_output = _is_non_neg_int(output)
    if not (has_prompt or has_output):
        return None
    usage: dict = {"unit": "TOKENS"}
    if has_prompt:
        usage["input"] = prompt
    if has_output:
        usage["output"] = output
    if has_prompt and has_output:
        usage["total"] = prompt + output
    return usage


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

# Modul 27 (Tahap B): signed session cookie agar user_id dan role datang dari
# sesi server terautentikasi, tidak pernah dari body request yang bisa dipalsu.
app.add_middleware(
    SessionMiddleware,
    secret_key=get_session_secret(),
    max_age=8 * 60 * 60,
    same_site="lax",
)


def _user_initials(nama: str) -> str:
    parts = [p for p in str(nama or "").strip().split() if p]
    if not parts:
        return "SN"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _require_authenticated_api(
    http_request: Request,
    *,
    audit_tool: str | None = None,
    audit_question: str = "",
) -> dict:
    user = get_current_user(http_request)
    if user:
        return user
    if audit_tool:
        log_audit(
            user_id="anonymous",
            role="unauthenticated",
            pertanyaan=audit_question or audit_tool,
            tool_dipanggil=audit_tool,
            akses_diizinkan=False,
            ringkasan_data_diakses="401 belum login (deny-by-default)",
        )
    raise HTTPException(
        status_code=401,
        detail="Belum login. Silakan masuk terlebih dahulu di /login.",
    )


@lru_cache(maxsize=1)
def _load_login_html_template() -> str:
    return Path(__file__).with_name("login.html").read_text(encoding="utf-8")


def _render_login_page(error: str | None = None, username: str = "") -> str:
    error_html = (
        '<div class="login-error" role="alert">'
        '<i data-lucide="alert-circle" style="width:16px; height:16px; flex-shrink:0;"></i>'
        f"<span>{html_escape(error)}</span>"
        "</div>"
        if error
        else ""
    )
    return (
        _load_login_html_template()
        .replace("__ERROR_HTML__", error_html)
        .replace("__USERNAME_VALUE__", html_escape(username or ""))
    )


def _render_403_html(user: dict, detail: str) -> str:
    return (
        "<!DOCTYPE html><html lang='id'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
        "<title>S.O.N.A.R — Akses Ditolak (403)</title>"
        "<script>(function(){try{var s=localStorage.getItem('sonar_theme');"
        "var d=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches;"
        "if(s==='dark'||(!s&&d))document.documentElement.classList.add('dark');}catch(e){}})();</script>"
        "<link href='https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap' rel='stylesheet'>"
        "<style>"
        ":root{--bg:linear-gradient(112deg,#F5F6FA 0%,#F3F2FA 52%,#FBF2EC 100%);--surface:#FFFFFF;"
        "--border:#E7E9F2;--text:#171923;--muted:#7B8090;--accent:#5B7CFA;--danger:#E5484D;--danger-soft:rgba(229,72,77,0.10);}"
        "html.dark{--bg:linear-gradient(120deg,#0B0D12 0%,#0F111A 54%,#12141D 100%);--surface:#141722;"
        "--border:rgba(255,255,255,0.08);--text:#F4F6FB;--muted:#9AA3B2;--accent:#7C8CFF;}"
        "body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;"
        "font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);padding:24px;}"
        ".card{max-width:460px;width:100%;background:var(--surface);border:1px solid var(--border);"
        "border-radius:20px;padding:28px;box-shadow:0 18px 46px rgba(23,25,35,0.08);}"
        ".badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;"
        "background:var(--danger-soft);color:var(--danger);font-size:12px;font-weight:600;margin-bottom:14px;}"
        "h1{margin:0 0 8px;font-size:20px;}p{margin:0 0 18px;font-size:14px;line-height:1.55;color:var(--muted);}"
        ".actions{display:flex;gap:10px;flex-wrap:wrap;}"
        "a.btn{display:inline-flex;align-items:center;justify-content:center;padding:10px 16px;"
        "border-radius:12px;text-decoration:none;font-size:13.5px;font-weight:600;}"
        "a.primary{background:var(--accent);color:#fff;}a.ghost{border:1px solid var(--border);color:var(--text);}"
        "</style></head><body><div class='card'>"
        "<div class='badge'>403 · Akses Ditolak (RBAC)</div>"
        "<h1>Halaman Data Operasional Terbatas</h1>"
        f"<p>{html_escape(detail)}</p>"
        f"<p style='font-size:12.5px;'>Masuk sebagai <strong>{html_escape(user['nama'])}</strong> "
        f"({html_escape(user['role_label'])}).</p>"
        "<div class='actions'>"
        "<a class='btn primary' href='/'>Kembali ke Chat S.O.N.A.R</a>"
        "<a class='btn ghost' href='/logout'>Ganti Akun</a>"
        "</div></div></body></html>"
    )


@app.get("/login", response_class=HTMLResponse, tags=["Auth"])
async def login_page(request: Request):
    """Halaman login S.O.N.A.R (Modul 27)."""
    if get_current_user(request):
        return RedirectResponse("/", status_code=303)
    return HTMLResponse(content=_render_login_page())


@app.post("/login", response_class=HTMLResponse, tags=["Auth"])
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    """Autentikasi kredensial user dan buat signed session cookie."""
    clean_username = (username or "").strip()
    user = verify_user(clean_username, password)
    if not user:
        log_audit(
            user_id=clean_username or "anonymous",
            role="unauthenticated",
            pertanyaan="login",
            tool_dipanggil="auth:login",
            akses_diizinkan=False,
            ringkasan_data_diakses="login ditolak (kredensial tidak valid)",
        )
        return HTMLResponse(
            content=_render_login_page(
                error="Username atau password tidak valid.",
                username=clean_username,
            ),
            status_code=401,
        )
    request.session["user_id"] = user["user_id"]
    request.session["role"] = user["role"]
    request.session["nama"] = user["nama"]
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan="login",
        tool_dipanggil="auth:login",
        akses_diizinkan=True,
        ringkasan_data_diakses="login berhasil",
    )
    return RedirectResponse("/", status_code=303)


@app.get("/logout", tags=["Auth"])
async def logout(request: Request):
    """Hapus sesi login dan arahkan kembali ke /login."""
    user = get_current_user(request)
    if user:
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan="logout",
            tool_dipanggil="auth:logout",
            akses_diizinkan=True,
            ringkasan_data_diakses="logout berhasil",
        )
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


@app.get("/api/auth/me", tags=["Auth"])
async def auth_me(request: Request):
    """Kembalikan identitas user aktif dari sesi (atau 401 bila belum login)."""
    user = _require_authenticated_api(request)
    return {
        "user_id": user["user_id"],
        "nama": user["nama"],
        "role": user["role"],
        "role_label": user["role_label"],
        "can_view_data_ops": can_view_data_ops(user["role"]),
        "can_write_data_ops": can_write_data_ops(user["role"]),
    }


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
    cache_hit: bool = False
    tool_used: str = "none"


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
    pending_action: Optional[dict] = None
    cache_hit: bool = False
    tool_used: str = "none"


class AgentActionTokenRequest(BaseModel):
    token: str = Field(..., min_length=1, description="Token konfirmasi sekali pakai")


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
    documents_ingested: int = 0
    chunks_ingested: int = 0
    index_count_before: int = 0
    index_count_after: int = 0
    doc_id_prefix: Optional[str] = None
    failed_rows: List[dict] = Field(default_factory=list)
    job_id: Optional[str] = None
    message: Optional[str] = None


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
    errors_out: Optional[List[str]] = None,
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
            if errors_out is not None:
                errors_out.append(f"embed_failed: {type(e).__name__}")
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
            if errors_out is not None:
                errors_out.append(f"retrieval_{kind}_failed ({index_name}): {type(e).__name__}")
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
    _retrieval_errors: List[str] = []
    docs = retrieve_relevant_context(
        user_query,
        search_method=payload.search_method,
        use_reranking=payload.use_reranking,
        normalize_query_flag=payload.normalize_query,
        trace=_retrieval_span,
        errors_out=_retrieval_errors,
    )
    _retrieval_out = {
        "candidate_count": len(docs),
        "sop_count": len([d for d in docs if d.get("kind") == "sop"]),
        "comment_count": len(
            [d for d in docs if d.get("kind") == "comment"]),
        "top_chunks": _lf_doc_summary(docs),
    }
    if _retrieval_errors:
        _retrieval_out["errors"] = _retrieval_errors
        _lf_end(_retrieval_span, output=_retrieval_out, level="ERROR")
        _lf_update(trace, metadata={"retrieval_errors": _retrieval_errors}, level="ERROR")
    else:
        _lf_end(_retrieval_span, output=_retrieval_out)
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
                          messages: List[dict], temperature: float,
                          usage_out: Optional[dict] = None) -> str:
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
        data = res.json()
        if usage_out is not None:
            usage = _extract_gemini_usage(data)
            if usage:
                usage_out.update(usage)
            else:
                logger.info("Gemini generateContent (%s) tidak mengembalikan usageMetadata.", model_id)
        return _gemini_text(data)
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
    data = res.json()
    if usage_out is not None:
        usage = _extract_ollama_usage(data)
        if usage:
            usage_out.update(usage)
        else:
            logger.info("Ollama /api/chat (%s) tidak mengembalikan prompt_eval_count/eval_count.", model_id)
    return data.get("message", {}).get("content", "")


async def _stream_reply_chunks(provider: str, model_id: str,
                               messages: List[dict], temperature: float,
                               usage_out: Optional[dict] = None):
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
                                chunk_data = json.loads(raw)
                            except Exception:
                                continue
                            if usage_out is not None:
                                usage = _extract_gemini_usage(chunk_data)
                                if usage:
                                    usage_out.clear()
                                    usage_out.update(usage)
                            text = _gemini_text(chunk_data)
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
                    if usage_out is not None:
                        usage = _extract_ollama_usage(chunk)
                        if usage:
                            usage_out.clear()
                            usage_out.update(usage)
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
        # Modul 28: status koneksi Redis (fail-open untuk chat).
        "redis_status": check_redis_health(),
    }


@app.post("/api/search", response_model=SearchQueryResponse, tags=["Search"])
@app.get("/api/search", response_model=SearchQueryResponse, tags=["Search"])
async def search_endpoint(
    http_request: Request,
    q: Optional[str] = None,
    query: Optional[str] = None,
    k: int = 3,
    payload: Optional[SearchQueryRequest] = None
):
    """Pencarian semantik k-NN langsung terhadap dokumen di OpenSearch."""
    _require_authenticated_api(http_request)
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
async def chat_endpoint(http_request: Request, payload: ChatRequest):
    """Mengirim pesan chat ke Ollama dengan RAG kontekstual dari OpenSearch."""
    user = _require_authenticated_api(http_request)
    check_rate_limit(http_request, "chat", user_id=user["user_id"])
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
    cacheable = bool(
        user_query.strip()
        and not payload.history
        and (not payload.messages or len(payload.messages) <= 1)
    )
    if cacheable:
        cached = get_cached_answer(
            user_query,
            user["role"],
            mode="chat",
            model=_model_id,
            use_rag=payload.use_rag,
            search_method=payload.search_method,
            use_reranking=payload.use_reranking,
            normalize_query=payload.normalize_query,
        )
        if cached is not None:
            det_cached = bool(cached.get("deterministic_refusal"))
            _trace = _lf_trace("sonar_chat", user_query, {
                "use_rag": payload.use_rag,
                "provider": _provider,
                "model": _model_id,
                "search_method": payload.search_method,
                "use_reranking": payload.use_reranking,
                "normalize_query": payload.normalize_query,
                "endpoint": "/api/chat",
                "cache_hit": True,
            })
            _lf_update(_trace, output={
                "reply": cached["response"],
                "cache_hit": True,
                "tool_used": "cache",
                "deterministic_refusal": det_cached,
                "generation_called": False,
            })
            _lf_flush()
            log_audit(
                user_id=user["user_id"],
                role=user["role"],
                pertanyaan=user_query,
                tool_dipanggil="cache",
                akses_diizinkan=True,
                ringkasan_data_diakses=(
                    f"cache hit (/api/chat, model={_model_id}, "
                    f"use_rag={payload.use_rag}, deterministic_refusal={det_cached})"
                ),
            )
            return ChatResponse(
                response=cached["response"],
                model=selected_model,
                done=True,
                cache_hit=True,
                tool_used="cache",
            )

    _trace = _lf_trace("sonar_chat", user_query, {
        "use_rag": payload.use_rag,
        "provider": _provider,
        "model": _model_id,
        "search_method": payload.search_method,
        "use_reranking": payload.use_reranking,
        "normalize_query": payload.normalize_query,
        "endpoint": "/api/chat",
        "cache_hit": False,
    })
    # Toggle RAG + konteks ketat (catatan dosen 15 Des 2026): tidak ada
    # router/DIRECT_CHAT lagi. use_rag=True selalu retrieval + grounding
    # ketat; use_rag=False melewati retrieval sepenuhnya. Gerbang
    # relevansi gagal -> penolakan deterministik tanpa memanggil LLM.
    system_content, _rag_context, _deterministic = prepare_chat_grounding(
        payload, user_query, trace=_trace
    )
    if _deterministic is not None:
        if cacheable:
            set_cached_answer(
                user_query,
                user["role"],
                {"response": _deterministic, "deterministic_refusal": True},
                mode="chat",
                model=_model_id,
                use_rag=payload.use_rag,
                search_method=payload.search_method,
                use_reranking=payload.use_reranking,
                normalize_query=payload.normalize_query,
            )
        # Trace tercatat TANPA generation: bukti gerbang menghentikan
        # pertanyaan sebelum model dipanggil.
        _lf_update(_trace, output={
            "reply": _deterministic,
            "deterministic_refusal": True,
            "generation_called": False,
            "cache_hit": False,
        })
        _lf_flush()
        return ChatResponse(
            response=_deterministic,
            model=selected_model,
            done=True,
            cache_hit=False,
            tool_used="refusal",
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
    _usage: dict = {}
    try:
        reply = await _generate_reply(
            _provider, _model_id, messages, payload.temperature,
            usage_out=_usage,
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
    }, usage=_usage or None)
    _lf_update(_trace, output={
        "reply": reply,
        "deterministic_refusal": False,
        "generation_called": True,
        "refusal_guard_applied": _refusal_guard,
        "cache_hit": False,
    })
    _lf_flush()
    if cacheable and reply:
        set_cached_answer(
            user_query,
            user["role"],
            {"response": reply, "deterministic_refusal": _refusal_guard},
            mode="chat",
            model=_model_id,
            use_rag=payload.use_rag,
            search_method=payload.search_method,
            use_reranking=payload.use_reranking,
            normalize_query=payload.normalize_query,
        )
    return ChatResponse(
        response=reply,
        model=selected_model,
        done=True,
        cache_hit=False,
        tool_used="rag" if payload.use_rag else "direct",
    )


@app.post("/api/agent/chat", response_model=AgentChatResponse, tags=["Agent"])
def agent_chat_endpoint(http_request: Request, payload: AgentChatRequest):
    """Chat agent LangGraph dengan dua tool: cari_sop_insiden dan query_data_operasional.

    Endpoint ini terpisah dari /api/chat dan /api/chat/stream supaya
    perilaku agent bisa dibandingkan berdampingan dengan jalur lama.
    Fungsi sync (bukan async) supaya FastAPI menjalankannya di threadpool;
    graph berisi panggilan model + reranking CPU + query DB yang blocking.

    Model mengikuti pilihan yang sama dengan jalur chat: nama model
    Ollama lokal, atau id Gemini untuk function calling via Gemini API.
    Satu request = satu trace Langfuse ``sonar_agent`` dengan generation
    per panggilan model dan span per eksekusi tool (checkpoint M24-M25).
    Hasil tool RAG melewati gerbang relevansi jalur chat; gerbang gagal
    berhenti sebagai penolakan deterministik tanpa generation tambahan.
    """
    raw_query_for_audit = payload.message or ""
    if not raw_query_for_audit and payload.messages:
        for item in reversed(payload.messages):
            if item.role == "user" and item.content:
                raw_query_for_audit = item.content
                break

    # Modul 27 (Tahap B): deny-by-default — identitas & role HANYA dari sesi server.
    user = _require_authenticated_api(
        http_request,
        audit_tool="endpoint:/api/agent/chat",
        audit_question=raw_query_for_audit or "(tanpa pesan)",
    )
    check_rate_limit(http_request, "chat", user_id=user["user_id"])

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

    cacheable = bool(
        user_query.strip()
        and not payload.history
        and (not payload.messages or len(payload.messages) <= 1)
    )
    if cacheable:
        cached = get_cached_answer(
            user_query,
            user["role"],
            mode="agent",
            model=model_id,
            use_rag=True,
            search_method="hybrid",
            use_reranking=True,
            normalize_query=True,
        )
        if cached is not None:
            det_cached = bool(cached.get("deterministic_refusal"))
            trace = _lf_trace("sonar_agent", user_query, {
                "provider": provider,
                "model": model_id,
                "endpoint": "/api/agent/chat",
                "module": 28,
                "cache_hit": True,
            })
            _lf_update(trace, output={
                "reply": cached["response"],
                "cache_hit": True,
                "tool_used": "cache",
                "called_tools": [],
                "tool_rounds": 0,
                "force_answer_used": False,
                "deterministic_refusal": det_cached,
                "generation_called": False,
                "pending_action": None,
            })
            _lf_flush()
            log_audit(
                user_id=user["user_id"],
                role=user["role"],
                pertanyaan=user_query,
                tool_dipanggil="cache",
                akses_diizinkan=True,
                ringkasan_data_diakses=(
                    f"cache hit (/api/agent/chat, model={model_id}, "
                    f"deterministic_refusal={det_cached})"
                ),
            )
            return AgentChatResponse(
                response=cached["response"],
                model=model_id,
                provider=provider,
                done=True,
                called_tools=[],
                tool_rounds=0,
                force_answer_used=False,
                deterministic_refusal=det_cached,
                tool_events=[],
                pending_action=None,
                cache_hit=True,
                tool_used="cache",
            )

    messages = [{"role": "system", "content": SYSTEM_PROMPT_AGENT}]
    if payload.history:
        for item in payload.history[-10:]:
            messages.append({"role": item.role, "content": item.content})
    if payload.messages:
        for item in payload.messages[-10:]:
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
        max_tokens=512,
        timeout=240.0,
        max_tool_rounds=DEFAULT_MAX_TOOL_ROUNDS,
    )

    try:
        final_state = agent.invoke(
            {
                "messages": messages,
                "role": user["role"],
                "tool_rounds": 0,
                "called_tools": [],
                "tool_events": [],
                "seen_tool_queries": [],
                "force_answer_used": False,
                "deterministic_refusal": False,
                "rbac_denied_message": "",
                "pending_action": None,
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

    pending_action = final_state.get("pending_action")
    pending_summary_for_lf = (
        {
            "action_id": pending_action.get("action_id"),
            "aksi": pending_action.get("aksi"),
            "tabel": pending_action.get("tabel"),
            "record_id": pending_action.get("record_id"),
        }
        if isinstance(pending_action, dict)
        else None
    )

    _lf_update(trace, output={
        "reply": reply,
        "called_tools": final_state.get("called_tools") or [],
        "tool_rounds": int(final_state.get("tool_rounds") or 0),
        "force_answer_used": bool(final_state.get("force_answer_used")),
        "deterministic_refusal": deterministic,
        "generation_called": not deterministic,
        "pending_action": pending_summary_for_lf,
    })
    _lf_flush()

    # Modul 27 (Tahap A + B): catat setiap percobaan akses tool ke audit_log
    # dengan identitas dari sesi server (terpisah dari Langfuse, fail-open).
    audit_user_id = user["user_id"]
    audit_role = user["role"]
    if tool_events:
        for ev in tool_events:
            ev_allowed = bool(ev.get("allowed", ev.get("error") != "rbac_denied"))
            log_audit(
                user_id=audit_user_id,
                role=audit_role,
                pertanyaan=user_query,
                tool_dipanggil=str(ev.get("name") or "unknown"),
                akses_diizinkan=ev_allowed,
                ringkasan_data_diakses=summarize_tool_event_for_audit(ev),
            )
    else:
        log_audit(
            user_id=audit_user_id,
            role=audit_role,
            pertanyaan=user_query,
            tool_dipanggil=None,
            akses_diizinkan=True,
            ringkasan_data_diakses=(
                "tanpa tool (penolakan di luar domain)"
                if deterministic
                else "tanpa tool (sapaan/langsung)"
            ),
        )

    called_tools_list = final_state.get("called_tools") or []
    # Jangan pernah cache usulan/percobaan CRUD atau jawaban gagal.
    is_crud_related = bool(
        pending_action is not None
        or "kelola_data_operasional" in called_tools_list
        or any(ev.get("name") == "kelola_data_operasional" for ev in tool_events)
    )
    if cacheable and done and not is_crud_related:
        set_cached_answer(
            user_query,
            user["role"],
            {
                "response": reply,
                "deterministic_refusal": deterministic,
            },
            mode="agent",
            model=model_id,
            use_rag=True,
            search_method="hybrid",
            use_reranking=True,
            normalize_query=True,
        )

    return AgentChatResponse(
        response=reply,
        model=model_id,
        provider=provider,
        done=done,
        called_tools=called_tools_list,
        tool_rounds=int(final_state.get("tool_rounds") or 0),
        force_answer_used=bool(final_state.get("force_answer_used")),
        deterministic_refusal=deterministic,
        tool_events=tool_events,
        pending_action=pending_action,
        cache_hit=False,
        tool_used=",".join(called_tools_list) if called_tools_list else "none",
    )


@app.post("/api/agent/actions/{action_id}/confirm", tags=["Agent"])
def confirm_agent_action_endpoint(
    http_request: Request,
    action_id: str,
    payload: AgentActionTokenRequest,
):
    """Eksekusi satu kali aksi CRUD yang sudah disetujui user di UI."""
    user = _require_authenticated_api(
        http_request,
        audit_tool="kelola_data_operasional:confirm",
        audit_question=f"confirm action_id={action_id}",
    )
    if not can_write_data_ops(user["role"]):
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan=f"confirm action_id={action_id}",
            tool_dipanggil="kelola_data_operasional:confirm",
            akses_diizinkan=False,
            ringkasan_data_diakses="403 RBAC ditolak (bukan Supervisor Insiden)",
        )
        raise HTTPException(
            status_code=403,
            detail="Akses ditolak: hanya Supervisor Insiden yang berwenang menyetujui aksi CRUD data operasional.",
        )

    trace = _lf_trace(
        "sonar_agent_action",
        f"confirm:{action_id}",
        {"endpoint": "/api/agent/actions/{action_id}/confirm", "decision": "confirm"},
    )
    span = _lf_span(trace, "agent_crud_confirm", span_input={"action_id": action_id})
    try:
        result = confirm_crud_action(action_id, payload.token)
    except CrudActionError as exc:
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan=f"confirm action_id={action_id}",
            tool_dipanggil="kelola_data_operasional:confirm",
            akses_diizinkan=exc.status_code not in (401, 403),
            ringkasan_data_diakses=f"gagal confirm (status={exc.status_code})",
        )
        _lf_end(span, output={"status": "error", "status_code": exc.status_code, "detail": str(exc)})
        _lf_update(trace, output={"status": "error", "status_code": exc.status_code})
        _lf_flush()
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"confirm action_id={action_id}",
        tool_dipanggil="kelola_data_operasional:confirm",
        akses_diizinkan=True,
        ringkasan_data_diakses=(
            f"executed: aksi={result.get('aksi')}, tabel={result.get('tabel')}, "
            f"record_id={result.get('record_id')}"
        ),
    )
    _lf_end(
        span,
        output={
            "status": result.get("status"),
            "aksi": result.get("aksi"),
            "tabel": result.get("tabel"),
            "record_id": result.get("record_id"),
        },
    )
    _lf_update(
        trace,
        output={
            "status": result.get("status"),
            "aksi": result.get("aksi"),
            "tabel": result.get("tabel"),
            "record_id": result.get("record_id"),
        },
    )
    _lf_flush()
    invalidate_answer_cache()
    return result


@app.post("/api/agent/actions/{action_id}/cancel", tags=["Agent"])
def cancel_agent_action_endpoint(
    http_request: Request,
    action_id: str,
    payload: AgentActionTokenRequest,
):
    """Batalkan aksi CRUD yang menunggu konfirmasi tanpa mengubah database."""
    user = _require_authenticated_api(
        http_request,
        audit_tool="kelola_data_operasional:cancel",
        audit_question=f"cancel action_id={action_id}",
    )
    if not can_write_data_ops(user["role"]):
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan=f"cancel action_id={action_id}",
            tool_dipanggil="kelola_data_operasional:cancel",
            akses_diizinkan=False,
            ringkasan_data_diakses="403 RBAC ditolak (bukan Supervisor Insiden)",
        )
        raise HTTPException(
            status_code=403,
            detail="Akses ditolak: hanya Supervisor Insiden yang berwenang membatalkan aksi CRUD data operasional.",
        )

    trace = _lf_trace(
        "sonar_agent_action",
        f"cancel:{action_id}",
        {"endpoint": "/api/agent/actions/{action_id}/cancel", "decision": "cancel"},
    )
    span = _lf_span(trace, "agent_crud_cancel", span_input={"action_id": action_id})
    try:
        result = cancel_crud_action(action_id, payload.token)
    except CrudActionError as exc:
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan=f"cancel action_id={action_id}",
            tool_dipanggil="kelola_data_operasional:cancel",
            akses_diizinkan=exc.status_code not in (401, 403),
            ringkasan_data_diakses=f"gagal cancel (status={exc.status_code})",
        )
        _lf_end(span, output={"status": "error", "status_code": exc.status_code, "detail": str(exc)})
        _lf_update(trace, output={"status": "error", "status_code": exc.status_code})
        _lf_flush()
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"cancel action_id={action_id}",
        tool_dipanggil="kelola_data_operasional:cancel",
        akses_diizinkan=True,
        ringkasan_data_diakses=(
            f"cancelled: aksi={result.get('aksi')}, tabel={result.get('tabel')}, "
            f"record_id={result.get('record_id')}"
        ),
    )
    _lf_end(
        span,
        output={
            "status": result.get("status"),
            "aksi": result.get("aksi"),
            "tabel": result.get("tabel"),
            "record_id": result.get("record_id"),
        },
    )
    _lf_update(
        trace,
        output={
            "status": result.get("status"),
            "aksi": result.get("aksi"),
            "tabel": result.get("tabel"),
            "record_id": result.get("record_id"),
        },
    )
    _lf_flush()
    return result


@app.post("/api/chat/stream", tags=["Chat"])
@app.post("/chat/stream", tags=["Chat"])
async def chat_stream_endpoint(http_request: Request, payload: ChatRequest):
    """Streaming respons chat dari Ollama secara real-time via Server-Sent Events (SSE)."""
    user = _require_authenticated_api(http_request)
    check_rate_limit(http_request, "chat", user_id=user["user_id"])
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
    cacheable = bool(
        user_query.strip()
        and not payload.history
        and (not payload.messages or len(payload.messages) <= 1)
    )
    if cacheable:
        cached = get_cached_answer(
            user_query,
            user["role"],
            mode="chat",
            model=_model_id,
            use_rag=payload.use_rag,
            search_method=payload.search_method,
            use_reranking=payload.use_reranking,
            normalize_query=payload.normalize_query,
        )
        if cached is not None:
            det_cached = bool(cached.get("deterministic_refusal"))
            _trace = _lf_trace("sonar_chat_stream", user_query, {
                "use_rag": payload.use_rag,
                "provider": _provider,
                "model": _model_id,
                "search_method": payload.search_method,
                "use_reranking": payload.use_reranking,
                "normalize_query": payload.normalize_query,
                "endpoint": "/api/chat/stream",
                "cache_hit": True,
            })

            async def cached_stream_generator():
                try:
                    yield f"data: {json.dumps({'content': cached['response'], 'cache_hit': True})}\n\n"
                    yield f"data: {json.dumps({'done': True, 'cache_hit': True})}\n\n"
                finally:
                    _lf_update(_trace, output={
                        "reply": cached["response"],
                        "cache_hit": True,
                        "tool_used": "cache",
                        "deterministic_refusal": det_cached,
                        "generation_called": False,
                    })
                    _lf_flush()
                    log_audit(
                        user_id=user["user_id"],
                        role=user["role"],
                        pertanyaan=user_query,
                        tool_dipanggil="cache",
                        akses_diizinkan=True,
                        ringkasan_data_diakses=(
                            f"cache hit (/api/chat/stream, model={_model_id}, "
                            f"use_rag={payload.use_rag}, deterministic_refusal={det_cached})"
                        ),
                    )

            return StreamingResponse(
                cached_stream_generator(), media_type="text/event-stream"
            )

    _trace = _lf_trace("sonar_chat_stream", user_query, {
        "use_rag": payload.use_rag,
        "provider": _provider,
        "model": _model_id,
        "search_method": payload.search_method,
        "use_reranking": payload.use_reranking,
        "normalize_query": payload.normalize_query,
        "endpoint": "/api/chat/stream",
        "cache_hit": False,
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
        if cacheable:
            set_cached_answer(
                user_query,
                user["role"],
                {"response": _deterministic, "deterministic_refusal": True},
                mode="chat",
                model=_model_id,
                use_rag=payload.use_rag,
                search_method=payload.search_method,
                use_reranking=payload.use_reranking,
                normalize_query=payload.normalize_query,
            )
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
                    "cache_hit": False,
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
        stream_usage: dict = {}
        try:
            async for text_chunk in _stream_reply_chunks(
                _provider, _model_id, messages, payload.temperature,
                usage_out=stream_usage,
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
                if not stream_usage:
                    logger.info(
                        "Stream %s (%s) selesai tanpa token usage dari provider.",
                        _provider, _model_id,
                    )
                _lf_end(_generation, output={
                    "reply": _reply_out,
                    "refusal_guard_applied": refusal_guard_applied,
                }, usage=stream_usage or None)
                _lf_update(_trace, output={
                    "reply": _reply_out,
                    "deterministic_refusal": False,
                    "generation_called": True,
                    "refusal_guard_applied": refusal_guard_applied,
                    "cache_hit": False,
                })
                if cacheable and _reply_out:
                    set_cached_answer(
                        user_query,
                        user["role"],
                        {
                            "response": _reply_out,
                            "deterministic_refusal": refusal_guard_applied,
                        },
                        mode="chat",
                        model=_model_id,
                        use_rag=payload.use_rag,
                        search_method=payload.search_method,
                        use_reranking=payload.use_reranking,
                        normalize_query=payload.normalize_query,
                    )
            _lf_flush()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _slugify_filename(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0].lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return slug or "upload"


@app.post("/api/upload", response_model=UploadResponse, tags=["Upload"])
async def upload_file(http_request: Request, file: UploadFile = File(...)):
    """
    Upload satu file SOP (.md, .pdf, .txt) atau dataset komentar (.csv)
    dan masukkan ke antrian background Redis (RQ) agar tidak memblokir user.
    Hanya role ``supervisor_insiden`` yang diizinkan (RBAC Modul 27).
    """
    user = _require_data_ops_writer(http_request, "upload:document")
    check_rate_limit(
        http_request,
        "upload",
        user_id=user["user_id"],
        max_requests=RATE_LIMIT_UPLOAD_MAX,
    )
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
        existed_before = os.path.exists(saved_path)
        with open(saved_path, "wb") as out_f:
            out_f.write(content)

        try:
            queued = enqueue_sop_ingest(saved_path, OPENSEARCH_INDEX)
        except (redis_lib.RedisError, OSError) as exc:
            logger.error(
                "Upload gagal: Redis antrian tidak terjangkau (%s).",
                type(exc).__name__,
            )
            if not existed_before and os.path.exists(saved_path):
                try:
                    os.remove(saved_path)
                except OSError:
                    pass
            raise HTTPException(
                status_code=503,
                detail=(
                    "Layanan antrian (Redis) sedang tidak tersedia. "
                    "Upload dokumen tidak dapat diproses saat ini; coba lagi setelah Redis aktif."
                ),
            )

        job_id = queued["job_id"]
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan=f"POST /api/upload ({safe_filename})",
            tool_dipanggil="upload:document",
            akses_diizinkan=True,
            ringkasan_data_diakses=f"queued sop file={safe_filename}, job_id={job_id}",
        )
        return UploadResponse(
            status="queued",
            filename=safe_filename,
            saved_path=saved_path,
            file_type="sop",
            index_name=OPENSEARCH_INDEX,
            job_id=job_id,
            message=(
                f"Dokumen '{safe_filename}' berhasil diunggah dan sedang diproses di background "
                f"(job {job_id}). Pantau progres di /api/upload/status/{job_id}."
            ),
        )

    # CSV upload: validasi header cepat sebelum enqueue ke worker
    from ingest import (
        REQUIRED_CSV_COLUMNS,
        validate_csv_columns,
    )

    os.makedirs(UPLOAD_CSV_DIR, exist_ok=True)
    slug = _slugify_filename(safe_filename)
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")[:17]
    saved_csv_name = f"{slug}-{timestamp_tag}.csv"
    saved_path = os.path.join(UPLOAD_CSV_DIR, saved_csv_name)

    with open(saved_path, "wb") as out_f:
        out_f.write(content)

    # Validasi header CSV sebelum enqueue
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

    doc_id_prefix = f"comment-{slug}-{timestamp_tag}"
    try:
        queued = enqueue_csv_ingest(saved_path, OPENSEARCH_SOCIAL_INDEX, doc_id_prefix)
    except (redis_lib.RedisError, OSError) as exc:
        logger.error(
            "Upload CSV gagal: Redis antrian tidak terjangkau (%s).",
            type(exc).__name__,
        )
        if os.path.exists(saved_path):
            try:
                os.remove(saved_path)
            except OSError:
                pass
        raise HTTPException(
            status_code=503,
            detail=(
                "Layanan antrian (Redis) sedang tidak tersedia. "
                "Upload CSV tidak dapat diproses saat ini; coba lagi setelah Redis aktif."
            ),
        )

    job_id = queued["job_id"]
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"POST /api/upload ({safe_filename})",
        tool_dipanggil="upload:document",
        akses_diizinkan=True,
        ringkasan_data_diakses=f"queued csv file={safe_filename}, job_id={job_id}",
    )
    return UploadResponse(
        status="queued",
        filename=safe_filename,
        saved_path=saved_path,
        file_type="csv",
        index_name=OPENSEARCH_SOCIAL_INDEX,
        doc_id_prefix=doc_id_prefix,
        job_id=job_id,
        message=(
            f"Dataset '{safe_filename}' berhasil diunggah dan sedang diproses di background "
            f"(job {job_id}). Pantau progres di /api/upload/status/{job_id}."
        ),
    )


@app.get("/api/upload/status/{job_id}", tags=["Upload"])
async def upload_job_status(http_request: Request, job_id: str):
    """Periksa status job ingest background berdasarkan ``job_id``."""
    _require_authenticated_api(http_request)
    try:
        status_info = get_ingest_job_status(job_id)
    except (redis_lib.RedisError, OSError) as exc:
        logger.warning("Cek status job gagal: Redis tidak terjangkau (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Layanan antrian (Redis) sedang tidak tersedia. Status job tidak dapat diperiksa saat ini.",
        )
    if status_info is None:
        raise HTTPException(status_code=404, detail=f"Job ingest '{job_id}' tidak ditemukan.")
    return status_info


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
async def list_documents(http_request: Request):
    """Daftar dokumen SOP terindeks di knowledge base, per file sumber."""
    _require_authenticated_api(http_request)
    try:
        return _kb_documents_snapshot()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Gagal membaca daftar dokumen: {e}")


@app.delete("/api/documents/{name}", tags=["Documents"])
async def delete_document(http_request: Request, name: str):
    """Hapus satu dokumen dari knowledge base: chunk di index + file-nya.

    SOP inti ditolak (403). Hanya Supervisor Insiden yang diizinkan (RBAC M27).
    Hanya file di dalam folder knowledge-base yang boleh dihapus (anti path traversal).
    """
    user = _require_data_ops_writer(http_request, f"documents:delete:{name}")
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
        file_path.unlink(missing_ok=True)
        file_removed = True

    cache_invalidated = invalidate_answer_cache()
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"DELETE /api/documents/{safe_name}",
        tool_dipanggil="documents:delete",
        akses_diizinkan=True,
        ringkasan_data_diakses=(
            f"deleted {safe_name} ({len(doc_ids)} chunk, cache_invalidated={cache_invalidated})"
        ),
    )
    logger.info(
        "Dokumen knowledge base dihapus: %s (%d chunk, file_removed=%s, cache_invalidated=%d)",
        safe_name, len(doc_ids), file_removed, cache_invalidated,
    )
    return {
        "status": "deleted",
        "name": safe_name,
        "chunks_deleted": len(doc_ids),
        "file_removed": file_removed,
        "knowledge_base_chunks": vs.count(index_name=OPENSEARCH_INDEX),
        "cache_invalidated": cache_invalidated,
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
async def upload_page(request: Request):
    """Halaman upload dokumen; form-nya memanggil POST /api/upload."""
    if not get_current_user(request):
        return RedirectResponse("/login", status_code=303)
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
INSIDEN_TOPIK = ALLOWED_TOPIK
INSIDEN_STATUS = ALLOWED_STATUS
SENTIMEN_VALUES = ALLOWED_SENTIMEN


class InsidenUpdateRequest(BaseModel):
    topik: str
    platform: str
    tanggal_kejadian: str
    status_penanganan: str
    sentimen: str
    ringkasan: Optional[str] = ""
    username: Optional[str] = ""


class KomentarUpdateRequest(BaseModel):
    sumber: str
    platform: str
    tanggal: str
    sentimen: str
    topik: str
    username: Optional[str] = ""
    isi_singkat: Optional[str] = ""

_STATUS_CHIP_CLASS = {
    "baru": "orange",
    "investigasi": "blue",
    "selesai": "green",
    "ditutup": "slate",
}
_SENTIMEN_CHIP_CLASS = {
    "negatif": "red",
    "netral": "slate",
    "positif": "green",
}


@lru_cache(maxsize=1)
def _load_data_ops_html_template() -> str:
    return Path(__file__).with_name("data_operasional.html").read_text(encoding="utf-8")


def _select_options(values: tuple[str, ...]) -> str:
    return "\n".join(
        f'<option value="{html_escape(v, quote=True)}">{html_escape(v)}</option>'
        for v in values
    )


def _chip_html(value: str, class_map: dict[str, str]) -> str:
    css_cls = class_map.get(value, "slate")
    return f'<span class="chip {css_cls}">{html_escape(value)}</span>'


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


KOMENTAR_PAGE_SIZE = 50


def fetch_komentar_stats() -> tuple[int, int]:
    """Kembalikan (total_komentar, total_komentar_negatif) dari seluruh tabel."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE LOWER(sentimen) = 'negatif') "
                "FROM komentar_terklasifikasi"
            )
            row = cur.fetchone()
            return (int(row[0]), int(row[1])) if row else (0, 0)


def fetch_komentar_terklasifikasi(
    limit: int = KOMENTAR_PAGE_SIZE, offset: int = 0
) -> list[dict]:
    """Daftar komentar terklasifikasi terbaru dulu dengan paginasi (role readonly)."""
    safe_limit = max(1, min(int(limit), 200))
    safe_offset = max(0, int(offset))
    with get_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT id, sumber, platform, tanggal, sentimen, topik, username, "
                "isi_singkat FROM komentar_terklasifikasi "
                "ORDER BY id DESC LIMIT %s OFFSET %s",
                (safe_limit, safe_offset),
            )
            return cur.fetchall()


def _insiden_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr class="empty-row"><td colspan="9">Belum ada data insiden.</td></tr>'
    out = []
    for r in rows:
        row_id = html_escape(str(r["id"]))
        topik = str(r["topik"])
        platform = str(r["platform"])
        tanggal = str(r["tanggal_kejadian"])
        status = str(r["status_penanganan"])
        sentimen = str(r["sentimen"])
        ringkasan = str(r["ringkasan"] or "")
        username = str(r["username"] or "")
        search_blob = f"{r['id']} {topik} {platform} {tanggal} {status} {sentimen} {ringkasan} {username}"
        out.append(
            '<tr data-row="1" data-id="{id_attr}" data-topik="{topik_attr}" '
            'data-platform="{platform_attr}" data-tanggal="{tanggal_attr}" '
            'data-status="{status_attr}" data-sentimen="{sentimen_attr}" '
            'data-ringkasan="{ringkasan_attr}" data-username="{username_attr}" '
            'data-search="{search_attr}">'
            "<td>#{row_id}</td><td><strong>{topik}</strong></td><td>{platform}</td><td>{tanggal}</td>"
            "<td>{status_chip}</td><td>{sentimen_chip}</td><td>{ringkasan}</td><td>{username}</td>"
            '<td><div class="row-actions">'
            '<button type="button" class="row-act-btn" onclick="startEditInsiden(this)" title="Edit insiden #{row_id}" aria-label="Edit insiden #{row_id}">'
            '<i data-lucide="pencil" style="width:14px; height:14px;"></i></button>'
            '<button type="button" class="row-act-btn danger" onclick="openDeleteConfirm(\'insiden\', this)" title="Hapus insiden #{row_id}" aria-label="Hapus insiden #{row_id}">'
            '<i data-lucide="trash-2" style="width:14px; height:14px;"></i></button>'
            "</div></td></tr>".format(
                id_attr=html_escape(str(r["id"]), quote=True),
                topik_attr=html_escape(topik, quote=True),
                platform_attr=html_escape(platform, quote=True),
                tanggal_attr=html_escape(tanggal, quote=True),
                status_attr=html_escape(status, quote=True),
                sentimen_attr=html_escape(sentimen, quote=True),
                ringkasan_attr=html_escape(ringkasan, quote=True),
                username_attr=html_escape(username, quote=True),
                search_attr=html_escape(search_blob, quote=True),
                row_id=row_id,
                topik=html_escape(topik),
                platform=html_escape(platform),
                tanggal=html_escape(tanggal),
                status_chip=_chip_html(status, _STATUS_CHIP_CLASS),
                sentimen_chip=_chip_html(sentimen, _SENTIMEN_CHIP_CLASS),
                ringkasan=html_escape(ringkasan),
                username=html_escape(username),
            )
        )
    return "\n".join(out)


def _komentar_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr class="empty-row"><td colspan="9">Belum ada data komentar.</td></tr>'
    out = []
    for r in rows:
        row_id = html_escape(str(r["id"]))
        sumber = str(r["sumber"])
        platform = str(r["platform"])
        tanggal = str(r["tanggal"])
        sentimen = str(r["sentimen"])
        topik = str(r["topik"])
        username = str(r["username"] or "")
        isi_singkat = str(r["isi_singkat"] or "")
        search_blob = f"{r['id']} {sumber} {platform} {tanggal} {sentimen} {topik} {username} {isi_singkat}"
        out.append(
            '<tr data-row="1" data-id="{id_attr}" data-sumber="{sumber_attr}" '
            'data-platform="{platform_attr}" data-tanggal="{tanggal_attr}" '
            'data-sentimen="{sentimen_attr}" data-topik="{topik_attr}" '
            'data-username="{username_attr}" data-isi="{isi_attr}" '
            'data-search="{search_attr}">'
            "<td>#{row_id}</td><td><strong>{sumber}</strong></td><td>{platform}</td><td>{tanggal}</td>"
            "<td>{sentimen_chip}</td><td>{topik}</td><td>{username}</td><td>{isi_singkat}</td>"
            '<td><div class="row-actions">'
            '<button type="button" class="row-act-btn" onclick="startEditKomentar(this)" title="Edit komentar #{row_id}" aria-label="Edit komentar #{row_id}">'
            '<i data-lucide="pencil" style="width:14px; height:14px;"></i></button>'
            '<button type="button" class="row-act-btn danger" onclick="openDeleteConfirm(\'komentar\', this)" title="Hapus komentar #{row_id}" aria-label="Hapus komentar #{row_id}">'
            '<i data-lucide="trash-2" style="width:14px; height:14px;"></i></button>'
            "</div></td></tr>".format(
                id_attr=html_escape(str(r["id"]), quote=True),
                sumber_attr=html_escape(sumber, quote=True),
                platform_attr=html_escape(platform, quote=True),
                tanggal_attr=html_escape(tanggal, quote=True),
                sentimen_attr=html_escape(sentimen, quote=True),
                topik_attr=html_escape(topik, quote=True),
                username_attr=html_escape(username, quote=True),
                isi_attr=html_escape(isi_singkat, quote=True),
                search_attr=html_escape(search_blob, quote=True),
                row_id=row_id,
                sumber=html_escape(sumber),
                platform=html_escape(platform),
                tanggal=html_escape(tanggal),
                sentimen_chip=_chip_html(sentimen, _SENTIMEN_CHIP_CLASS),
                topik=html_escape(topik),
                username=html_escape(username),
                isi_singkat=html_escape(isi_singkat),
            )
        )
    return "\n".join(out)


def _komentar_pagination_html(page: int, per_page: int, total: int) -> str:
    if total <= per_page:
        return ""
    total_pages = max(1, (total + per_page - 1) // per_page)
    start_idx = (page - 1) * per_page + 1
    end_idx = min(page * per_page, total)
    prev_html = (
        f'<a class="btn" href="/data-operasional?tab=komentar&amp;page={page - 1}" '
        f'style="padding:5px 10px; font-size:12px; text-decoration:none;">&larr; Sebelumnya</a>'
        if page > 1
        else '<span style="opacity:0.45; font-size:12px;">&larr; Sebelumnya</span>'
    )
    next_html = (
        f'<a class="btn" href="/data-operasional?tab=komentar&amp;page={page + 1}" '
        f'style="padding:5px 10px; font-size:12px; text-decoration:none;">Berikutnya &rarr;</a>'
        if page < total_pages
        else '<span style="opacity:0.45; font-size:12px;">Berikutnya &rarr;</span>'
    )
    return (
        '<div style="display:flex; align-items:center; justify-content:space-between; '
        'padding:10px 14px; border-top:1px solid var(--border); font-size:12.5px; '
        'color:var(--text-secondary);">'
        f"<span>Menampilkan {start_idx}–{end_idx} dari {total} komentar "
        f"(halaman {page}/{total_pages})</span>"
        f'<div style="display:flex; gap:10px; align-items:center;">{prev_html}{next_html}</div>'
        "</div>"
    )


def _render_data_ops_page(
    message: Optional[str],
    insiden: list[dict],
    komentar: list[dict],
    active_tab: str = "insiden",
    *,
    komentar_total: Optional[int] = None,
    komentar_negatif: Optional[int] = None,
    komentar_page: int = 1,
    komentar_per_page: int = KOMENTAR_PAGE_SIZE,
    komentar_topics: Optional[tuple[str, ...]] = None,
    user: Optional[dict] = None,
) -> str:
    message_html = (
        '<div class="toast-banner" id="ops-toast" role="status" aria-live="polite">'
        '<span class="toast-banner-left">'
        '<i data-lucide="check-circle-2" style="width:17px; height:17px; flex-shrink:0;"></i>'
        f"<span>{html_escape(message)}</span>"
        "</span>"
        '<button type="button" class="toast-close" onclick="this.parentElement.remove()" aria-label="Tutup pesan">'
        '<i data-lucide="x" style="width:15px; height:15px;"></i>'
        "</button></div>"
        if message
        else ""
    )
    count_insiden = len(insiden)
    count_insiden_baru = sum(
        1 for r in insiden if str(r.get("status_penanganan") or "").lower() == "baru"
    )
    count_komentar = len(komentar) if komentar_total is None else int(komentar_total)
    count_negatif = (
        sum(1 for r in komentar if str(r.get("sentimen") or "").lower() == "negatif")
        if komentar_negatif is None
        else int(komentar_negatif)
    )
    pct_negatif = f"{round((count_negatif / count_komentar) * 100)}%" if count_komentar > 0 else "0%"
    effective_komentar_topics = (
        komentar_topics if komentar_topics is not None else get_registered_topics("komentar")
    )

    user_name = html_escape(str((user or {}).get("nama") or ""))
    user_role_label = html_escape(str((user or {}).get("role_label") or ""))
    user_role = html_escape(str((user or {}).get("role") or ""))
    can_write_flag = "true" if can_write_data_ops((user or {}).get("role")) else "false"

    return (
        _load_data_ops_html_template()
        .replace("__MESSAGE_HTML__", message_html)
        .replace("__ROWS_INSIDEN__", _insiden_rows(insiden))
        .replace("__ROWS_KOMENTAR__", _komentar_rows(komentar))
        .replace("__KOMENTAR_PAGINATION_HTML__", _komentar_pagination_html(komentar_page, komentar_per_page, count_komentar))
        .replace("__COUNT_INSIDEN__", str(count_insiden))
        .replace("__COUNT_INSIDEN_BARU__", str(count_insiden_baru))
        .replace("__COUNT_KOMENTAR__", str(count_komentar))
        .replace("__PCT_NEGATIF__", html_escape(pct_negatif))
        .replace("__OPTIONS_TOPIK_KOMENTAR__", _select_options(effective_komentar_topics))
        .replace("__OPTIONS_TOPIK__", _select_options(INSIDEN_TOPIK))
        .replace("__OPTIONS_STATUS__", _select_options(INSIDEN_STATUS))
        .replace("__OPTIONS_SENTIMEN__", _select_options(tuple(reversed(SENTIMEN_VALUES))))
        .replace("__ACTIVE_TAB__", "komentar" if active_tab == "komentar" else "insiden")
        .replace("__USER_NAME__", user_name)
        .replace("__USER_ROLE_LABEL__", user_role_label)
        .replace("__USER_ROLE__", user_role)
        .replace("__CAN_WRITE_DATA_OPS__", can_write_flag)
    )


def _require_data_ops_writer(http_request: Request, action_label: str) -> dict:
    user = _require_authenticated_api(
        http_request,
        audit_tool=action_label,
        audit_question=action_label,
    )
    if not can_write_data_ops(user["role"]):
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan=action_label,
            tool_dipanggil=action_label,
            akses_diizinkan=False,
            ringkasan_data_diakses="403 RBAC ditolak (role tidak berwenang menulis data operasional)",
        )
        raise HTTPException(
            status_code=403,
            detail="Akses ditolak: hanya Supervisor Insiden yang berwenang menambah, mengubah, menghapus, atau mengimpor data operasional.",
        )
    return user


@app.get("/data-operasional", response_class=HTMLResponse, tags=["Web UI"])
async def data_operasional_page(
    request: Request,
    msg: Optional[str] = None,
    tab: str = "insiden",
    page: int = 1,
):
    """Halaman data operasional: form tambah/edit + tabel daftar (baca via readonly)."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", status_code=303)
    if not can_view_data_ops(user["role"]):
        log_audit(
            user_id=user["user_id"],
            role=user["role"],
            pertanyaan="GET /data-operasional",
            tool_dipanggil="page:data_operasional",
            akses_diizinkan=False,
            ringkasan_data_diakses="403 RBAC ditolak (role tidak berwenang melihat data operasional)",
        )
        return HTMLResponse(
            content=_render_403_html(
                user,
                "Role Anda tidak memiliki izin untuk membuka halaman Data Operasional. "
                "Hanya Analis Operasional dan Supervisor Insiden yang dapat mengakses data ini.",
            ),
            status_code=403,
        )
    try:
        insiden = fetch_insiden()
        total_komentar, negatif_komentar = fetch_komentar_stats()
        total_pages = max(1, (total_komentar + KOMENTAR_PAGE_SIZE - 1) // KOMENTAR_PAGE_SIZE)
        safe_page = max(1, min(int(page), total_pages))
        komentar = fetch_komentar_terklasifikasi(
            limit=KOMENTAR_PAGE_SIZE,
            offset=(safe_page - 1) * KOMENTAR_PAGE_SIZE,
        )
        komentar_topics = get_registered_topics("komentar")
    except Exception as e:
        logger.warning(f"Gagal membaca data operasional: {e}")
        raise HTTPException(status_code=503, detail="Database operasional tidak tersedia")
    clean_msg = msg.strip()[:200] if msg and msg.strip() else None
    return HTMLResponse(
        content=_render_data_ops_page(
            clean_msg,
            insiden,
            komentar,
            active_tab=tab,
            komentar_total=total_komentar,
            komentar_negatif=negatif_komentar,
            komentar_page=safe_page,
            komentar_per_page=KOMENTAR_PAGE_SIZE,
            komentar_topics=komentar_topics,
            user=user,
        )
    )


@app.post("/data-operasional/insiden", response_class=HTMLResponse, tags=["Web UI"])
async def add_insiden(
    request: Request,
    topik: str = Form(...),
    platform: str = Form(...),
    tanggal_kejadian: str = Form(...),
    status_penanganan: str = Form(...),
    sentimen: str = Form(...),
    ringkasan: str = Form(""),
    username: str = Form(""),
):
    """Tambah insiden lewat form (tulis via role writer, INSERT saja)."""
    user = _require_data_ops_writer(request, "data_operasional:add_insiden")
    check_rate_limit(request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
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
    total_komentar, negatif_komentar = fetch_komentar_stats()
    invalidate_answer_cache()
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"POST /data-operasional/insiden ({topik})",
        tool_dipanggil="data_operasional:add_insiden",
        akses_diizinkan=True,
        ringkasan_data_diakses=f"tambah insiden topik={topik}, platform={platform.strip()}",
    )
    return HTMLResponse(
        content=_render_data_ops_page(
            f"Insiden '{topik}' berhasil ditambahkan.",
            fetch_insiden(),
            fetch_komentar_terklasifikasi(),
            komentar_total=total_komentar,
            komentar_negatif=negatif_komentar,
            user=user,
        )
    )


@app.post("/data-operasional/komentar", response_class=HTMLResponse, tags=["Web UI"])
async def add_komentar(
    request: Request,
    sumber: str = Form(...),
    platform: str = Form(...),
    tanggal: str = Form(...),
    sentimen: str = Form(...),
    topik: str = Form(...),
    username: str = Form(""),
    isi_singkat: str = Form(""),
):
    """Tambah komentar terklasifikasi lewat form (tulis via role writer)."""
    user = _require_data_ops_writer(request, "data_operasional:add_komentar")
    check_rate_limit(request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
    registered_topics = get_registered_topics("komentar")
    if topik not in registered_topics or sentimen not in SENTIMEN_VALUES:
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
    total_komentar, negatif_komentar = fetch_komentar_stats()
    invalidate_answer_cache()
    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"POST /data-operasional/komentar ({topik})",
        tool_dipanggil="data_operasional:add_komentar",
        akses_diizinkan=True,
        ringkasan_data_diakses=f"tambah komentar topik={topik}, platform={platform.strip()}",
    )
    return HTMLResponse(
        content=_render_data_ops_page(
            f"Komentar dari '{sumber.strip()}' berhasil ditambahkan.",
            fetch_insiden(),
            fetch_komentar_terklasifikasi(),
            active_tab="komentar",
            komentar_total=total_komentar,
            komentar_negatif=negatif_komentar,
            komentar_topics=registered_topics,
            user=user,
        )
    )


@app.put("/api/data-operasional/insiden/{insiden_id}", tags=["Data Operasional"])
async def update_insiden_endpoint(http_request: Request, insiden_id: int, payload: InsidenUpdateRequest):
    """Ubah baris insiden berdasarkan id (role sonar_writer, parameterized)."""
    user = _require_data_ops_writer(http_request, "data_operasional:update_insiden")
    check_rate_limit(http_request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
    if insiden_id <= 0:
        raise HTTPException(status_code=400, detail="ID insiden harus bilangan bulat positif")
    if (
        payload.topik not in INSIDEN_TOPIK
        or payload.status_penanganan not in INSIDEN_STATUS
        or payload.sentimen not in SENTIMEN_VALUES
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Nilai topik/status_penanganan/sentimen di luar whitelist. "
                f"Topik: {', '.join(INSIDEN_TOPIK)}; "
                f"Status: {', '.join(INSIDEN_STATUS)}; "
                f"Sentimen: {', '.join(SENTIMEN_VALUES)}."
            ),
        )
    platform = payload.platform.strip()
    if not platform or not _valid_date(payload.tanggal_kejadian):
        raise HTTPException(
            status_code=400,
            detail="Platform wajib diisi dan tanggal_kejadian harus format YYYY-MM-DD",
        )
    with get_write_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "UPDATE insiden "
                "SET topik = %s, platform = %s, tanggal_kejadian = %s, "
                "status_penanganan = %s, sentimen = %s, ringkasan = %s, username = %s "
                "WHERE id = %s "
                "RETURNING id, topik, platform, tanggal_kejadian, status_penanganan, "
                "sentimen, ringkasan, username",
                (
                    payload.topik,
                    platform,
                    payload.tanggal_kejadian,
                    payload.status_penanganan,
                    payload.sentimen,
                    (payload.ringkasan or "").strip() or None,
                    (payload.username or "").strip() or None,
                    insiden_id,
                ),
            )
            updated = cur.fetchone()
        conn.commit()
    if not updated:
        raise HTTPException(status_code=404, detail=f"Insiden #{insiden_id} tidak ditemukan")
    updated["tanggal_kejadian"] = str(updated["tanggal_kejadian"])
    invalidate_answer_cache()
    return {"status": "updated", "data": updated}


@app.delete("/api/data-operasional/insiden/{insiden_id}", tags=["Data Operasional"])
async def delete_insiden_endpoint(http_request: Request, insiden_id: int):
    """Hapus baris insiden berdasarkan id (role sonar_writer, parameterized)."""
    user = _require_data_ops_writer(http_request, "data_operasional:delete_insiden")
    check_rate_limit(http_request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
    if insiden_id <= 0:
        raise HTTPException(status_code=400, detail="ID insiden harus bilangan bulat positif")
    with get_write_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "DELETE FROM insiden WHERE id = %s "
                "RETURNING id, topik, platform, tanggal_kejadian, status_penanganan, sentimen",
                (insiden_id,),
            )
            deleted = cur.fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Insiden #{insiden_id} tidak ditemukan")
    deleted["tanggal_kejadian"] = str(deleted["tanggal_kejadian"])
    invalidate_answer_cache()
    return {"status": "deleted", "data": deleted}


@app.put("/api/data-operasional/komentar/{komentar_id}", tags=["Data Operasional"])
async def update_komentar_endpoint(http_request: Request, komentar_id: int, payload: KomentarUpdateRequest):
    """Ubah baris komentar terklasifikasi berdasarkan id (role sonar_writer, parameterized)."""
    user = _require_data_ops_writer(http_request, "data_operasional:update_komentar")
    check_rate_limit(http_request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
    if komentar_id <= 0:
        raise HTTPException(status_code=400, detail="ID komentar harus bilangan bulat positif")
    registered_topics = get_registered_topics("komentar")
    if payload.topik not in registered_topics or payload.sentimen not in SENTIMEN_VALUES:
        raise HTTPException(
            status_code=400,
            detail=(
                "Nilai topik/sentimen di luar whitelist. "
                f"Topik: {', '.join(registered_topics)}; "
                f"Sentimen: {', '.join(SENTIMEN_VALUES)}."
            ),
        )
    sumber = payload.sumber.strip()
    platform = payload.platform.strip()
    if not sumber or not platform or not _valid_date(payload.tanggal):
        raise HTTPException(
            status_code=400,
            detail="Sumber dan platform wajib diisi, tanggal harus format YYYY-MM-DD",
        )
    with get_write_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "UPDATE komentar_terklasifikasi "
                "SET sumber = %s, platform = %s, tanggal = %s, sentimen = %s, "
                "topik = %s, username = %s, isi_singkat = %s "
                "WHERE id = %s "
                "RETURNING id, sumber, platform, tanggal, sentimen, topik, username, isi_singkat",
                (
                    sumber,
                    platform,
                    payload.tanggal,
                    payload.sentimen,
                    payload.topik,
                    (payload.username or "").strip() or None,
                    (payload.isi_singkat or "").strip() or None,
                    komentar_id,
                ),
            )
            updated = cur.fetchone()
        conn.commit()
    if not updated:
        raise HTTPException(status_code=404, detail=f"Komentar #{komentar_id} tidak ditemukan")
    updated["tanggal"] = str(updated["tanggal"])
    invalidate_answer_cache()
    return {"status": "updated", "data": updated}


@app.delete("/api/data-operasional/komentar/{komentar_id}", tags=["Data Operasional"])
async def delete_komentar_endpoint(http_request: Request, komentar_id: int):
    """Hapus baris komentar terklasifikasi berdasarkan id (role sonar_writer, parameterized)."""
    user = _require_data_ops_writer(http_request, "data_operasional:delete_komentar")
    check_rate_limit(http_request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
    if komentar_id <= 0:
        raise HTTPException(status_code=400, detail="ID komentar harus bilangan bulat positif")
    with get_write_connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "DELETE FROM komentar_terklasifikasi WHERE id = %s "
                "RETURNING id, sumber, platform, tanggal, sentimen, topik",
                (komentar_id,),
            )
            deleted = cur.fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Komentar #{komentar_id} tidak ditemukan")
    deleted["tanggal"] = str(deleted["tanggal"])
    invalidate_answer_cache()
    return {"status": "deleted", "data": deleted}


@app.post("/api/data-operasional/komentar/import", tags=["Data Operasional"])
async def import_komentar_csv_endpoint(http_request: Request, file: UploadFile = File(...)):
    """Import komentar CSV secara idempotent ke PostgreSQL (role sonar_writer).

    Hanya menerima file ``.csv`` (maks. 5 MB) dengan header wajib:
    ``id,timestamp,platform,username,comment,sentiment,topic`` (``likes`` opsional, di-drop).
    """
    user = _require_data_ops_writer(http_request, "data_operasional:csv_import")
    check_rate_limit(http_request, "data-operasional", user_id=user["user_id"], max_requests=RATE_LIMIT_DATA_OPS_MAX)
    raw_filename = (file.filename or "").strip()
    safe_filename = Path(raw_filename.replace("\\", "/")).name
    if not safe_filename:
        raise HTTPException(status_code=400, detail="Nama file tidak valid atau kosong.")

    ext = Path(safe_filename).suffix.lower()
    if ext != ".csv":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Ekstensi file '{ext or '(tanpa ekstensi)'}' tidak didukung. "
                "Hanya menerima file .csv."
            ),
        )

    content = await file.read(CSV_IMPORT_MAX_BYTES + 1)
    if len(content) == 0:
        raise HTTPException(
            status_code=400,
            detail="File CSV kosong (0 byte) tidak dapat diproses.",
        )
    if len(content) > CSV_IMPORT_MAX_BYTES:
        max_mb = CSV_IMPORT_MAX_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=400,
            detail=f"Ukuran file melebihi batas maksimal {max_mb:.0f} MB.",
        )

    sumber = derive_sumber_from_filename(safe_filename)
    lf_trace = _lf_trace(
        "data_operasional_komentar_import",
        safe_filename,
        {"sumber": sumber, "size_bytes": len(content)},
    )
    lf_span = _lf_span(
        lf_trace,
        "komentar_csv_import",
        {"basename": safe_filename, "sumber": sumber, "size_bytes": len(content)},
    )

    try:
        csv_text = decode_csv_bytes(content)
        result = import_komentar_csv_text(csv_text=csv_text, sumber=sumber)
    except CsvImportValidationError as exc:
        _lf_end(lf_span, output={"error": "validation_error"}, level="WARNING")
        _lf_update(lf_trace, output={"status": "rejected"}, level="WARNING")
        _lf_flush()
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.warning(f"Import CSV komentar gagal: {type(exc).__name__}: {exc}")
        _lf_end(lf_span, output={"error": type(exc).__name__}, level="ERROR")
        _lf_update(lf_trace, output={"status": "error"}, level="ERROR")
        _lf_flush()
        raise HTTPException(
            status_code=503,
            detail="Gagal memproses import CSV ke database operasional.",
        )

    lf_summary = {
        "inserted": result["inserted"],
        "skipped": result["skipped"],
        "skipped_duplicate": result["skipped_duplicate"],
        "skipped_invalid": result["skipped_invalid"],
        "skip_reasons": result["skip_reasons"],
        "newly_registered_topics_count": len(result["newly_registered_topics"]),
        "total_rows_after": result["total_rows_after"],
    }
    _lf_end(lf_span, output=lf_summary)
    _lf_update(lf_trace, output=lf_summary)
    _lf_flush()

    log_audit(
        user_id=user["user_id"],
        role=user["role"],
        pertanyaan=f"CSV import {safe_filename}",
        tool_dipanggil="data_operasional:csv_import",
        akses_diizinkan=True,
        ringkasan_data_diakses=(
            f"inserted={result['inserted']}, skipped={result['skipped']}, "
            f"total_after={result['total_rows_after']}"
        ),
    )

    invalidate_answer_cache()

    return {
        "status": "ok",
        "sumber": result["sumber"],
        "inserted": result["inserted"],
        "skipped": result["skipped"],
        "skipped_duplicate": result["skipped_duplicate"],
        "skipped_invalid": result["skipped_invalid"],
        "skip_reasons": result["skip_reasons"],
        "newly_registered_topics": result["newly_registered_topics"],
        "total_rows_after": result["total_rows_after"],
        "dropped_columns": result["dropped_columns"],
    }

@lru_cache(maxsize=1)
def _load_ui_html_template() -> str:
    return Path(__file__).with_name("ui.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse, tags=["Web UI"])
async def serve_chatbot_ui(request: Request):
    """Tampilan web interaktif Chatbot S.O.N.A.R — Modern Documents & AI Dashboard."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse("/login", status_code=303)
    html_content = (
        _load_ui_html_template()
        .replace("__OLLAMA_MODEL__", OLLAMA_MODEL)
        .replace("__GEMINI_MODEL__", GEMINI_MODEL)
        .replace("__USER_NAME__", html_escape(user["nama"]))
        .replace("__USER_ROLE_LABEL__", html_escape(user["role_label"]))
        .replace("__USER_ROLE__", html_escape(user["role"]))
        .replace("__USER_INITIALS__", html_escape(_user_initials(user["nama"])))
    )
    return HTMLResponse(content=html_content)

