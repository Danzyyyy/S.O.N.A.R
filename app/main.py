import json
import logging
import os
import re
from html import escape as html_escape
from datetime import datetime, timezone
from typing import List, Literal, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.embeddings import embed_text
from app.ingest import ingest_knowledge_base
from app.router import route_query
from app.reranker import Reranker
from app.vector_store import VectorStore
from app.preprocessing import load_slang_dict, normalize_comment
from psycopg.rows import dict_row

from app.db import get_connection, get_write_connection
from app.agent import DEFAULT_MAX_TOOL_ROUNDS, SYSTEM_PROMPT_AGENT, build_agent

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
    model: Optional[str] = Field(default=None, description="Nama model Ollama yang dipilih pengguna")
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
    done: bool = True
    called_tools: List[str] = Field(default_factory=list)
    tool_rounds: int = 0
    force_answer_used: bool = False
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
                hits = reranker.rerank(retrieval_query, hits, top_k=k)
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
    "\n\nAturan grounding (WAJIB):\n"
    "- Jawab HANYA berdasarkan konteks referensi di bawah ini (SOP pendukung dan komentar media sosial). "
    "Jangan menambahkan fakta, angka, atau langkah yang tidak ada di konteks.\n"
    "- Setiap fakta penting harus bisa ditelusuri ke sumbernya - sebutkan sumbernya (nama file SOP atau id komentar) "
    "saat menyampaikan fakta tersebut.\n"
    "- Jawablah dari konteks: cari angka, langkah, atau pernyataan di konteks yang menjawab pertanyaan, lalu sampaikan beserta sumbernya. "
    "Hanya bila setelah memeriksa seluruh konteks tidak ada satu pun bagian yang menjawab pertanyaan, katakan dengan jujur bahwa "
    "dokumen yang tersedia tidak memuat jawaban atas pertanyaan ini. Jangan mengarang akar masalah, penyebab, atau solusi.\n"
    "- Komentar media sosial adalah bukti netizen, bukan SOP resmi: bedakan dengan jelas antara apa kata SOP dan apa kata komentar.\n"
    "- Bila konteks berisi SOP dan komentar yang bertentangan, utamakan SOP dan sebutkan perbedaannya."
)

SYSTEM_PROMPT_NO_CONTEXT = SYSTEM_PROMPT_BASE + (
    "\n\nTidak ada dokumen yang relevan ditemukan di SOP maupun komentar media sosial untuk pertanyaan ini.\n"
    "Aturan (WAJIB):\n"
    "- Katakan dengan jujur bahwa tidak ada data insiden yang relevan di dokumen yang tersedia.\n"
    "- Jangan mengarang akar masalah, penyebab, angka, atau isi SOP.\n"
    "- Boleh menyarankan langkah umum yang aman dan netral (misalnya memeriksa kembali nanti, menghubungi layanan "
    "pelanggan resmi, atau mencatat detail kejadian) tanpa mengklaim itu sebagai penyebab atau solusi dari insiden yang ditanyakan.\n"
    "- Bila pertanyaan di luar topik insiden media sosial/SOP, jawab singkat dari pengetahuan umum dan sebutkan bahwa itu bukan dari dokumen internal."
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


def prepare_chat_grounding(payload: ChatRequest, user_query: str, route_info: dict) -> tuple[str, str]:
    """Tentukan system prompt + konteks RAG untuk satu pertanyaan chat.

    Mengembalikan (system_content, rag_context). Empat jalur (M14):
      - use_rag=False -> prompt RAG_OFF, retrieval TIDAK dipanggil.
      - route DIRECT_CHAT -> prompt dasar, tanpa retrieval (sapaan /
        obrolan ringan; keputusan router, bukan kegagalan retrieval).
      - use_rag=True + docs ditemukan -> prompt RAG + konteks berlabel.
      - use_rag=True + docs kosong/gagal -> prompt NO_CONTEXT.
    retrieve_relevant_context sudah fail-open (gagal embed/index -> []),
    jadi jalur NO_CONTEXT juga menutup kasus OpenSearch tak terjangkau
    atau index kosong - tanpa 500.
    """
    if not payload.use_rag:
        return SYSTEM_PROMPT_RAG_OFF, ""
    if not user_query or route_info.get("route") == "DIRECT_CHAT":
        return SYSTEM_PROMPT_BASE, ""
    docs = retrieve_relevant_context(
        user_query,
        search_method=payload.search_method,
        use_reranking=payload.use_reranking,
        normalize_query_flag=payload.normalize_query,
    )
    if not docs:
        return SYSTEM_PROMPT_NO_CONTEXT, ""
    rag_context = _format_rag_context(docs)
    system_content = (
        SYSTEM_PROMPT_RAG
        + f"\n\nBerikut adalah konteks referensi / SOP pendukung yang relevan:\n{rag_context}\n\n"
        "Gunakan referensi di atas untuk memberikan jawaban yang akurat dan berbasis fakta."
    )
    return system_content, rag_context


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
        "chat_models": chat_models or ["llama3.2:3b", "qwen2.5:3b"]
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

    # Fase 2a - Router: tentukan rute sebelum retrieval (WEB_SEARCH
    # belum didukung, diperlakukan sebagai VECTORSTORE di router.py).
    # use_rag=False: router tidak dipanggil - rutenya tidak relevan
    # karena retrieval dilewati sepenuhnya (M14).
    route_info = {"route": "VECTORSTORE", "topic": "OTHER", "fallback": True}
    if user_query and payload.use_rag:
        route_info = route_query(user_query, OLLAMA_BASE_URL)
        logger.info("Router: route=%s topic=%s fallback=%s",
                    route_info.get("route"), route_info.get("topic"),
                    route_info.get("fallback"))

    # M14 grounding: switch use_rag + 3 prompt + fallback + label [source].
    # prepare_chat_grounding memanggil retrieval hanya bila perlu.
    system_content, _rag_context = prepare_chat_grounding(payload, user_query, route_info)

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

    try:
        async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
            req_data = {
                "model": selected_model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": payload.temperature,
                    "num_predict": CHAT_MAX_TOKENS,
                }
            }
            res = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=req_data)
            
            if res.status_code != 200:
                raise HTTPException(
                    status_code=res.status_code,
                    detail=f"Ollama API error: {res.text}"
                )
            
            data = res.json()
            reply = data.get("message", {}).get("content", "")
            return ChatResponse(response=reply, model=selected_model, done=True)

    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Tidak dapat terhubung ke Ollama di {OLLAMA_BASE_URL}: {str(e)}"
        )


@app.post("/api/agent/chat", response_model=AgentChatResponse, tags=["Agent"])
def agent_chat_endpoint(payload: AgentChatRequest):
    """Chat agent LangGraph M24 dengan satu tool: cari_sop_insiden.

    Endpoint ini terpisah dari /api/chat dan /api/chat/stream supaya
    perilaku agent bisa dibandingkan berdampingan dengan jalur lama.
    Fungsi sync (bukan async) supaya FastAPI menjalankannya di threadpool;
    graph berisi panggilan Ollama + reranking CPU yang blocking.
    """
    if not payload.message and not payload.messages:
        raise HTTPException(status_code=400, detail="messages kosong")
    if payload.messages is not None and len(payload.messages) == 0 and not payload.message:
        raise HTTPException(status_code=400, detail="messages kosong")

    selected_model = payload.model or OLLAMA_MODEL
    messages = [{"role": "system", "content": SYSTEM_PROMPT_AGENT}]
    if payload.history:
        for item in payload.history:
            messages.append({"role": item.role, "content": item.content})
    if payload.messages:
        for item in payload.messages:
            messages.append({"role": item.role, "content": item.content})
    elif payload.message:
        messages.append({"role": "user", "content": payload.message})

    agent = build_agent(
        ollama_base_url=OLLAMA_BASE_URL,
        model=selected_model,
        retrieve_context=retrieve_relevant_context,
        format_context=_format_rag_context,
        temperature=payload.temperature if payload.temperature is not None else 0.2,
        max_tokens=CHAT_MAX_TOKENS,
        timeout=CHAT_TIMEOUT,
        max_tool_rounds=DEFAULT_MAX_TOOL_ROUNDS,
    )

    try:
        final_state = agent.invoke(
            {
                "messages": messages,
                "tool_rounds": 0,
                "called_tools": [],
                "tool_events": [],
                "force_answer_used": False,
            },
            config={
                "recursion_limit": max(10, DEFAULT_MAX_TOOL_ROUNDS * 3 + 5),
            },
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Tidak dapat terhubung ke Ollama di {OLLAMA_BASE_URL}: {str(e)}",
        )
    except httpx.HTTPStatusError as e:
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

    done = bool(reply)
    if not reply:
        reply = (
            "Model tidak menghasilkan jawaban final untuk pertanyaan ini. "
            "Silakan coba lagi atau gunakan jalur chat biasa."
        )

    return AgentChatResponse(
        response=reply,
        model=selected_model,
        done=done,
        called_tools=final_state.get("called_tools") or [],
        tool_rounds=int(final_state.get("tool_rounds") or 0),
        force_answer_used=bool(final_state.get("force_answer_used")),
        tool_events=final_state.get("tool_events") or [],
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

    # Fase 2a - Router: tentukan rute sebelum retrieval (WEB_SEARCH
    # belum didukung, diperlakukan sebagai VECTORSTORE di router.py).
    # use_rag=False: router tidak dipanggil - rutenya tidak relevan
    # karena retrieval dilewati sepenuhnya (M14).
    route_info = {"route": "VECTORSTORE", "topic": "OTHER", "fallback": True}
    if user_query and payload.use_rag:
        route_info = route_query(user_query, OLLAMA_BASE_URL)
        logger.info("Router: route=%s topic=%s fallback=%s",
                    route_info.get("route"), route_info.get("topic"),
                    route_info.get("fallback"))

    # M14 grounding: switch use_rag + 3 prompt + fallback + label [source].
    # prepare_chat_grounding memanggil retrieval hanya bila perlu.
    system_content, _rag_context = prepare_chat_grounding(payload, user_query, route_info)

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
        try:
            async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
                req_data = {
                    "model": selected_model,
                    "messages": messages,
                    "stream": True,
                    "options": {
                        "temperature": payload.temperature,
                        "num_predict": CHAT_MAX_TOKENS,
                    }
                }
                async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=req_data) as response:
                    async for line in response.aiter_lines():
                        if line:
                            try:
                                chunk = json.loads(line)
                                text_chunk = chunk.get("message", {}).get("content", "")
                                if text_chunk:
                                    yield f"data: {json.dumps({'content': text_chunk})}\n\n"
                                if chunk.get("done", False):
                                    yield f"data: {json.dumps({'done': True})}\n\n"
                                    break
                            except Exception:
                                pass
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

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
    """Tampilan web interaktif Chatbot S.O.N.A.R ΓÇö Desain Modern AI Canvas (Gemini & ChatGPT style)."""
    html_content = """<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>S.O.N.A.R ΓÇö Social Media AI Analyst</title>
    <!-- Google Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    
    <!-- Marked.js Markdown Parser -->
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>

    <!-- Highlight.js Syntax Highlighting -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark-dimmed.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>

    <!-- Lucide Icons -->
    <script src="https://unpkg.com/lucide@latest"></script>

    <style>
        :root {
            --bg-canvas: #131314;
            --bg-sidebar: #1e1f20;
            --bg-surface: #1e1f20;
            --bg-card: #282a2c;
            --bg-card-hover: #333538;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-light: rgba(255, 255, 255, 0.14);
            --accent-blue: #4285f4;
            --accent-purple: #9b72cb;
            --accent-gradient: linear-gradient(135deg, #4285f4 0%, #9b72cb 100%);
            --text-primary: #e3e3e3;
            --text-secondary: #9aa0a6;
            --text-muted: #70757a;
            --user-bubble: #282a2c;
            --code-bg: #18191a;
            --sidebar-width: 280px;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        body {
            background-color: var(--bg-canvas);
            color: var(--text-primary);
            display: flex;
            height: 100vh;
            width: 100vw;
            overflow: hidden;
        }

        /* ================= SIDEBAR ================= */
        .sidebar {
            width: var(--sidebar-width);
            min-width: var(--sidebar-width);
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
            display: flex;
            flex-direction: column;
            transition: all 0.28s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            z-index: 50;
        }

        .sidebar.collapsed {
            width: 0;
            min-width: 0;
            padding: 0;
            border-right: 1px solid transparent;
            overflow: hidden;
        }

        .sidebar-header {
            padding: 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            text-decoration: none;
            color: inherit;
        }

        .brand-logo-icon {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: var(--accent-gradient);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            box-shadow: 0 4px 14px rgba(66, 133, 244, 0.35);
        }

        .brand-title {
            font-weight: 700;
            font-size: 15px;
            letter-spacing: -0.2px;
            color: #fff;
        }

        .brand-tag {
            font-size: 10px;
            color: var(--text-secondary);
            font-weight: 500;
        }

        .sidebar-collapse-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            cursor: pointer;
            padding: 8px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: background 0.15s, color 0.15s;
        }

        .sidebar-collapse-btn:hover {
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-primary);
        }

        /* New Chat Button */
        .new-chat-wrapper {
            padding: 0 14px 14px 14px;
        }

        .btn-new-chat {
            width: 100%;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid var(--border-subtle);
            color: var(--text-primary);
            padding: 11px 16px;
            border-radius: 24px;
            font-size: 13.5px;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 10px;
            transition: all 0.2s ease;
        }

        .btn-new-chat:hover {
            background: rgba(255, 255, 255, 0.12);
            border-color: rgba(255, 255, 255, 0.22);
            transform: translateY(-1px);
        }

        /* History List */
        .history-section {
            flex: 1;
            overflow-y: auto;
            padding: 0 10px;
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .history-label {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: var(--text-muted);
            padding: 8px 10px 4px 10px;
        }

        .history-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 9px 12px;
            border-radius: 10px;
            color: var(--text-secondary);
            font-size: 13px;
            cursor: pointer;
            transition: all 0.15s ease;
            position: relative;
            group: item;
        }

        .history-item:hover, .history-item.active {
            background: rgba(255, 255, 255, 0.06);
            color: var(--text-primary);
        }

        .history-item.active {
            font-weight: 600;
            color: #fff;
            border-left: 3px solid var(--accent-blue);
        }

        .history-title {
            display: flex;
            align-items: center;
            gap: 8px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            max-width: 190px;
        }

        .history-actions {
            display: none;
            align-items: center;
            gap: 4px;
        }

        .history-item:hover .history-actions {
            display: flex;
        }

        .history-btn {
            background: transparent;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            padding: 3px;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .history-btn:hover {
            color: #f87171;
            background: rgba(255, 255, 255, 0.1);
        }

        /* Sidebar Footer */
        .sidebar-footer {
            padding: 14px 16px;
            border-top: 1px solid var(--border-subtle);
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .status-pill {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border-subtle);
            border-radius: 8px;
            padding: 8px 10px;
            font-size: 12px;
        }

        .status-indicator {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-weight: 500;
        }

        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #94a3b8;
        }

        .status-dot.online {
            background: #34d399;
            box-shadow: 0 0 8px rgba(52, 211, 153, 0.6);
        }

        .status-dot.offline {
            background: #ef4444;
        }

        .footer-link-btn {
            display: flex;
            align-items: center;
            gap: 8px;
            color: var(--text-secondary);
            text-decoration: none;
            font-size: 12.5px;
            padding: 6px 8px;
            border-radius: 6px;
            transition: all 0.15s;
        }

        .footer-link-btn:hover {
            background: rgba(255, 255, 255, 0.05);
            color: var(--text-primary);
        }

        /* ================= MAIN CHAT CANVAS ================= */
        .main-canvas {
            flex: 1;
            display: flex;
            flex-direction: column;
            height: 100vh;
            background-color: var(--bg-canvas);
            position: relative;
            overflow: hidden;
        }

        /* Top Header */
        .canvas-header {
            height: 56px;
            padding: 0 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            flex-shrink: 0;
            z-index: 20;
        }

        .header-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .header-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            cursor: pointer;
            padding: 8px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.15s;
        }

        .header-btn:hover {
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-primary);
        }

        .model-select-wrapper {
            position: relative;
            display: inline-flex;
            align-items: center;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--border-light);
            border-radius: 20px;
            padding: 3px 12px 3px 12px;
            gap: 8px;
            transition: all 0.2s ease;
        }

        .model-select-wrapper:hover, .model-select-wrapper:focus-within {
            background: rgba(255, 255, 255, 0.09);
            border-color: rgba(66, 133, 244, 0.5);
            box-shadow: 0 0 14px rgba(66, 133, 244, 0.2);
        }

        .model-select-icon {
            width: 15px;
            height: 15px;
            color: var(--accent-blue);
            flex-shrink: 0;
        }

        .model-select-dropdown {
            background: transparent;
            border: none;
            color: var(--text-primary);
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            outline: none;
            padding-right: 20px;
            appearance: none;
            -webkit-appearance: none;
            -moz-appearance: none;
        }

        .model-select-dropdown option {
            background: #1e1f20;
            color: #fff;
            padding: 8px 12px;
        }

        .model-select-arrow {
            position: absolute;
            right: 10px;
            pointer-events: none;
            width: 14px;
            height: 14px;
            color: var(--text-secondary);
        }

        /* Scrollable Chat Area */
        .chat-scroll-area {
            flex: 1;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            scroll-behavior: smooth;
        }

        .chat-content-container {
            max-width: 800px;
            width: 100%;
            margin: 0 auto;
            padding: 24px 20px 140px 20px;
            display: flex;
            flex-direction: column;
            gap: 24px;
        }

        /* ================= ZERO STATE ================= */
        .zero-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 55vh;
            text-align: center;
            padding: 20px;
            animation: fadeIn 0.4s ease;
        }

        .zero-icon-glow {
            width: 64px;
            height: 64px;
            border-radius: 20px;
            background: var(--accent-gradient);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #fff;
            margin-bottom: 20px;
            box-shadow: 0 12px 30px rgba(66, 133, 244, 0.35);
        }

        .zero-title {
            font-size: 28px;
            font-weight: 700;
            color: #f1f3f4;
            letter-spacing: -0.5px;
            margin-bottom: 8px;
            background: linear-gradient(135deg, #ffffff 60%, #9aa0a6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .zero-subtitle {
            font-size: 14px;
            color: var(--text-secondary);
            max-width: 500px;
            line-height: 1.5;
            margin-bottom: 36px;
        }

        /* Prompt Suggestions Grid */
        .suggestions-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            width: 100%;
            max-width: 680px;
        }

        .prompt-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 16px;
            cursor: pointer;
            text-align: left;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }

        .prompt-card:hover {
            background: var(--bg-card-hover);
            border-color: rgba(66, 133, 244, 0.4);
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
        }

        .prompt-card-icon {
            font-size: 20px;
            margin-bottom: 8px;
        }

        .prompt-card-title {
            font-size: 13.5px;
            font-weight: 600;
            color: #fff;
            margin-bottom: 4px;
        }

        .prompt-card-desc {
            font-size: 12px;
            color: var(--text-secondary);
            line-height: 1.4;
        }

        /* ================= CHAT MESSAGES ================= */
        .message-group {
            display: flex;
            flex-direction: column;
            gap: 18px;
            animation: fadeIn 0.25s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .turn-row {
            display: flex;
            gap: 14px;
            width: 100%;
        }

        .turn-row.user {
            justify-content: flex-end;
        }

        .avatar-box {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            font-size: 14px;
        }

        .turn-row.assistant .avatar-box {
            background: var(--accent-gradient);
            color: #fff;
            box-shadow: 0 2px 10px rgba(66, 133, 244, 0.3);
        }

        .turn-row.user .avatar-box {
            background: #3c4043;
            color: #fff;
        }

        .message-body {
            flex: 1;
            max-width: 90%;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }

        .turn-row.user .message-body {
            align-items: flex-end;
            max-width: 80%;
        }

        .user-text-bubble {
            background: var(--user-bubble);
            color: #ffffff;
            padding: 12px 18px;
            border-radius: 18px;
            font-size: 14.5px;
            line-height: 1.5;
            white-space: pre-wrap;
            border: 1px solid rgba(255, 255, 255, 0.06);
        }

        .assistant-content {
            font-size: 14.5px;
            line-height: 1.65;
            color: var(--text-primary);
            overflow-wrap: break-word;
        }

        /* Markdown Styling */
        .assistant-content h1, .assistant-content h2, .assistant-content h3 {
            color: #fff;
            margin: 14px 0 8px 0;
            font-weight: 600;
        }
        .assistant-content h1 { font-size: 18px; }
        .assistant-content h2 { font-size: 16px; }
        .assistant-content h3 { font-size: 14.5px; }
        .assistant-content p { margin-bottom: 10px; }
        .assistant-content ul, .assistant-content ol {
            margin: 8px 0 12px 20px;
        }
        .assistant-content li { margin-bottom: 4px; }
        .assistant-content blockquote {
            border-left: 3px solid var(--accent-blue);
            background: rgba(66, 133, 244, 0.05);
            padding: 8px 14px;
            border-radius: 0 8px 8px 0;
            margin: 10px 0;
            color: #c4c7c5;
            font-style: italic;
        }
        .assistant-content table {
            width: 100%;
            border-collapse: collapse;
            margin: 14px 0;
            font-size: 13.5px;
        }
        .assistant-content th, .assistant-content td {
            border: 1px solid var(--border-subtle);
            padding: 8px 12px;
            text-align: left;
        }
        .assistant-content th {
            background: rgba(255, 255, 255, 0.04);
            color: #fff;
        }

        /* Code Block Container with Copy Code Button */
        .code-container {
            position: relative;
            background: var(--code-bg);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            margin: 12px 0;
            overflow: hidden;
        }
        .code-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: rgba(255, 255, 255, 0.03);
            padding: 6px 12px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            font-size: 11px;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 600;
        }
        .copy-code-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            font-size: 11.5px;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 6px;
            border-radius: 4px;
            transition: all 0.15s;
        }
        .copy-code-btn:hover {
            background: rgba(255, 255, 255, 0.1);
            color: #fff;
        }
        .code-container pre {
            margin: 0;
            padding: 12px 14px;
            overflow-x: auto;
            font-family: 'Consolas', 'Courier New', monospace;
            font-size: 13px;
            line-height: 1.5;
        }

        /* Message Action Buttons (Copy, Regenerate, Thumbs) */
        .message-action-bar {
            display: flex;
            align-items: center;
            gap: 6px;
            margin-top: 4px;
            opacity: 0.85;
        }

        .action-chip-btn {
            background: transparent;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            padding: 5px 8px;
            border-radius: 6px;
            font-size: 12px;
            display: inline-flex;
            align-items: center;
            gap: 5px;
            transition: all 0.15s;
        }

        .action-chip-btn:hover {
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-primary);
        }

        .action-chip-btn.active {
            color: var(--accent-blue);
            background: rgba(66, 133, 244, 0.1);
        }

        /* Thinking / Shimmer Indicator */
        .thinking-indicator {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 14px;
            background: rgba(66, 133, 244, 0.08);
            border: 1px solid rgba(66, 133, 244, 0.2);
            border-radius: 20px;
            font-size: 12.5px;
            color: #8ab4f8;
            margin-top: 4px;
            animation: pulseGlow 1.8s infinite;
        }

        @keyframes pulseGlow {
            0%, 100% { opacity: 0.7; transform: scale(0.99); }
            50% { opacity: 1; transform: scale(1); }
        }

        .dot-flashing {
            display: flex;
            gap: 4px;
        }
        .dot-flashing span {
            width: 4px;
            height: 4px;
            background-color: #8ab4f8;
            border-radius: 50%;
            animation: flash 1.2s infinite ease-in-out;
        }
        .dot-flashing span:nth-child(2) { animation-delay: 0.2s; }
        .dot-flashing span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes flash {
            0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }
            40% { opacity: 1; transform: scale(1.2); }
        }

        /* ================= SMART FLOATING INPUT BAR ================= */
        .input-dock {
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            background: linear-gradient(180deg, transparent 0%, rgba(19, 19, 20, 0.95) 40%, #131314 100%);
            padding: 10px 20px 18px 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            pointer-events: none;
            z-index: 30;
        }

        .input-dock-inner {
            max-width: 768px;
            width: 100%;
            pointer-events: auto;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }

        .input-pill-container {
            background: #1e1f20;
            border: 1px solid var(--border-light);
            border-radius: 24px;
            padding: 8px 12px 8px 16px;
            display: flex;
            align-items: flex-end;
            gap: 10px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
            transition: border-color 0.2s, box-shadow 0.2s;
        }

        .input-pill-container:focus-within {
            border-color: rgba(66, 133, 244, 0.6);
            box-shadow: 0 10px 30px rgba(66, 133, 244, 0.15);
        }

        .input-action-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            cursor: pointer;
            width: 34px;
            height: 34px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            margin-bottom: 2px;
            transition: all 0.15s;
        }

        .input-action-btn:hover {
            background: rgba(255, 255, 255, 0.08);
            color: var(--text-primary);
        }

        .chat-textarea {
            flex: 1;
            background: transparent;
            border: none;
            color: #fff;
            font-size: 14.5px;
            line-height: 1.5;
            padding: 6px 0;
            outline: none;
            resize: none;
            max-height: 200px;
            min-height: 24px;
            overflow-y: auto;
        }

        .chat-textarea::placeholder {
            color: var(--text-muted);
        }

        /* Send / Stop Generating Button */
        .btn-send-dock {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            border: none;
            background: #fff;
            color: #131314;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            transition: all 0.2s ease;
            margin-bottom: 2px;
        }

        .btn-send-dock:hover {
            transform: scale(1.05);
            background: #f1f3f4;
        }

        .btn-send-dock:disabled {
            background: rgba(255, 255, 255, 0.2);
            color: rgba(255, 255, 255, 0.4);
            cursor: not-allowed;
            transform: none;
        }

        .btn-send-dock.is-streaming {
            background: #ea4335;
            color: #fff;
            animation: pulseStop 1.5s infinite;
        }

        @keyframes pulseStop {
            0%, 100% { box-shadow: 0 0 0 0 rgba(234, 67, 53, 0.4); }
            50% { box-shadow: 0 0 0 6px rgba(234, 67, 53, 0); }
        }

        .dock-disclaimer {
            font-size: 11.5px;
            color: var(--text-muted);
            text-align: center;
            letter-spacing: -0.1px;
        }

        /* Custom Scrollbars */
        ::-webkit-scrollbar {
            width: 6px;
            height: 6px;
        }
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.12);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.25);
        }

        @media (max-width: 768px) {
            .sidebar {
                position: absolute;
                top: 0;
                bottom: 0;
                left: 0;
                box-shadow: 10px 0 30px rgba(0,0,0,0.5);
            }
            .suggestions-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>

    <!-- ================= SIDEBAR ================= -->
    <aside class="sidebar" id="sidebar">
        <div class="sidebar-header">
            <a href="/" class="sidebar-brand">
                <div class="brand-logo-icon">
                    <i data-lucide="sparkles" style="width:18px; height:18px;"></i>
                </div>
                <div>
                    <div class="brand-title">S.O.N.A.R AI</div>
                    <div class="brand-tag">Social Net Analyst</div>
                </div>
            </a>
            <button class="sidebar-collapse-btn" id="btn-collapse-sidebar" title="Tutup Sidebar">
                <i data-lucide="panel-left-close" style="width:18px; height:18px;"></i>
            </button>
        </div>

        <div class="new-chat-wrapper">
            <button class="btn-new-chat" onclick="startNewChat()">
                <i data-lucide="plus" style="width:18px; height:18px;"></i>
                <span>Obrolan Baru</span>
            </button>
        </div>

        <div class="history-section" id="history-list">
            <div class="history-label">Riwayat Analisis</div>
            <!-- Session Items Injected dynamically -->
        </div>

        <div class="sidebar-footer">
            <div class="status-pill">
                <span class="status-indicator">
                    <span class="status-dot" id="ollama-dot"></span>
                    <span id="ollama-text" style="color:var(--text-secondary);">Ollama Backend</span>
                </span>
                <span id="sidebar-model-badge" style="font-size:11px; color:var(--text-muted); font-weight:600;">""" + OLLAMA_MODEL + """</span>
            </div>
            <a href="/docs" target="_blank" class="footer-link-btn">
                <i data-lucide="book-open" style="width:15px; height:15px;"></i>
                <span>Dokumentasi API (Swagger)</span>
            </a>
            <a href="/data-operasional" class="footer-link-btn">
                <i data-lucide="database" style="width:15px; height:15px;"></i>
                <span>Data Operasional</span>
            </a>
            <a href="/upload" class="footer-link-btn">
                <i data-lucide="file-up" style="width:15px; height:15px;"></i>
                <span>Upload Dokumen</span>
            </a>
        </div>
    </aside>

    <!-- ================= MAIN CHAT CANVAS ================= -->
    <main class="main-canvas" id="main-canvas">
        <!-- Canvas Top Header -->
        <header class="canvas-header">
            <div class="header-left">
                <button class="header-btn" id="btn-expand-sidebar" title="Buka Sidebar" style="display:none;">
                    <i data-lucide="panel-left-open" style="width:19px; height:19px;"></i>
                </button>
                <div class="model-select-wrapper" title="Ganti Model AI">
                    <i data-lucide="bot" class="model-select-icon"></i>
                    <select id="model-selector" class="model-select-dropdown" onchange="onModelChange(this.value)">
                        <option value="llama3.2:3b">Meta Llama 3.2 (3B)</option>
                        <option value="qwen2.5:3b">Qwen 2.5 (3B)</option>
                    </select>
                    <i data-lucide="chevron-down" class="model-select-arrow"></i>
                </div>
            </div>

            <div style="display:flex; align-items:center; gap:8px;">
                <button class="header-btn" onclick="startNewChat()" title="Obrolan Baru (Ctrl + Shift + O)">
                    <i data-lucide="square-pen" style="width:18px; height:18px;"></i>
                </button>
            </div>
        </header>

        <!-- Scrollable Chat View -->
        <div class="chat-scroll-area" id="chat-scroll-area">
            <div class="chat-content-container" id="chat-content-container">
                
                <!-- Zero State / Empty Banner -->
                <div class="zero-state" id="zero-state">
                    <div class="zero-icon-glow">
                        <i data-lucide="compass" style="width:32px; height:32px;"></i>
                    </div>
                    <h1 class="zero-title">Mau analisis isu media sosial apa hari ini?</h1>
                    <p class="zero-subtitle">
                        Investigasi sentimen publik, akar masalah keluhan pelanggan, dan rekomendasi respons mitigasi krisis komunikasi secara instan.
                    </p>

                    <div class="suggestions-grid">
                        <div class="prompt-card" onclick="sendSuggestion('Apa akar penyebab utama lonjakan keluhan transaksi QRIS yang timeout dan gagal belakangan ini?')">
                            <div class="prompt-card-icon">≡ƒÆ│</div>
                            <div class="prompt-card-title">Isu Transaksi QRIS Gagal</div>
                            <div class="prompt-card-desc">Analisis faktor pemicu kegagalan payment gateway dan sentimen saldo terpotong.</div>
                        </div>

                        <div class="prompt-card" onclick="sendSuggestion('Bagaimana respon netizen terhadap update aplikasi v2.4 dan keluhan performa lag atau force close?')">
                            <div class="prompt-card-icon">≡ƒô▒</div>
                            <div class="prompt-card-title">Respon Update App v2.4</div>
                            <div class="prompt-card-desc">Review keluhan bug, crash, dan perubahan UX pasca pembaruan versi.</div>
                        </div>

                        <div class="prompt-card" onclick="sendSuggestion('Mengapa netizen banyak mengeluhkan respon Customer Service yang lambat dan jawaban bot yang berulang?')">
                            <div class="prompt-card-icon">≡ƒÄº</div>
                            <div class="prompt-card-title">Analisis Komplain CS</div>
                            <div class="prompt-card-desc">Kajian waktu respon layanan pelanggan dan sentimen penanganan tiket kendala.</div>
                        </div>

                        <div class="prompt-card" onclick="sendSuggestion('Berikan rekomendasi rencana holding statement dan strategi mitigasi krisis komunikasi untuk meredakan komplain massal.')">
                            <div class="prompt-card-icon">≡ƒ¢í∩╕Å</div>
                            <div class="prompt-card-title">Mitigasi Krisis Komunikasi</div>
                            <div class="prompt-card-desc">Rekomendasi pernyataan resmi dan mitigasi taktis lintas tim teknis & PR.</div>
                        </div>
                    </div>
                </div>

                <!-- Chat Messages Feed -->
                <div id="messages-feed" style="display:none; flex-direction:column; gap:24px;"></div>

            </div>
        </div>

        <!-- ================= SMART FLOATING INPUT BAR ================= -->
        <div class="input-dock">
            <div class="input-dock-inner">
                <div class="input-pill-container">
                    <button class="input-action-btn" title="Upload Dokumen / Dataset CSV" onclick="window.location.href='/upload'">
                        <i data-lucide="paperclip" style="width:18px; height:18px;"></i>
                    </button>
                    
                    <textarea 
                        id="chat-input" 
                        class="chat-textarea" 
                        placeholder="Ketik pertanyaan investigasi media sosial di sini... (Shift + Enter untuk baris baru)" 
                        rows="1"
                    ></textarea>

                    <button id="btn-send" class="btn-send-dock" title="Kirim Pesan (Enter)" onclick="handleSendClick()">
                        <i data-lucide="arrow-up" style="width:19px; height:19px;" id="send-icon"></i>
                    </button>
                </div>
                <div class="dock-disclaimer">
                    S.O.N.A.R dapat membuat kesalahan. Verifikasi data kritis media sosial Anda. Tekan <b>Ctrl+K</b> untuk fokus input.
                </div>
            </div>
        </div>
    </main>

    <!-- ================= JAVASCRIPT LOGIC ================= -->
    <script>
        // DOM Elements
        const sidebar = document.getElementById('sidebar');
        const btnCollapseSidebar = document.getElementById('btn-collapse-sidebar');
        const btnExpandSidebar = document.getElementById('btn-expand-sidebar');
        const chatInput = document.getElementById('chat-input');
        const btnSend = document.getElementById('btn-send');
        const sendIcon = document.getElementById('send-icon');
        const chatScrollArea = document.getElementById('chat-scroll-area');
        const zeroState = document.getElementById('zero-state');
        const messagesFeed = document.getElementById('messages-feed');
        const historyList = document.getElementById('history-list');

        // State Management
        let isStreaming = false;
        let currentAbortController = null;
        let activeSessionId = null;
        let sessions = [];
        let currentSelectedModel = localStorage.getItem('sonar_selected_model') || '""" + OLLAMA_MODEL + """';

        function onModelChange(newModel) {
            currentSelectedModel = newModel;
            localStorage.setItem('sonar_selected_model', newModel);
            updateModelBadges();
        }

        function updateModelBadges() {
            const selector = document.getElementById('model-selector');
            if (selector && selector.value !== currentSelectedModel) {
                selector.value = currentSelectedModel;
            }
            const sidebarBadge = document.getElementById('sidebar-model-badge');
            if (sidebarBadge) {
                sidebarBadge.textContent = currentSelectedModel;
            }
        }

        // Configure Marked with Highlight.js
        marked.setOptions({
            breaks: true,
            gfm: true,
            highlight: function(code, lang) {
                if (lang && hljs.getLanguage(lang)) {
                    return hljs.highlight(code, { language: lang }).value;
                }
                return hljs.highlightAuto(code).value;
            }
        });

        // Initialize Lucide Icons
        function refreshIcons() {
            if (window.lucide) {
                window.lucide.createIcons();
            }
        }

        // ================= SESSION & LOCALSTORAGE =================
        function loadSessionsFromStorage() {
            try {
                const stored = localStorage.getItem('sonar_sessions');
                sessions = stored ? JSON.parse(stored) : [];
            } catch (e) {
                sessions = [];
            }
        }

        function saveSessionsToStorage() {
            try {
                localStorage.setItem('sonar_sessions', JSON.stringify(sessions));
            } catch (e) {}
        }

        function getActiveSession() {
            return sessions.find(s => s.id === activeSessionId);
        }

        function renderSessionsList() {
            // Keep header label
            historyList.innerHTML = '<div class="history-label">Riwayat Analisis</div>';
            
            if (sessions.length === 0) {
                const emptyMsg = document.createElement('div');
                emptyMsg.style.cssText = 'font-size:12px; color:var(--text-muted); padding:10px; font-style:italic;';
                emptyMsg.textContent = 'Belum ada riwayat obrolan.';
                historyList.appendChild(emptyMsg);
                return;
            }

            sessions.forEach(sess => {
                const item = document.createElement('div');
                item.className = `history-item ${sess.id === activeSessionId ? 'active' : ''}`;
                item.onclick = (e) => {
                    if (e.target.closest('.history-btn')) return;
                    switchSession(sess.id);
                };

                const titleBox = document.createElement('div');
                titleBox.className = 'history-title';
                titleBox.innerHTML = `<i data-lucide="message-square" style="width:14px; height:14px; flex-shrink:0;"></i> <span>${escapeHtml(sess.title)}</span>`;

                const actionsBox = document.createElement('div');
                actionsBox.className = 'history-actions';

                const deleteBtn = document.createElement('button');
                deleteBtn.className = 'history-btn';
                deleteBtn.title = 'Hapus Obrolan';
                deleteBtn.innerHTML = '<i data-lucide="trash-2" style="width:13px; height:13px;"></i>';
                deleteBtn.onclick = (e) => {
                    e.stopPropagation();
                    deleteSession(sess.id);
                };

                actionsBox.appendChild(deleteBtn);
                item.appendChild(titleBox);
                item.appendChild(actionsBox);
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
            if (confirm('Hapus sesi obrolan ini?')) {
                sessions = sessions.filter(s => s.id !== sessionId);
                saveSessionsToStorage();
                if (activeSessionId === sessionId) {
                    activeSessionId = sessions.length > 0 ? sessions[0].id : null;
                }
                renderSessionsList();
                renderActiveSessionMessages();
            }
        }

        function startNewChat() {
            if (isStreaming && currentAbortController) {
                currentAbortController.abort();
            }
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

                current.messages.forEach(msg => {
                    renderMessageBubble(msg.role, msg.content, false);
                });
                chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
            }
            refreshIcons();
        }

        // ================= AUTO RESIZE TEXTAREA =================
        function autoResizeTextarea() {
            chatInput.style.height = 'auto';
            chatInput.style.height = Math.min(chatInput.scrollHeight, 200) + 'px';
            btnSend.disabled = !chatInput.value.trim() && !isStreaming;
        }

        chatInput.addEventListener('input', autoResizeTextarea);

        // Keyboard Shortcuts
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (!btnSend.disabled) {
                    handleSendClick();
                }
            }
        });

        window.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
                e.preventDefault();
                chatInput.focus();
            }
        });

        // Sidebar Toggle
        btnCollapseSidebar.addEventListener('click', () => {
            sidebar.classList.add('collapsed');
            btnExpandSidebar.style.display = 'flex';
        });

        btnExpandSidebar.addEventListener('click', () => {
            sidebar.classList.remove('collapsed');
            btnExpandSidebar.style.display = 'none';
        });

        // ================= MESSAGE RENDERING =================
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        function renderMessageBubble(role, content, isStreamingBubble = false) {
            const turnRow = document.createElement('div');
            turnRow.className = `turn-row ${role}`;

            const avatarBox = document.createElement('div');
            avatarBox.className = 'avatar-box';

            if (role === 'assistant') {
                avatarBox.innerHTML = '<i data-lucide="sparkles" style="width:16px; height:16px;"></i>';
            } else {
                avatarBox.innerHTML = '<i data-lucide="user" style="width:16px; height:16px;"></i>';
            }

            const messageBody = document.createElement('div');
            messageBody.className = 'message-body';

            if (role === 'user') {
                const bubble = document.createElement('div');
                bubble.className = 'user-text-bubble';
                bubble.textContent = content;
                messageBody.appendChild(bubble);
            } else {
                const assistantContent = document.createElement('div');
                assistantContent.className = 'assistant-content';
                assistantContent.innerHTML = formatMarkdownWithCodeCopy(content);
                messageBody.appendChild(assistantContent);

                if (!isStreamingBubble) {
                    const actionBar = createMessageActionBar(content, assistantContent);
                    messageBody.appendChild(actionBar);
                }
            }

            turnRow.appendChild(avatarBox);
            turnRow.appendChild(messageBody);
            messagesFeed.appendChild(turnRow);
            refreshIcons();
            return { turnRow, messageBody };
        }

        function formatMarkdownWithCodeCopy(rawText) {
            if (!rawText) return '';
            let html = marked.parse(rawText);

            // Wrap <pre><code> into .code-container with copy button
            const temp = document.createElement('div');
            temp.innerHTML = html;

            temp.querySelectorAll('pre').forEach(pre => {
                const codeEl = pre.querySelector('code');
                const langClass = codeEl ? Array.from(codeEl.classList).find(c => c.startsWith('language-')) : null;
                const langName = langClass ? langClass.replace('language-', '') : 'CODE';

                const container = document.createElement('div');
                container.className = 'code-container';

                const header = document.createElement('div');
                header.className = 'code-header';
                header.innerHTML = `<span>${langName}</span><button class="copy-code-btn" onclick="copyCodeSnippet(this)"><i data-lucide="copy" style="width:13px; height:13px;"></i> Salin Kode</button>`;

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
                const originalHtml = button.innerHTML;
                button.innerHTML = '<i data-lucide="check" style="width:13px; height:13px; color:#34d399;"></i> Tersalin!';
                refreshIcons();
                setTimeout(() => {
                    button.innerHTML = originalHtml;
                    refreshIcons();
                }, 2000);
            });
        };

        function createMessageActionBar(text, contentElement) {
            const bar = document.createElement('div');
            bar.className = 'message-action-bar';

            // Copy button
            const btnCopy = document.createElement('button');
            btnCopy.className = 'action-chip-btn';
            btnCopy.innerHTML = '<i data-lucide="copy" style="width:14px; height:14px;"></i> <span>Salin</span>';
            btnCopy.onclick = () => {
                navigator.clipboard.writeText(text).then(() => {
                    btnCopy.innerHTML = '<i data-lucide="check" style="width:14px; height:14px; color:#34d399;"></i> <span>Tersalin!</span>';
                    refreshIcons();
                    setTimeout(() => {
                        btnCopy.innerHTML = '<i data-lucide="copy" style="width:14px; height:14px;"></i> <span>Salin</span>';
                        refreshIcons();
                    }, 2000);
                });
            };

            // Regenerate button
            const btnRegen = document.createElement('button');
            btnRegen.className = 'action-chip-btn';
            btnRegen.innerHTML = '<i data-lucide="rotate-ccw" style="width:14px; height:14px;"></i> <span>Buat Ulang</span>';
            btnRegen.onclick = () => {
                const current = getActiveSession();
                if (current && current.messages.length >= 2) {
                    const lastUserMsg = [...current.messages].reverse().find(m => m.role === 'user');
                    if (lastUserMsg) {
                        chatInput.value = lastUserMsg.content;
                        handleSendClick();
                    }
                }
            };

            // Thumbs Up / Down
            const btnUp = document.createElement('button');
            btnUp.className = 'action-chip-btn';
            btnUp.innerHTML = '<i data-lucide="thumbs-up" style="width:14px; height:14px;"></i>';
            btnUp.onclick = () => {
                btnUp.classList.toggle('active');
                btnDown.classList.remove('active');
            };

            const btnDown = document.createElement('button');
            btnDown.className = 'action-chip-btn';
            btnDown.innerHTML = '<i data-lucide="thumbs-down" style="width:14px; height:14px;"></i>';
            btnDown.onclick = () => {
                btnDown.classList.toggle('active');
                btnUp.classList.remove('active');
            };

            bar.appendChild(btnCopy);
            bar.appendChild(btnRegen);
            bar.appendChild(btnUp);
            bar.appendChild(btnDown);
            return bar;
        }

        // ================= SENDING & STREAMING =================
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
                btnSend.title = 'Stop Generating (Γûá)';
                btnSend.innerHTML = '<i data-lucide="square" style="width:16px; height:16px;"></i>';
            } else {
                btnSend.classList.remove('is-streaming');
                btnSend.title = 'Kirim Pesan (Enter)';
                btnSend.innerHTML = '<i data-lucide="arrow-up" style="width:19px; height:19px;"></i>';
                autoResizeTextarea();
            }
            refreshIcons();
        }

        async function handleSendClick() {
            if (isStreaming) {
                // User wants to STOP generating
                if (currentAbortController) {
                    currentAbortController.abort();
                }
                setStreamingState(false);
                return;
            }

            const query = chatInput.value.trim();
            if (!query) return;

            // Ensure Session exists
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

            // Append User Message to Session State
            current.messages.push({ role: 'user', content: query });
            saveSessionsToStorage();

            // Clear Input
            chatInput.value = '';
            autoResizeTextarea();

            // Switch to Chat View
            zeroState.style.display = 'none';
            messagesFeed.style.display = 'flex';

            // Render User Bubble
            renderMessageBubble('user', query);
            chatScrollArea.scrollTop = chatScrollArea.scrollHeight;

            // Create Placeholder for Assistant with Shimmer Indicator
            const turnRow = document.createElement('div');
            turnRow.className = 'turn-row assistant';

            const avatarBox = document.createElement('div');
            avatarBox.className = 'avatar-box';
            avatarBox.innerHTML = '<i data-lucide="sparkles" style="width:16px; height:16px;"></i>';

            const messageBody = document.createElement('div');
            messageBody.className = 'message-body';

            const thinkingBadge = document.createElement('div');
            thinkingBadge.className = 'thinking-indicator';
            thinkingBadge.innerHTML = `
                <div class="dot-flashing"><span></span><span></span><span></span></div>
                <span>S.O.N.A.R (${currentSelectedModel}) sedang memproses konteks...</span>
            `;
            messageBody.appendChild(thinkingBadge);

            const assistantContent = document.createElement('div');
            assistantContent.className = 'assistant-content';
            assistantContent.style.display = 'none';
            messageBody.appendChild(assistantContent);

            turnRow.appendChild(avatarBox);
            turnRow.appendChild(messageBody);
            messagesFeed.appendChild(turnRow);
            refreshIcons();
            chatScrollArea.scrollTop = chatScrollArea.scrollHeight;

            // Prepare SSE Stream
            setStreamingState(true);
            currentAbortController = new AbortController();
            let accumulatedText = '';

            try {
                // Prepare conversation history (exclude system)
                const historyPayload = current.messages.slice(0, -1).map(m => ({
                    role: m.role,
                    content: m.content
                }));

                const response = await fetch('/api/chat/stream', {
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

                if (!response.ok) {
                    throw new Error(`Server status ${response.status}`);
                }

                // Remove thinking indicator upon first stream
                thinkingBadge.remove();
                assistantContent.style.display = 'block';

                const reader = response.body.getReader();
                const decoder = new TextDecoder('utf-8');

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunkStr = decoder.decode(value);
                    const lines = chunkStr.split('\\n');
                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const dataJson = line.substring(6).trim();
                            if (!dataJson) continue;
                            try {
                                const parsed = JSON.parse(dataJson);
                                if (parsed.content) {
                                    accumulatedText += parsed.content;
                                    assistantContent.innerHTML = formatMarkdownWithCodeCopy(accumulatedText);
                                    chatScrollArea.scrollTop = chatScrollArea.scrollHeight;
                                }
                            } catch (err) {}
                        }
                    }
                }

                // Streaming finished cleanly
                current.messages.push({ role: 'assistant', content: accumulatedText });
                saveSessionsToStorage();

                // Append Action Bar
                const actionBar = createMessageActionBar(accumulatedText, assistantContent);
                messageBody.appendChild(actionBar);
                refreshIcons();

            } catch (err) {
                if (err.name === 'AbortError') {
                    // Stopped by user
                    thinkingBadge.remove();
                    assistantContent.style.display = 'block';
                    if (accumulatedText) {
                        current.messages.push({ role: 'assistant', content: accumulatedText + '\\n\\n*(Respons dihentikan oleh pengguna)*' });
                        assistantContent.innerHTML = formatMarkdownWithCodeCopy(accumulatedText + '\\n\\n*(Respons dihentikan oleh pengguna)*');
                        saveSessionsToStorage();
                        const actionBar = createMessageActionBar(accumulatedText, assistantContent);
                        messageBody.appendChild(actionBar);
                        refreshIcons();
                    }
                } else {
                    thinkingBadge.remove();
                    assistantContent.style.display = 'block';
                    assistantContent.innerHTML = `<span style="color:#f87171;">ΓÜá∩╕Å Gagal mendapatkan jawaban: ${err.message}. Pastikan backend FastAPI & Ollama aktif.</span>`;
                }
            } finally {
                setStreamingState(false);
                chatInput.focus();
            }
        }

        // ================= HEALTH CHECK =================
        async function checkBackendHealth() {
            const dot = document.getElementById('ollama-dot');
            const text = document.getElementById('ollama-text');
            const selector = document.getElementById('model-selector');
            try {
                const res = await fetch('/health');
                const data = await res.json();
                if (data.ollama_status === 'connected') {
                    dot.className = 'status-dot online';
                    text.textContent = 'Ollama Terhubung';

                    // Populate model options from backend if available
                    if (data.chat_models && data.chat_models.length > 0) {
                        const currentVal = currentSelectedModel;
                        selector.innerHTML = '';
                        data.chat_models.forEach(m => {
                            const opt = document.createElement('option');
                            opt.value = m;
                            let label = m;
                            if (m.includes('llama3.2')) label = 'Meta Llama 3.2 (3B)';
                            else if (m.includes('qwen2.5')) label = 'Qwen 2.5 (3B)';
                            opt.textContent = label;
                            selector.appendChild(opt);
                        });
                        if (data.chat_models.includes(currentVal)) {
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

        // Initialize App
        loadSessionsFromStorage();
        if (sessions.length > 0) {
            activeSessionId = sessions[0].id;
        }
        renderSessionsList();
        renderActiveSessionMessages();
        checkBackendHealth();
        autoResizeTextarea();
        refreshIcons();
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)
