import json
import logging
import os
from pathlib import Path
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.embeddings import embed_text
from app.router import route_query
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
# Fase 2a: log rute router harus terlihat di docker logs (root logger
# bawaan uvicorn menahan INFO, jadi pasang handler INFO di sini).
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
# Redam log library (httpx/opensearch) supaya docker logs tetap bisa dibaca.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("opensearch").setLevel(logging.WARNING)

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


class ChatResponse(BaseModel):
    response: str
    model: str
    done: bool = True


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


def _truncate(text: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n... (dipotong, dokumen lengkap ada di knowledge-base)"


def retrieve_relevant_context(
    query: str,
    k_sop: int = RAG_TOP_K_SOP,
    k_comments: int = RAG_TOP_K_COMMENTS,
    min_score: float = RAG_MIN_SCORE,
) -> List[dict]:
    """Mengambil dokumen relevan dari OpenSearch untuk RAG context injection.

    Mencari di dua index sekaligus dengan satu embedding yang sama: SOP di
    ``knowledge-base`` dan komentar netizen di ``social-media-sentiments``.
    Setiap hasil ditandai ``kind`` = "sop" / "comment" dan skor di bawah
    ``min_score`` dibuang. Kalau satu index gagal, index lain tetap dipakai.
    """
    if not query or not query.strip():
        return []
    try:
        query_vec = embed_text(query, base_url=OLLAMA_BASE_URL, model=EMBED_MODEL)
    except Exception as e:
        logger.debug(f"Retrieval context fallback (Ollama tidak dapat diakses): {e}")
        return []
    results: List[dict] = []
    for index_name, k, kind in (
        (OPENSEARCH_INDEX, k_sop, "sop"),
        (OPENSEARCH_SOCIAL_INDEX, k_comments, "comment"),
    ):
        try:
            vs = VectorStore(base_url=OPENSEARCH_BASE_URL, index_name=index_name)
            hits = vs.search(index_name, query_vec, k=k)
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

    # Fase 2a ΓÇö Router: tentukan rute sebelum retrieval (WEB_SEARCH
    # belum didukung, diperlakukan sebagai VECTORSTORE di router.py)
    route_info = {"route": "VECTORSTORE", "topic": "OTHER", "fallback": True}
    if user_query:
        route_info = route_query(user_query, OLLAMA_BASE_URL)
        logger.info("Router: route=%s topic=%s fallback=%s",
                    route_info.get("route"), route_info.get("topic"),
                    route_info.get("fallback"))

    # RAG Retrieval dari OpenSearch (SOP + komentar medsos, dikelompokkan)
    # DIRECT_CHAT melewati retrieval: jawab tanpa konteks SOP/komentar.
    rag_context = ""
    if user_query and route_info.get("route") != "DIRECT_CHAT":
        docs = retrieve_relevant_context(user_query)
        if docs:
            sop_docs = [d for d in docs if d.get("kind") == "sop"]
            comment_docs = [d for d in docs if d.get("kind") == "comment"]
            sections = []
            if sop_docs:
                snippets = []
                for i, d in enumerate(sop_docs, 1):
                    src = d.get("metadata", {}).get("source", f"Dokumen #{i}")
                    snippets.append(
                        f"[{i}. Sumber: {src} | skor {float(d.get('score') or 0):.2f}]\n{d.get('text', '')}"
                    )
                sections.append("SOP pendukung:\n" + "\n\n".join(snippets))
            if comment_docs:
                snippets = []
                for i, d in enumerate(comment_docs, 1):
                    m = d.get("metadata", {}) or {}
                    snippets.append(
                        f"[{i}. {m.get('platform', '?')} | {m.get('sentiment', '?')} | "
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

    system_content = (
        "Anda adalah S.O.N.A.R AI, asisten analis media sosial dan komunikasi publik profesional. "
        "Berikan jawaban yang jelas, solutif, analitis, dan ramah menggunakan bahasa Indonesia yang baik."
    )
    if rag_context:
        system_content += (
            f"\n\nBerikut adalah konteks referensi / SOP pendukung yang relevan:\n{rag_context}\n\n"
            "Gunakan referensi di atas untuk memberikan jawaban yang akurat dan berbasis fakta."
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

    # Fase 2a ΓÇö Router: tentukan rute sebelum retrieval (WEB_SEARCH
    # belum didukung, diperlakukan sebagai VECTORSTORE di router.py)
    route_info = {"route": "VECTORSTORE", "topic": "OTHER", "fallback": True}
    if user_query:
        route_info = route_query(user_query, OLLAMA_BASE_URL)
        logger.info("Router: route=%s topic=%s fallback=%s",
                    route_info.get("route"), route_info.get("topic"),
                    route_info.get("fallback"))

    # RAG Retrieval dari OpenSearch (SOP + komentar medsos, dikelompokkan)
    # DIRECT_CHAT melewati retrieval: jawab tanpa konteks SOP/komentar.
    rag_context = ""
    if user_query and route_info.get("route") != "DIRECT_CHAT":
        docs = retrieve_relevant_context(user_query)
        if docs:
            sop_docs = [d for d in docs if d.get("kind") == "sop"]
            comment_docs = [d for d in docs if d.get("kind") == "comment"]
            sections = []
            if sop_docs:
                snippets = []
                for i, d in enumerate(sop_docs, 1):
                    src = d.get("metadata", {}).get("source", f"Dokumen #{i}")
                    snippets.append(
                        f"[{i}. Sumber: {src} | skor {float(d.get('score') or 0):.2f}]\n{d.get('text', '')}"
                    )
                sections.append("SOP pendukung:\n" + "\n\n".join(snippets))
            if comment_docs:
                snippets = []
                for i, d in enumerate(comment_docs, 1):
                    m = d.get("metadata", {}) or {}
                    snippets.append(
                        f"[{i}. {m.get('platform', '?')} | {m.get('sentiment', '?')} | "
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

    system_content = (
        "Anda adalah S.O.N.A.R AI, asisten analis media sosial dan komunikasi publik profesional. "
        "Berikan jawaban yang jelas, solutif, analitis, dan ramah menggunakan bahasa Indonesia yang baik."
    )
    if rag_context:
        system_content += (
            f"\n\nBerikut adalah konteks referensi / SOP pendukung yang relevan:\n{rag_context}\n\n"
            "Gunakan referensi di atas untuk memberikan jawaban yang akurat dan berbasis fakta."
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



UI_TEMPLATE_PATH = Path(__file__).with_name("ui.html")


@app.get("/", response_class=HTMLResponse, tags=["Web UI"])
async def serve_chatbot_ui():
    """Tampilan web interaktif Chatbot S.O.N.A.R — Modern Documents & AI Dashboard."""
    html_content = UI_TEMPLATE_PATH.read_text(encoding="utf-8").replace("__OLLAMA_MODEL__", OLLAMA_MODEL)
    return HTMLResponse(content=html_content)
