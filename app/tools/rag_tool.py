"""Tool RAG pertama untuk agent LangGraph S.O.N.A.R (Modul 24).

Tool ini sengaja memakai jalur retrieval terbaik yang sudah terukur di
S.O.N.A.R, bukan default ``retrieve_relevant_context`` yang masih vector
tanpa reranking. Parameter hybrid + rerank + normalisasi query diteruskan
secara eksplisit supaya agent tidak mengalami regresi kualitas diam-diam
terhadap jalur chat lama (temuan Bagian 7a materi Modul 24).

Hasil tool melewati gerbang relevansi yang sama dengan jalur chat
(``gate_evaluator`` disuntikkan dari app.main): chunk hanya diteruskan ke
model bila lolos ambang rerank + jangkar leksikal. Bila gerbang gagal
untuk query rumusan model, tool mencoba sekali lagi dengan pertanyaan
asli pengguna (``fallback_query``) sebelum menyerah; bila tetap gagal,
hasil tool menandai ``gate_passed=False`` dan graph menjawab dengan
penolakan deterministik tanpa generation tambahan. Ini menjaga aturan
konteks ketat S.O.N.A.R di jalur agent, bukan cuma di pipeline chat.

Hasil tool mencakup SOP top-2 dan komentar top-3. SOP adalah aturan resmi;
komentar hanya bukti netizen dan harus dibedakan secara eksplisit oleh model.
"""

from typing import Any, Callable


# Nilai ini dicatat juga di metadata hasil tool supaya verifikasi live bisa
# membuktikan agent benar-benar memakai jalur hybrid + rerank + normalisasi,
# bukan default vector/no-rerank dari retrieve_relevant_context().
RETRIEVAL_SETTINGS = {
    "k_sop": 2,
    "k_comments": 3,
    "min_score": 0.60,
    "search_method": "hybrid",
    "use_reranking": True,
    "normalize_query_flag": True,
}

RAG_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "cari_sop_insiden",
        "description": (
            "WAJIB digunakan sebelum menjawab pertanyaan tentang SOP, aturan, "
            "prosedur, SLA, ambang eskalasi, langkah penanganan insiden, "
            "kebijakan QRIS, atau analisis akar masalah dari dokumen/arsip "
            "komentar media sosial. Tool ini mencari SOP resmi dan arsip "
            "komentar netizen yang relevan. JANGAN gunakan untuk sapaan, "
            "obrolan umum di luar domain S.O.N.A.R, atau pertanyaan jumlah/"
            "statistik/status penanganan/daftar terbaru data operasional di "
            "database — untuk data operasional gunakan tool query_data_operasional."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Pertanyaan atau topik insiden yang ingin dicari. "
                        "Pertahankan kata kunci penting dari pertanyaan pengguna, "
                        "termasuk istilah slang bila ada."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}


def _source_summary(doc: dict) -> dict:
    """Ringkasan sumber yang aman dikembalikan sebagai metadata endpoint."""
    metadata = doc.get("metadata") or {}
    kind = doc.get("kind") or "unknown"
    source = metadata.get("source") or doc.get("id") or metadata.get("id")
    summary: dict[str, Any] = {
        "kind": kind,
        "id": doc.get("id") or metadata.get("id"),
        "source": source,
        "score": float(doc.get("score") or 0.0),
    }
    if doc.get("rerank_score") is not None:
        summary["rerank_score"] = float(doc["rerank_score"])
    return summary


def _retrieve_and_gate(
    query: str,
    retrieve_context: Callable[..., list[dict]],
    gate_evaluator: Callable[[str, list[dict]], dict] | None,
    trace,
) -> tuple[list[dict], dict]:
    """Satu kali retrieval hybrid+rerank lalu evaluasi gerbang relevansi."""
    docs = retrieve_context(
        query,
        k_sop=RETRIEVAL_SETTINGS["k_sop"],
        k_comments=RETRIEVAL_SETTINGS["k_comments"],
        min_score=RETRIEVAL_SETTINGS["min_score"],
        search_method=RETRIEVAL_SETTINGS["search_method"],
        use_reranking=RETRIEVAL_SETTINGS["use_reranking"],
        normalize_query_flag=RETRIEVAL_SETTINGS["normalize_query_flag"],
        trace=trace,
    )
    if gate_evaluator is None:
        gate = {
            "gate_passed": bool(docs),
            "reason": "no_gate_evaluator",
            "top_rerank_score": None,
            "selected_docs": docs,
        }
    else:
        gate = gate_evaluator(query, docs)
    return docs, gate


def cari_sop_insiden(
    query: str,
    retrieve_context: Callable[..., list[dict]],
    format_context: Callable[[list[dict]], str],
    gate_evaluator: Callable[[str, list[dict]], dict] | None = None,
    fallback_query: str = "",
    trace=None,
) -> dict:
    """Cari konteks SOP + komentar lewat jalur retrieval final S.O.N.A.R.

    ``retrieve_context``/``format_context``/``gate_evaluator`` disuntikkan
    dari app.main untuk menghindari circular import dan memastikan format
    label [source] serta gerbang relevansi persis sama dengan grounding
    jalur chat. ``trace`` adalah span Langfuse node tool (atau None);
    span rerank per index dicatat di bawahnya oleh retrieve_context.
    """
    queries_tried = [query]
    docs, gate = _retrieve_and_gate(
        query, retrieve_context, gate_evaluator, trace
    )
    retry_used = False
    fallback = (fallback_query or "").strip()
    if (
        not gate.get("gate_passed")
        and fallback
        and fallback.lower() != query.strip().lower()
    ):
        # Query rumusan model bisa saja meleset dari kata kunci SOP.
        # Coba sekali dengan pertanyaan asli pengguna sebelum menolak.
        retry_used = True
        queries_tried.append(fallback)
        retry_docs, retry_gate = _retrieve_and_gate(
            fallback, retrieve_context, gate_evaluator, trace
        )
        if retry_gate.get("gate_passed"):
            docs, gate = retry_docs, retry_gate
        else:
            # Tetap laporkan skor terbaik dari kedua percobaan.
            top = max(
                (
                    float(g["top_rerank_score"])
                    for g in (gate, retry_gate)
                    if g.get("top_rerank_score") is not None
                ),
                default=None,
            )
            gate = {**retry_gate, "top_rerank_score": top}

    gate_passed = bool(gate.get("gate_passed"))
    selected = gate.get("selected_docs") or []
    sop_docs = [doc for doc in selected if doc.get("kind") == "sop"][:2]
    comment_docs = [doc for doc in selected if doc.get("kind") == "comment"][:3]
    ordered_docs = sop_docs + comment_docs

    if not gate_passed or not ordered_docs:
        content = (
            "Tidak ditemukan dokumen SOP atau komentar yang relevan untuk "
            "pertanyaan ini. Jawab dengan jujur bahwa data insiden yang "
            "relevan tidak tersedia; jangan mengarang akar masalah, angka, "
            "atau isi SOP."
        )
        ordered_docs = []
        sop_docs = []
        comment_docs = []
    else:
        # Isi tool dipangkas per dokumen: konteks utuh SOP top-3 +
        # komentar membuat prompt eval model lokal 3B sangat
        # lambat (timeout terukur 21 Des 2026). Potongan awal chunk
        # memuat bagian yang relevan karena chunk sudah hasil rerank.
        trimmed = []
        for doc in ordered_docs:
            limit = 650 if doc.get("kind") == "sop" else 250
            text = str(doc.get("text") or "")
            trimmed.append(
                {**doc, "text": text[:limit] + ("..." if len(text) > limit else "")}
            )
        content = (
            "Hasil pencarian SOP dan komentar media sosial:\n\n"
            + format_context(trimmed)
            + "\n\nGunakan hanya hasil tool ini untuk fakta insiden/SOP. "
            "Sebutkan label [source] untuk fakta penting. Komentar adalah "
            "bukti netizen, bukan SOP resmi; bila SOP dan komentar "
            "bertentangan, utamakan SOP dan sebutkan perbedaannya."
        )

    return {
        "content": content,
        "documents": [_source_summary(doc) for doc in ordered_docs],
        "sop_count": len(sop_docs),
        "comment_count": len(comment_docs),
        "candidate_count": len(docs),
        "retrieval": dict(RETRIEVAL_SETTINGS),
        "gate_passed": gate_passed and bool(ordered_docs),
        "gate_reason": gate.get("reason"),
        "top_rerank_score": gate.get("top_rerank_score"),
        "queries_tried": queries_tried,
        "retry_used": retry_used,
    }
