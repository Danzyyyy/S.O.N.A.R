"""Tool RAG pertama untuk agent LangGraph S.O.N.A.R (Modul 24).

Tool ini sengaja memakai jalur retrieval terbaik yang sudah terukur di
S.O.N.A.R, bukan default ``retrieve_relevant_context`` yang masih vector
tanpa reranking. Parameter hybrid + rerank + normalisasi query diteruskan
secara eksplisit supaya agent tidak mengalami regresi kualitas diam-diam
terhadap jalur chat lama.

Hasil tool mencakup SOP top-3 dan komentar top-5. SOP adalah aturan resmi;
komentar hanya bukti netizen dan harus dibedakan secara eksplisit oleh model.
"""

from typing import Any, Callable


# Nilai ini dicatat juga di metadata hasil tool supaya verifikasi live bisa
# membuktikan agent benar-benar memakai jalur hybrid + rerank + normalisasi,
# bukan default vector/no-rerank dari retrieve_relevant_context().
RETRIEVAL_SETTINGS = {
    "k_sop": 3,
    "k_comments": 5,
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
            "WAJIB digunakan sebelum menjawab pertanyaan tentang insiden, SOP, "
            "aturan, prosedur, SLA, ambang eskalasi, langkah penanganan, QRIS, "
            "keluhan aplikasi, atau analisis akar masalah sentimen media sosial. "
            "Tool ini mencari SOP resmi dan komentar netizen yang relevan. "
            "JANGAN gunakan untuk sapaan, obrolan umum di luar domain S.O.N.A.R, "
            "atau angka/status data operasional spesifik dari database."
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


def cari_sop_insiden(
    query: str,
    retrieve_context: Callable[..., list[dict]],
    format_context: Callable[[list[dict]], str],
) -> dict:
    """Cari konteks SOP + komentar lewat jalur retrieval final S.O.N.A.R.

    ``retrieve_context`` dan ``format_context`` disuntikkan dari app.main
    untuk menghindari circular import dan memastikan format label [source]
    persis sama dengan grounding M14 di jalur chat lama.
    """
    docs = retrieve_context(
        query,
        k_sop=RETRIEVAL_SETTINGS["k_sop"],
        k_comments=RETRIEVAL_SETTINGS["k_comments"],
        min_score=RETRIEVAL_SETTINGS["min_score"],
        search_method=RETRIEVAL_SETTINGS["search_method"],
        use_reranking=RETRIEVAL_SETTINGS["use_reranking"],
        normalize_query_flag=RETRIEVAL_SETTINGS["normalize_query_flag"],
    )

    sop_docs = [doc for doc in docs if doc.get("kind") == "sop"][:3]
    comment_docs = [doc for doc in docs if doc.get("kind") == "comment"][:5]
    ordered_docs = sop_docs + comment_docs

    if not ordered_docs:
        content = (
            "Tidak ditemukan dokumen SOP atau komentar yang relevan untuk "
            "pertanyaan ini. Jawab dengan jujur bahwa data insiden yang "
            "relevan tidak tersedia; jangan mengarang akar masalah, angka, "
            "atau isi SOP."
        )
    else:
        content = (
            "Hasil pencarian SOP dan komentar media sosial:\n\n"
            + format_context(ordered_docs)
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
        "retrieval": dict(RETRIEVAL_SETTINGS),
    }
