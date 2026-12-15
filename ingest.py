"""
Root Ingestion Script: Supports OpenSearch (Pertemuan 6 / R3) and ChromaDB.
Indexes both knowledge-base documents (.md, .pdf, .txt) and social media comments (.csv).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, List, Optional, Tuple

import pandas as pd

from app.embeddings import embed_text
from app.ingest import extract_text, ingest_knowledge_base
from app.preprocessing import load_slang_dict, normalize_comment, split_long_comment
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Environment Configurations
OPENSEARCH_BASE_URL = os.getenv("OPENSEARCH_BASE_URL", "http://localhost:9200")
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", 8000))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
COLLECTION_NAME = "social_media_sentiments"
OPENSEARCH_DOCS_INDEX = "knowledge-base"
CSV_PATH = os.getenv("CSV_PATH", "data/social_media_comments.csv")
KNOWLEDGE_BASE_PATH = os.getenv("KNOWLEDGE_BASE_PATH", "knowledge-base")
SLANG_DICT_PATH = os.getenv("SLANG_DICT_PATH", "data/slang_dict.json")
# D-05: komentar lebih panjang dari ini dipecah per kalimat.
COMMENT_CHUNK_MAX_CHARS = int(os.getenv("COMMENT_CHUNK_MAX_CHARS", "600"))
REQUIRED_CSV_COLUMNS = (
    "id",
    "comment",
    "timestamp",
    "platform",
    "username",
    "sentiment",
    "topic",
    "likes",
)


def validate_csv_columns(csv_path: str) -> List[str]:
    """
    Memeriksa apakah header CSV mengandung seluruh kolom wajib.
    Mengembalikan daftar kolom yang hilang (kosong jika lengkap).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File dataset tidak ditemukan di: {csv_path}")
    df_header = pd.read_csv(csv_path, nrows=0)
    present_cols = {str(c).strip() for c in df_header.columns}
    missing = [col for col in REQUIRED_CSV_COLUMNS if col not in present_cols]
    return missing


# =====================================================================
# ChromaDB Backwards-Compatible Utilities
# =====================================================================

def get_embeddings():
    """Menginisialisasi OllamaEmbeddings untuk kompatibilitas Chroma / LangChain."""
    try:
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model=EMBED_MODEL)
    except Exception as e:
        logger.warning(f"langchain_ollama tidak tersedia: {e}")
        return None


def get_chroma_client():
    """Menginisialisasi HttpClient untuk ChromaDB."""
    try:
        import chromadb
        return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    except Exception as e:
        logger.warning(f"chromadb client error: {e}")
        return None


def get_vector_store():
    """Mendapatkan instance Chroma vector store untuk Streamlit / skrip legacy."""
    from langchain_chroma import Chroma
    client = get_chroma_client()
    embeddings = get_embeddings()
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )


def load_documents_from_csv(
    csv_path: str = CSV_PATH,
    failed_rows: Optional[List[dict]] = None,
) -> Tuple[List[Any], List[str]]:
    """Membaca CSV dan mengonversi ke list Document LangChain."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File dataset tidak ditemukan di: {csv_path}")

    from langchain_core.documents import Document

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    documents = []
    ids = []

    for row_idx, row in df.iterrows():
        csv_row_num = int(row_idx) + 2  # Baris 1 adalah header
        raw_id = row.get("id")
        try:
            if pd.isna(row["comment"]) or not str(row["comment"]).strip():
                raise ValueError("Kolom 'comment' kosong")
            if pd.isna(row["id"]):
                raise ValueError("Kolom 'id' kosong")
            if pd.isna(row["likes"]):
                raise ValueError("Kolom 'likes' kosong")

            comment_id = int(row["id"])
            likes_val = int(row["likes"])
            doc_id = str(comment_id)
            content = str(row["comment"])
            metadata = {
                "id": comment_id,
                "timestamp": "" if pd.isna(row["timestamp"]) else str(row["timestamp"]),
                "platform": "" if pd.isna(row["platform"]) else str(row["platform"]),
                "username": "" if pd.isna(row["username"]) else str(row["username"]),
                "sentiment": "" if pd.isna(row["sentiment"]) else str(row["sentiment"]),
                "topic": "" if pd.isna(row["topic"]) else str(row["topic"]),
                "likes": likes_val,
            }
            documents.append(Document(page_content=content, metadata=metadata))
            ids.append(doc_id)
        except Exception as e:
            if failed_rows is not None:
                failed_rows.append(
                    {
                        "row": csv_row_num,
                        "id": None if pd.isna(raw_id) else str(raw_id),
                        "reason": str(e),
                    }
                )
                logger.warning(f"Baris CSV {csv_row_num} (id={raw_id}) gagal diproses: {e}")
                continue
            raise

    return documents, ids


def ingest_data(csv_path: str = CSV_PATH) -> int:
    """Melakukan proses indexing data komentar CSV ke ChromaDB (legacy)."""
    logger.info(f"[Chroma Ingest] Menghubungkan ke ChromaDB di {CHROMA_HOST}:{CHROMA_PORT}...")
    from langchain_chroma import Chroma

    client = get_chroma_client()
    collections = client.list_collections()
    collection_names = [c.name for c in collections]
    if COLLECTION_NAME in collection_names:
        logger.info(f"[Chroma Ingest] Mereset collection '{COLLECTION_NAME}'...")
        client.delete_collection(name=COLLECTION_NAME)

    documents, ids = load_documents_from_csv(csv_path)
    embeddings = get_embeddings()
    vs = Chroma(client=client, collection_name=COLLECTION_NAME, embedding_function=embeddings)
    vs.add_documents(documents=documents, ids=ids)
    logger.info(f"[Chroma Ingest] Sukses indexing {len(documents)} dokumen.")
    return len(documents)


# =====================================================================
# OpenSearch Ingestion Pipeline
# =====================================================================

def ingest_csv_to_opensearch(
    csv_path: str = CSV_PATH,
    index_name: str = "social-media-sentiments",
    base_url: str = OPENSEARCH_BASE_URL,
    ollama_url: str = OLLAMA_BASE_URL,
    doc_id_prefix: Optional[str] = None,
    report: Optional[dict] = None,
) -> int:
    """
    Mengindeks seluruh data komentar CSV ke dalam OpenSearch k-NN vector index.

    D-04: tiap komentar dinormalisasi dulu dengan kamus slang D-03
    (app/preprocessing.py). Yang di-embedding adalah teks hasil
    normalisasi, tapi yang disimpan/ditampilkan tetap teks asli,
    supaya kutipan netizen tidak berubah bunyinya. Teks hasil
    normalisasi disimpan di metadata["normalized_text"] agar mentah
    vs hasil preprocessing bisa dibandingkan baris per baris.

    D-05: komentar yang lebih panjang dari COMMENT_CHUNK_MAX_CHARS
    dipecah per kalimat (app/preprocessing.split_long_comment).
    Dokumen tunggal ber-id "comment-<id>" (atau "<doc_id_prefix>-<id>"),
    komentar yang terpecah ber-id "...--01", "--02", dst., dengan metadata
    chunk_index/chunk_count.
    """
    if not os.path.exists(csv_path):
        logger.warning(f"File CSV tidak ditemukan di: {csv_path}")
        return 0

    failed_rows: List[dict] = []
    documents, _ = load_documents_from_csv(csv_path, failed_rows=failed_rows)
    slang_dict = load_slang_dict(SLANG_DICT_PATH)
    logger.info(f"[OpenSearch] Kamus slang dimuat: {len(slang_dict)} istilah dari {SLANG_DICT_PATH}")
    vs = VectorStore(base_url=base_url, index_name=index_name)
    logger.info(f"[OpenSearch] Memastikan index '{index_name}' siap...")
    vs.ensure_index(index_name=index_name)

    prefix = doc_id_prefix or "comment"
    ingested_chunks = 0
    ingested_docs = 0

    for doc in documents:
        meta = doc.metadata
        comment_id = int(meta["id"])
        original_text = str(doc.page_content)
        base_metadata = {
            "id": comment_id,
            "timestamp": str(meta["timestamp"]),
            "platform": str(meta["platform"]),
            "username": str(meta["username"]),
            "sentiment": str(meta["sentiment"]),
            "topic": str(meta["topic"]),
            "likes": int(meta["likes"]),
            "preprocessed": True,
        }
        chunks = split_long_comment(original_text, max_chars=COMMENT_CHUNK_MAX_CHARS)
        doc_succeeded = False

        for chunk_index, chunk_text in enumerate(chunks):
            normalized = normalize_comment(chunk_text, slang_dict)
            emb_text = normalized if normalized.strip() else chunk_text
            if len(chunks) == 1:
                doc_id = f"{prefix}-{comment_id}"
            else:
                doc_id = f"{prefix}-{comment_id}--{chunk_index + 1:02d}"
            metadata = dict(base_metadata)
            metadata.update(
                {
                    "normalized_text": normalized,
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunks),
                }
            )

            try:
                emb = embed_text(emb_text, base_url=ollama_url, model=EMBED_MODEL)
                vs.index_document(
                    index_name=index_name,
                    doc_id=doc_id,
                    text=chunk_text,
                    embedding=emb,
                    metadata=metadata,
                )
                ingested_chunks += 1
                doc_succeeded = True
            except Exception as e:
                logger.error(f"[OpenSearch] Gagal mengindeks {doc_id}: {e}")
                failed_rows.append(
                    {
                        "id": str(comment_id),
                        "doc_id": doc_id,
                        "reason": str(e),
                    }
                )

        if doc_succeeded:
            ingested_docs += 1

    if report is not None:
        report["documents_ingested"] = ingested_docs
        report["chunks_ingested"] = ingested_chunks
        report["failed_rows"] = failed_rows
        report["doc_id_prefix"] = prefix

    logger.info(
        f"[OpenSearch] Sukses mengindeks {ingested_chunks} chunk ({ingested_docs} komentar) ke index '{index_name}'."
    )
    return ingested_chunks


def main():
    parser = argparse.ArgumentParser(description="Ingest knowledge base and CSV into vector store.")
    parser.add_argument(
        "--target",
        choices=["opensearch", "chroma", "all"],
        default="opensearch",
        help="Target vector database (default: opensearch)",
    )
    parser.add_argument(
        "--kb-dir",
        default=KNOWLEDGE_BASE_PATH,
        help="Direktori knowledge base SOPs",
    )
    parser.add_argument(
        "--csv-file",
        default=CSV_PATH,
        help="File path CSV dataset",
    )
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Hanya ingest CSV, lewati knowledge base (D-06)",
    )
    args = parser.parse_args()

    total_kb = 0
    total_csv = 0

    if args.target in ("opensearch", "all"):
        logger.info("=== Menjalankan Ingestion OpenSearch ===")
        if not args.csv_only:
            try:
                total_kb = ingest_knowledge_base(
                    kb_path=args.kb_dir,
                    base_url=OLLAMA_BASE_URL,
                    embed_model=EMBED_MODEL,
                    index_name=OPENSEARCH_DOCS_INDEX,
                )
            except Exception as e:
                logger.error(f"Error ingestion knowledge base ke OpenSearch: {e}")

        try:
            total_csv = ingest_csv_to_opensearch(
                csv_path=args.csv_file,
                index_name="social-media-sentiments",
                base_url=OPENSEARCH_BASE_URL,
                ollama_url=OLLAMA_BASE_URL,
            )
        except Exception as e:
            logger.error(f"Error ingestion CSV ke OpenSearch: {e}")

    if args.target in ("chroma", "all"):
        logger.info("=== Menjalankan Ingestion ChromaDB ===")
        try:
            ingest_data(args.csv_file)
        except Exception as e:
            logger.error(f"Error ingestion CSV ke Chroma: {e}")

    print(f"\n[Ingest Summary] Target: {args.target}")
    print(f"  Knowledge base documents: {total_kb}")
    print(f"  Social media comments:    {total_csv}")


if __name__ == "__main__":
    main()
