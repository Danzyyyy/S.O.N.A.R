"""
Ingestion module for knowledge-base documents (PDF, MD, TXT).
Complies with Pertemuan 6 (Modules 10 and 12).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

from pypdf import PdfReader

from app.embeddings import embed_text
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def extract_text(file_path: str) -> str:
    """
    Ekstraksi teks mentah dari file PDF, Markdown, atau teks biasa.
    Untuk PDF, mengiterasi reader.pages dan menggabungkan teks.
    """
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def ingest_knowledge_base(
    kb_path: Optional[str] = None,
    vector_store: Optional[VectorStore] = None,
    base_url: Optional[str] = None,
    embed_model: str = "nomic-embed-text",
    index_name: str = "knowledge-base",
    file_path: Optional[str] = None,
    errors: Optional[list] = None,
) -> int:
    """
    Membaca dokumen dari folder knowledge-base (atau satu file jika file_path diberikan),
    membuat embedding vektor 768 dimensi via Ollama, dan mengindeksnya ke dalam OpenSearch.
    """
    ollama_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    valid_extensions = (".md", ".txt", ".pdf")

    target_files: list[str] = []
    if file_path is not None:
        if not os.path.isfile(file_path):
            logger.warning(f"File knowledge base tidak ditemukan: {file_path}")
            return 0
        if not file_path.lower().endswith(valid_extensions):
            logger.warning(f"Ekstensi file tidak didukung untuk knowledge base: {file_path}")
            return 0
        target_files.append(file_path)
    else:
        target_dir = kb_path or os.getenv("KNOWLEDGE_BASE_PATH", "./knowledge-base")
        if not os.path.exists(target_dir):
            logger.warning(f"Direktori knowledge base tidak ditemukan: {target_dir}")
            return 0
        for root, _, files in os.walk(target_dir):
            for filename in sorted(files):
                if filename.lower().endswith(valid_extensions):
                    target_files.append(os.path.join(root, filename))

    vs = vector_store or VectorStore(index_name=index_name)
    logger.info(f"Memastikan index '{index_name}' siap pada vector store...")
    vs.ensure_index(index_name=index_name)

    from app.chunking import split_markdown_sections, chunk_to_metadata

    ingested_count = 0

    for current_file_path in target_files:
        filename = os.path.basename(current_file_path)
        doc_id = os.path.splitext(filename)[0]

        try:
            logger.info(f"Mengekstrak teks dari: {filename}")
            content = extract_text(current_file_path).strip()
            if not content:
                logger.warning(f"File {filename} kosong, dilewati.")
                if errors is not None:
                    errors.append({"file": filename, "reason": "Isi file kosong setelah ekstraksi teks"})
                continue

            chunks = split_markdown_sections(content, filename)
            if not chunks:
                # Fallback untuk file .txt/.pdf atau .md tanpa heading ## / ###
                wrapped = f"## {doc_id}\n\n## Isi Dokumen\n\n{content}"
                chunks = split_markdown_sections(wrapped, filename)

            logger.info(f"Membuat {len(chunks)} chunk dari {filename}...")
            for chunk in chunks:
                try:
                    logger.info(f"Membuat embedding chunk {chunk.chunk_id} via Ollama ({embed_model})...")
                    embedding = embed_text(chunk.text, base_url=ollama_url, model=embed_model)

                    logger.info(f"Mengindeks chunk '{chunk.chunk_id}' ke OpenSearch...")
                    vs.index_document(
                        index_name=index_name,
                        doc_id=chunk.chunk_id,
                        text=chunk.text,
                        embedding=embedding,
                        metadata=chunk_to_metadata(chunk, filename, current_file_path),
                    )
                    ingested_count += 1
                except Exception as chunk_err:
                    logger.error(f"Gagal mengindeks chunk {chunk.chunk_id} dari {filename}: {chunk_err}")
                    if errors is not None:
                        errors.append({"chunk_id": chunk.chunk_id, "reason": str(chunk_err)})
            logger.info(f"Berhasil mengindeks {filename} ({len(chunks)} chunk, id={doc_id})")

        except Exception as e:
            logger.error(f"Gagal memproses {filename}: {e}")
            if errors is not None:
                errors.append({"file": filename, "reason": str(e)})

    logger.info(f"Selesai! Total dokumen diindeks: {ingested_count}")
    return ingested_count


if __name__ == "__main__":
    kb_dir = sys.argv[1] if len(sys.argv) > 1 else None
    count = ingest_knowledge_base(kb_path=kb_dir)
    print(f"Total knowledge base documents ingested: {count}")
