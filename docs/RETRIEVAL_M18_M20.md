# Retrieval M18–M20: BM25, Hybrid RRF, Reranking

S.O.N.A.R — 7 Desember 2026. Modul 18–20 dari repo `Danzyyyy/pds_ai`
diadaptasi ke S.O.N.A.R (topik: SOP investigasi insiden / QRIS / keluhan
aplikasi + komentar YouTube). Contoh keuangan Nala (kredit, klaim, POJK)
tidak dipakai di mana pun.

## Parameter baru

| Parameter | Tempat | Default | Keterangan |
|---|---|---|---|
| `search_method` | `ChatRequest.search_method` (`app/main.py`) | `"hybrid"` | `"vector"` \| `"bm25"` \| `"hybrid"`. Nilai lain → 422. |
| `use_reranking` | `ChatRequest.use_reranking` (`app/main.py`) | `true` | Independen dari `search_method`. |
| `RERANK_ENABLED` | env di `docker-compose.yml` (`app/main.py`) | `"true"` | Kill-switch server. Bila `"false"`, reranking mati total (per-request `use_reranking` diabaikan). |
| `RERANK_MODEL` | env di `docker-compose.yml` | `BAAI/bge-reranker-base` | Model cross-encoder. |

## M18 — BM25 (`VectorStore.search_bm25`)

- `POST /{index}/_search` dengan `{"query": {"match": {"text": query_text}}}`
  pada index `knowledge-base` (field `text` bertipe `text`, sudah ada di
  mapping — **tanpa reindex**).
- BM25 default OpenSearch: k1=1.2, b=0.75, tidak di-tuning.
- Mengembalikan `id` (`_id`), `score`, `text`, `metadata`. `_id` disertakan
  sejak awal karena dibutuhkan fusion M19.
- Cabang BM25 **tidak** memanggil `embed_text()` (tanpa LLM/embedding).
- Analyzer masih default `standard` (bukan Bahasa Indonesia) — diterima
  dulu, jangan reindex hanya untuk analyzer.

## M19 — Hybrid RRF (`VectorStore.search_hybrid`)

- Fusion di **sisi aplikasi (Python)**, bukan query hybrid bawaan OpenSearch.
- `search_hybrid(query_text, query_embedding, top_k=3, candidate_pool=20, rrf_k=60)`:
  BM25 top-20 + k-NN vector top-20, lalu RRF:
  `RRF_score(d) = Σ 1 / (rrf_k + rank + 1)` per daftar, rank 0-based.
- `doc_lookup` menyimpan hit pertama per `_id`; hasil diurut menurun
  berdasarkan skor RRF, dipotong `top_k`; tiap hasil ditambah `rrf_score`.
- **Jangan** menjumlahkan skor mentah BM25 dan k-NN — skalanya berbeda.

## M20 — Reranking (`app/reranker.py`)

- Retrieve-then-rerank: bi-encoder saring → top-20 kandidat → cross-encoder
  urut ulang → top-3 ke LLM. Class `Reranker`, dimuat sekali di level modul.
- `pool_size = 20 if do_rerank else (3 if search_method == "hybrid" else 6)`,
  di mana `do_rerank = request.use_reranking and reranker is not None`.
- Model terpilih: **`BAAI/bge-reranker-base`** (multilingual, termasuk Bahasa
  Indonesia — lebih cocok untuk komentar YouTube Indonesia non-formal
  daripada default materi `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- Dependensi: `--extra-index-url https://download.pytorch.org/whl/cpu`,
  `torch==2.6.0+cpu`, `sentence-transformers==3.2.1`. Jangan pakai torch
  polos (menarik varian CUDA ~8 GB).
- `HF_HOME=/app/.cache/huggingface` + volume `hf_cache` + pre-pull eksplisit
  (`docker compose run --rm --no-deps api python -c "CrossEncoder(...)"`).
  Bila load model gagal, API tetap jalan tanpa reranking (fail-open) dan
  menulis warning ke log.

### Pengukuran terukur (laptop danzyyy-1, 16 GB RAM)

| Ukuran | Nilai |
|---|---|
| Image `pds-api` | 969 MB → **2.1 GB** (+torch CPU + sentence-transformers) |
| RAM `fastapi_app` | 62.57 MiB → **648.9 MiB** (reranker + torch) |
| Latensi rerank 20 kandidat | **~9.3 dtk** (~466 ms/pasang, CPU) |
| Load model (dari cache) | beberapa detik, tidak diukur terpisah |

Catatan: skor rerank mentah bge kecil secara absolut (~0.003–0.005 pada
kandidat uji) — yang dipakai adalah urutannya, bukan nilai absolutnya.

## Hasil evaluasi (harness M22, k=3, n=12, 7 Des 2026)

Perintah: `docker compose exec api python -m app.run_evaluation`
(opsional `--judge` hanya untuk konfigurasi akhir hybrid+rerank).
Laporan JSON: `docs/eval_retrieval.json`.

| Metode | Precision@3 | Hit Rate@3 | MRR | Q02 | Q03 | Q04 |
|---|---|---|---|---|---|---|
| vector (baseline M22) | 0.305 | 0.750 | 0.569 | #6 | #9 | #4 |
| bm25 | 0.389 | 1.000 | 0.958 | #1 | #1 | #1 |
| hybrid | 0.417 | 1.000 | 0.903 | #2 | #3 | #1 |
| hybrid+rerank | 0.416 | 1.000 | 0.958 | #1 | #1 | #1 |
| vector+rerank | 0.416 | 1.000 | 0.958 | #1 | #1 | #1 |

LLM-judge (llama3.2:3b, 1–5, hybrid+rerank saja, 7 Des 2026 19:42 WIB):
faithfulness **4.58**, relevance **4.83**, n=12, 0 gagal dinilai (None).
Per soal: Q01 4/5, Q02–Q07 5/5, Q08 1/3, Q09–Q12 5/5. Bandingkan baseline
vector-only M22: faithfulness 4.50, relevance 4.58. Judge bersifat noisy
(lihat EVALUASI_M22.md) — angka ini bukan "90% benar". Q08 adalah satu
kegagalan nyata: target (`sop-penanganan-insiden-qris--06`) hanya di #2,
konteks #1 berasal dari SOP lain, dan jawaban LLM ragu-ragu lalu menebak
"<30 menit" dari konteks yang salah — judge memberi faithfulness 1.

## Catatan jujur

- **BM25 murni (MRR 0.958) mengikat rerank** pada 12 soal ini, dan
  mengalahkan hybrid tanpa rerank (0.903). Hybrid bukan selalu terbaik —
  pada query sangat leksikal, BM25 murni bisa menang.
- Reranker memperbaiki ketiga soal yang gagal di baseline (Q02/Q03/Q04,
  semua SOP Investigasi) ke peringkat #1, baik dari hybrid maupun dari
  vector murni. Rerank juga menaikkan MRR vector dari 0.569 → 0.958.
- **12 soal terlalu sedikit untuk klaim statistik.** Angka di atas adalah
  sinyal arah, bukan bukti umum. Test set yang lebih besar (termasuk soal
  berbasis komentar insiden) masih dibutuhkan.
- Reranking menambah ~9 dtk per request chat di CPU laptop ini. Untuk
  demo, ini dapat diterima; untuk produksi, pertimbangkan model yang lebih
  kecil atau GPU.
- BuildKit gagal di laptop ini (`error getting credentials`, logon session
  tidak ada) — build image memakai classic builder
  (`DOCKER_BUILDKIT=0 docker build -t pds-api .`).
- Docker Desktop sempat flapping di tengah evaluasi 7 Des 2026 (semua
  container exit 255 serentak, lalu Docker Desktop restart sendiri).
  `run_evaluation.py` kini menulis `eval_retrieval.json` parsial setiap
  selesai satu metode agar hasil tidak hilang bila itu terulang.
