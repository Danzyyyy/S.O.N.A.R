# Modul 21 — Observability & Tracing Langfuse untuk S.O.N.A.R

Tanggal implementasi: 21 Desember 2026. Mengikuti Modul 21 repo
`Danzyyyy/pds_ai` (`Module-21-Observability-Langfuse`), diadaptasikan
dari contoh NALA ke korpus dan jalur chat S.O.N.A.R yang sebenarnya
(toggle RAG, gerbang relevansi + jangkar leksikal, penolakan
deterministik, provider Ollama/Gemini, UI v2).

## Yang dibangun

1. **Service `langfuse` v2 self-hosted** (`langfuse/langfuse:2`,
   terpasang 2.95.11) + **`langfuse-db`** (`postgres:15-alpine`, volume
   `langfuse_db_data`, healthcheck `pg_isready`). Sengaja v2, bukan
   v3/v4 yang butuh ClickHouse + Redis + S3 dan terlalu berat untuk
   laptop 16 GB. Postgres Langfuse **terpisah** dari `sonar_postgres`
   data operasional Modul 23. UI di `http://localhost:3000`.
   `NEXTAUTH_SECRET`, `SALT`, dan password `langfuse-db` digenerate
   acak ke `D:\PDS\.env` (`LANGFUSE_NEXTAUTH_SECRET`, `LANGFUSE_SALT`,
   `LANGFUSE_DB_PASSWORD`), tidak ditulis di `docker-compose.yml`.
   Limit memori: `langfuse` 1 GiB, `langfuse-db` 256 MiB.
2. **SDK `langfuse>=2.0,<3.0`** di `requirements.txt` (terpasang
   2.60.10). Environment service `api`: `LANGFUSE_ENABLED` (default
   `true`), `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` dari `.env`,
   `LANGFUSE_HOST=http://langfuse:3000` (nama service Docker, bukan
   localhost, karena api memanggil dari dalam jaringan Docker).
3. **Instrumentasi chat** di `app/main.py`, pola modul:
   satu request = satu trace, tahap non-LLM = span, pemanggilan LLM =
   generation, `flush()` di akhir.
   - Trace `sonar_chat` (`POST /api/chat`) dan `sonar_chat_stream`
     (`POST /api/chat/stream`), input pesan user, metadata `use_rag`,
     provider, model, `search_method`, `use_reranking`,
     `normalize_query`, endpoint.
   - Span `retrieval`: query + query ternormalisasi, metode; output
     ringkas (jumlah kandidat SOP/komentar, chunk teratas: sumber,
     skor, skor rerank, cuplikan 120 karakter — bukan dokumen utuh).
   - Span `rerank_sop` / `rerank_comment` di dalam
     `retrieve_relevant_context`, mengukur waktu rerank yang sebenarnya
     per index, dengan jumlah kandidat dan skor rerank teratas.
   - Span `relevance_gate`: ambang `RAG_CONTEXT_MIN_RERANK` /
     `RAG_CONTEXT_HIGH_RERANK`, jumlah chunk relevan, intent komentar,
     skor rerank teratas, keputusan lolos/gagal + alasannya.
   - Generation `llm_generate` / `llm_generate_stream`: model id,
     provider (Ollama/Gemini) di metadata, input messages,
     `temperature` + `max_tokens`, **token usage** (`input`, `output`,
     `total`, `unit: "TOKENS"`), dan output jawaban final (termasuk
     footer sumber / penanda guard tolak-lalu-bocor). Untuk streaming,
     generation dibuat dan ditutup **di dalam generator** sesudah token
     terakhir, `flush()` di `try/finally`, persis pola modul — badan
     endpoint streaming sudah `return` sebelum token terakhir terkirim.
   - Trace `sonar_agent` (`POST /api/agent/chat`, Modul 24): mencatat
     generation `agent_call_model` per panggilan model (lengkap dengan
     token usage), span `agent_tool:cari_sop_insiden`, dan span
     `rerank_*` di bawahnya.
   - **Penolakan deterministik** (gerbang gagal, RAG ON): trace
     tercatat **tanpa generation**, output trace menandai
     `deterministic_refusal: true` dan `generation_called: false`.
     Ini bukti buat dosen bahwa pertanyaan di luar konteks berhenti di
     gerbang dan tidak sampai ke model mana pun, termasuk Gemini.
   - **Kegagalan retrieval/OpenSearch**: bila `embed_text` atau query
     OpenSearch gagal, sistem tetap fail-open (tidak 500), sementara
     span `retrieval` dan trace ditandai `level="ERROR"` beserta daftar
     error-nya agar terlihat di UI Langfuse.
   - **RAG OFF**: trace tetap tercatat, tanpa span retrieval, generation
     dari pengetahuan model. Sapaan murni ditandai `rag_mode: greeting`.
4. **Fail-open mutlak**: key kosong, `LANGFUSE_ENABLED=false`, server
   Langfuse mati, atau SDK error tidak menggagalkan jawaban chat.
   Semua panggilan tracing dibungkus helper `_lf_*` yang menelan error
   tracing (dicatat di log sebagai warning tipe errornya saja).
   Service `api` sengaja **tidak** `depends_on` langfuse, supaya
   observability tidak pernah menghalangi api naik. `GET /health`
   melaporkan `langfuse_enabled`, `langfuse_configured`, dan
   `langfuse_host` — tidak pernah nilai key-nya.
5. **Sumber token usage** (penyempurnaan audit 22 Des 2026):
   - **Ollama** (`/api/chat` non-stream, chunk terakhir `done: true`
     pada `/api/chat` stream, serta `/api/generate`): `prompt_eval_count`
     → `usage.input`, `eval_count` → `usage.output`, dan
     `prompt_eval_count + eval_count` → `usage.total`.
   - **Gemini** (`generateContent`, `streamGenerateContent?alt=sse`,
     serta function calling agent): `usageMetadata.promptTokenCount` →
     `usage.input`, `candidatesTokenCount` → `usage.output`,
     `totalTokenCount` → `usage.total`.
   - Bila provider tidak mengembalikan field usage (mis. koneksi
     terputus di tengah stream), `usage` dibiarkan kosong/`None` dan
     dicatat di log info — **tidak pernah** mengarang angka dari
     perkiraan jumlah karakter.

## Langkah user: buat akun + API key (sekali saja)

Tracing baru benar-benar terkirim sesudah API key project dibuat.
Key dibuat user sendiri dari UI, lalu ditempel ke `.env` — key tidak
pernah dibuatkan/dilihatkan lewat kode atau chat.

1. Buka `http://localhost:3000`, sign up akun lokal (email + password
   bebas, self-hosted, tidak terkirim ke mana pun).
2. Wizard setup: **Create Organization** (nama bebas, mis. `S.O.N.A.R`)
   → **Invite Members** (lewati, klik Next) → **Create Project**
   (mis. `S.O.N.A.R`) → **Setup Tracing**.
3. Di project: **Settings → API Keys → + Create new API key**. Salin
   **Public Key** dan **Secret Key** saat itu juga — Secret Key hanya
   tampil sekali.
4. Tempel ke `D:\PDS\.env` (file sudah masuk `.gitignore`):

   ```
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   ```

5. Restart api supaya env terbaca: `docker compose up -d api` dari
   `D:\PDS`. Cek `http://localhost:8000/health` —
   `langfuse_configured` harus `true`.
6. Kirim satu pertanyaan chat, lalu buka halaman **Traces** di UI
   Langfuse. Trace `sonar_chat_stream` muncul sesudah stream selesai.

Untuk mematikan tracing (mis. data insiden asli): set
`LANGFUSE_ENABLED=false` di `.env`, restart api. Chat tetap jalan.

## Cara membaca trace untuk diagnosis

- Jawaban salah/kosong: buka trace-nya, cek span `retrieval` (chunk
  apa yang ketemu, skornya berapa), span `rerank_*` (urutan sesudah
  rerank), lalu span `relevance_gate` (lolos karena apa, atau ditolak
  karena apa). Kalau chunk benar tidak ada di retrieval, masalahnya di
  index/query; kalau ada tapi gerbang menolak, masalahnya ambang/
  jangkar leksikal; kalau konteks benar tapi jawaban meleset,
  masalahnya di generation (lihat input/output generation).
- Pertanyaan di luar konteks yang tetap dijawab: trace-nya akan
  menunjukkan generation terpanggil padahal seharusnya berhenti di
  gerbang — itu regresi grounding, bukan masalah Langfuse.
- Latensi: durasi tiap span/generation terlihat di UI, jadi tahap
  paling lambat (biasanya rerank CPU atau generation Ollama) langsung
  kelihatan tanpa menebak dari log container.

## Batas jujur

- **Isi trace memuat data percakapan**: pesan user, cuplikan chunk
  teratas, input generation (termasuk konteks SOP yang dikirim ke
  model), dan jawaban. Langfuse self-hosted di laptop sendiri, tetapi
  untuk data insiden asli matikan tracing lewat `LANGFUSE_ENABLED=false`.
- **Overhead**: span/generation/flush menambah kerja per request.
  SDK mem-buffer dan mengirim batch di background; `flush()` eksplisit
  di akhir stream terjadi sesudah token terakhir, jadi user tidak
  merasakan langsung, tetapi koneksi server tertahan sedikit lebih
  lama. Timeout SDK dipasang 5 detik + 1 retry supaya Langfuse mati
  tidak menahan jawaban lama-lama.
- **RAM tambahan terukur** saat verifikasi 21 Des 2026:
  `langfuse_app` ~203 MiB, `langfuse_db` ~42 MiB, di atas stack lama.
- **Keterbatasan yang tersisa:**
  - Kolom *Scores* di Langfuse masih kosong (evaluasi kualitas ada di
    harness Modul 22 dan belum di-push otomatis via `trace.score()`).
  - Bila stream terputus sebelum chunk terakhir dari provider diterima,
    token usage tidak tersedia dari provider sehingga tetap tercatat 0.
  - Endpoint `/api/search` dan `/api/upload` belum terinstrumentasi
    trace Langfuse (fokus pada jalur chat dan agent).

## Hasil verifikasi

Verifikasi live 21 Desember 2026 (sebelum API key dibuat user, jadi
tracing dalam keadaan nonaktif/fail-open):

- Build api classic builder (`DOCKER_BUILDKIT=0`) lewat scheduled task
  interaktif `MuseSonarBuildUp` — sesi SSH/WMI gagal di credential
  helper Docker ("A specified logon session does not exist"), pola yang
  sama seperti `MuseErpBuildUp`/`MuseGitPush`. Build + up exit 0,
  8 container Up (`langfuse_app`, `langfuse_db` healthy, 6 lama).
- `GET http://localhost:3000/api/public/health` → 200
  `{"status":"OK","version":"2.95.11"}`; migrasi Langfuse selesai
  ("All migrations have been successfully applied").
- `GET /health` api → healthy, Ollama + OpenSearch connected,
  `langfuse_enabled: true`, `langfuse_configured: false` (key belum
  dibuat), log api mencatat tracing nonaktif dan chat tetap jalan.
- `GET /`, `/upload`, `/data-operasional`, UI Langfuse → semua 200.
- Chat tanpa key (fail-open, perilaku tidak berubah):
  pertanyaan website RAG ON → penolakan deterministik persis;
  pertanyaan QRIS prioritas tinggi via Gemini RAG ON → jawaban verbatim
  "melebihi 5% dari total volume transaksi per 15 menit" +
  `[source: sop-penanganan-insiden-qris.md]`;
  nasi goreng RAG OFF via Gemini → resep jawaban umum.
- Regresi retrieval hybrid+rerank formal (harness M22, n=12, k=3,
  dijalankan di container api tanpa menulis ulang laporan eval):
  **P@3 0,472 / Hit@3 1,000 / MRR 0,958** — identik dengan angka
  sebelum M21, instrumentasi tidak mengubah retrieval.
- Trace terverifikasi sesudah user membuat akun/organisasi/project +
  API key dan menempelnya ke `.env` (21 Des 2026 13.18 WIB, api
  di-restart, `langfuse_configured: true`, log "Langfuse tracing
  aktif"). Empat trace tes terbaca lewat API publik Langfuse:
  1. QRIS Gemini stream RAG ON → trace `sonar_chat_stream` dengan span
     `retrieval` (8 kandidat: 3 SOP + 5 komentar), `rerank_sop`,
     `rerank_comment`, `relevance_gate` lolos (`sop_relevant`, skor
     rerank teratas 0,996195), generation `llm_generate_stream` model
     `gemini-3.5-flash-lite`; jawaban verbatim 5% + label sumber.
  2. Website RAG ON → trace `sonar_chat` dengan span retrieval +
     rerank + `relevance_gate` gagal (`gate_failed`, skor teratas
     0,003105), **tanpa generation**,
     `deterministic_refusal: true`, `generation_called: false`.
  3. Nasi goreng RAG OFF Gemini → trace tanpa span retrieval, hanya
     generation `gemini-3.5-flash-lite`.
  4. Ibu kota RAG OFF Ollama → trace tanpa span retrieval, hanya
     generation `llama3.2:3b`. Provider/model terbedakan di metadata
     trace dan generation.
- Fail-open saat Langfuse mati: container `langfuse_app` dihentikan,
  chat RAG OFF Gemini tetap menjawab benar dalam 8,7 detik (termasuk
  jeda flush SDK yang gagal), lalu Langfuse dinyalakan lagi dan
  health kembali OK 2.95.11.
