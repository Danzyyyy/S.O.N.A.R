# Model Gemini (Tier Gratis) sebagai Pilihan Generasi

Tanggal: 15 Desember 2026. Konteks: saran dosen PDS boleh memakai model
Gemini gratis atau model gratis lain; laptop user berat menjalankan
llama3.2:3b lokal di CPU (jawaban teramati sampai ±160 detik).

## Cara kerja

- Pemilih model di header UI chat sekarang berisi model Ollama lokal
  (Meta Llama 3.2 3B, Qwen 2.5 3B) **dan** Gemini Flash (gratis).
  Pilihan tersimpan di localStorage (`sonar_selected_model`) dan dikirim
  per request sebagai field `model`.
- Backend (`app/main.py`) menentukan provider dari nama model:
  berawalan `gemini` -> Gemini API; selain itu Ollama lokal.
  **Default tetap Ollama lokal** (`OLLAMA_MODEL=llama3.2:3b`).
- Integrasi Gemini memakai `httpx` yang sudah jadi dependensi, tanpa
  SDK tambahan: `POST /v1beta/models/{model}:generateContent` untuk
  non-stream dan `:streamGenerateContent?alt=sse` untuk streaming UI.
  System prompt dikirim sebagai `systemInstruction`, riwayat sebagai
  `contents` (assistant -> role `model`).
- Yang **tidak** berubah: embedding tetap Ollama `nomic-embed-text`
  lokal (index tidak dibuat ulang), retrieval hybrid + reranking,
  gerbang relevansi + jangkar leksikal, penolakan deterministik tanpa
  LLM saat gerbang gagal (pertanyaan di luar konteks tidak pernah
  sampai ke Gemini), footer sumber deterministik, toggle RAG on/off,
  endpoint agent M24.

## Konfigurasi

Di `D:\PDS\.env` (sudah masuk `.gitignore`, tidak pernah di-commit):

```
GEMINI_API_KEY=<key dari Google AI Studio>
GEMINI_MODEL=gemini-3.5-flash-lite
```

Catatan: `gemini-2.5-flash` sudah tidak tersedia untuk pengguna baru
(API membalas 404 "no longer available to new users" saat diverifikasi
15 Desember 2026); Google menyarankan `gemini-3.5-flash-lite`, dan
model itulah default-nya. Ganti lewat `GEMINI_MODEL` bila perlu.

`docker-compose.yml` meneruskannya ke container `api` lewat interpolasi
`${GEMINI_API_KEY:-}` / `${GEMINI_MODEL:-gemini-3.5-flash-lite}`; nilai key
tidak ditulis di compose, kode, log, atau respons API. Key dikirim ke
Google via header `x-goog-api-key` (bukan query string) supaya tidak
masuk log URL, dan pesan error disanitasi sebelum tampil di UI.
`GET /health` hanya melaporkan `gemini_configured` (true/false) dan
`gemini_model`, tidak pernah nilai key.

Bila key kosong: opsi Gemini tetap tampil, tetapi memilihnya memberi
error jelas Bahasa Indonesia dan menyarankan Ollama; Ollama tetap jalan
normal. Kuota habis (429) atau key invalid (400/403) juga dipetakan ke
pesan Bahasa Indonesia yang menyarankan ganti ke Ollama.

## Batas tier gratis dan privasi

- Tier gratis Google AI Studio punya batas request per menit dan per
  hari yang berubah mengikuti kebijakan Google; saat batas tercapai
  API membalas 429 dan UI menyarankan menunggu atau memakai Ollama.
- Saat Gemini dipilih, pertanyaan pengguna dan konteks dokumen yang
  lolos gerbang relevansi **keluar dari laptop ke server Google**.
  Untuk data dummy/demo ini dapat diterima; untuk data insiden asli
  pertimbangkan privasinya, atau tetap pakai Ollama lokal.
- Arsitektur lokal dari proposal tidak diganti: Ollama tetap default
  dan seluruh pipeline data/retrieval tetap lokal. Gemini hanya
  provider generasi alternatif.

## Verifikasi (15 Desember 2026)

Lihat log verifikasi `gemini_verify` dan laporan sesi: Q05 QRIS verbatim
dengan label sumber lewat Gemini (non-stream dan stream), penolakan
deterministik persis untuk pertanyaan website/presiden dalam mode RAG,
RAG OFF menjawab nasi goreng dan presiden dari pengetahuan Gemini,
Ollama dipilih balik tetap menjawab, regresi retrieval formal tetap
Precision@3 0,472 / Hit Rate@3 1,000 / MRR 0,958.
