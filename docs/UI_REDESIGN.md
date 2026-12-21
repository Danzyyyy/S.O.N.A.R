# Redesain UI S.O.N.A.R — Tiga Kolom Tema Gelap (16 Desember 2026)

Disetujui user 16 Desember 2026 01.49 WIB ("Gas desain ini, tapi tetap
gelap"). Referensi pola: Dribbble shot 26860058 "RAG AI Knowledge
Interface Dashboard" (layout tiga kolom, drop zone, tabel file dengan
pill status, chat dengan sitasi) dan rag-web-ui (manajemen knowledge
base, daftar dokumen, chat bersitasi). Pola saja yang diambil;
implementasi tetap HTML/CSS/JS inline yang disajikan FastAPI dari
`app/main.py`, tanpa Next.js/React, tanpa build step, tanpa dependensi
frontend baru selain CDN yang sudah dipakai sebelumnya (marked,
highlight.js, lucide, Google Fonts).

## Layout halaman utama (`GET /`)

1. **Sidebar kiri (±232px)** — wordmark S.O.N.A.R, navigasi Workspace
   (Chat aktif, Knowledge Base, Data Operasional, Dokumentasi API,
   OpenSearch Dashboards), riwayat obrolan (localStorage
   `sonar_sessions`, perilaku sama seperti sebelumnya), dan status
   sistem di bawah: Ollama + model terpilih, Gemini (terkonfigurasi
   atau belum, dari `/health`, tanpa menampilkan key), OpenSearch.
2. **Panel tengah Knowledge Base (±392px)** — drop zone putus-putus
   (klik atau seret file), hasil upload tampil inline (nama file,
   index tujuan, jumlah chunk, perubahan total index, baris CSV gagal),
   lalu daftar dokumen terindeks sebagai kartu: ikon file berwarna,
   nama file, badge **SOP Inti** untuk 3 SOP asli, tanggal dan ukuran
   file, pill mint **Terindeks**, jumlah chunk, tombol hapus.
   Footer panel: total chunk SOP dan total komentar terindeks.
   Routing upload sama seperti sebelumnya: `.md/.txt/.pdf` ke index
   `knowledge-base`, `.csv` ke index `social-media-sentiments`,
   maksimal 10 MB (`POST /api/upload` tidak berubah).
3. **Panel chat kanan** — header dengan indikator titik hijau
   **RAG Aktif** / abu **RAG Mati** yang terikat ke toggle RAG yang
   sama (localStorage `sonar_use_rag`, payload `use_rag` ke
   `/api/chat/stream` tidak berubah), pemilih model Ollama/Gemini
   (localStorage `sonar_selected_model`), tombol obrolan baru.
   Pesan user: bubble terang rata kanan. Jawaban asisten: kartu
   berbatas di kiri dengan avatar dan jam. Footer sumber deterministik
   backend (`Sumber: [source: ...]`) diparsing di UI dan ditampilkan
   sebagai kartu sitasi **Sumber Dokumen** di bawah jawaban; label
   `[source: ...]` inline juga dikumpulkan ke kartu yang sama.
   Penolakan deterministik (gerbang relevansi gagal, tanpa LLM)
   dikenali dari awal teks persisnya dan tampil sebagai kartu
   peringatan amber berlabel **Di luar konteks dokumen**.
   Input membulat dengan tombol paperclip (membuka pemilih file
   knowledge base), tombol kirim kotak gelap/terang, dan disclaimer
   Bahasa Indonesia di bawahnya. Streaming token dan logika penahan
   penolakan di backend tidak disentuh.

Halaman `GET /upload` lama tetap ada dan berfungsi (tidak dihapus,
tautan lama tidak putus); panel tengah adalah jalur upload utama
sekarang. `GET /data-operasional` dan `GET /docs` tidak berubah.

## Endpoint baru

- `GET /api/documents` — daftar dokumen knowledge base diagregasi per
  file sumber (`metadata.source`): nama, judul SOP, jumlah chunk,
  `is_core`, status, ukuran dan tanggal file dari folder
  `knowledge-base/` (bila file ada), plus total chunk knowledge base
  dan total dokumen komentar.
- `DELETE /api/documents/{name}` — hapus chunk dokumen itu dari index
  `knowledge-base` dan file-nya dari folder `knowledge-base/`
  (hanya basename di dalam folder itu, anti path traversal).
  Mengembalikan jumlah chunk terhapus, `file_removed`, dan total
  chunk sesudahnya. Dokumen tidak ditemukan: 404.

## Perlindungan SOP inti

Tiga SOP asli ditandai badge **SOP Inti**, tombol hapusnya nonaktif
di UI, dan API menolak penghapusannya dengan 403 Bahasa Indonesia:

- `sop-investigasi-insiden.md`
- `sop-penanganan-insiden-qris.md`
- `sop-penanganan-keluhan-aplikasi.md`

Daftar ini bisa diubah tanpa edit kode lewat env `CORE_SOP_FILES`
(nama file dipisah koma). Dokumen contoh dummy dan dokumen unggahan
lain bisa dihapus dari panel; penghapusan meminta konfirmasi dulu di
UI dan bersifat permanen (chunk + file).

## Yang tidak berubah

Retrieval (hybrid + rerank + normalisasi query), gerbang relevansi
dan ambangnya, system prompt, penolakan deterministik, endpoint chat
dan stream, upload, agent M24, dan skema index. Regresi retrieval
formal harus tetap Precision@3 0,472 / Hit@3 1,000 / MRR 0,958
(`python -m app.run_evaluation --query-norm`).

## Cara revert

Backup `app/main.py` sebelum redesain v1: `D:\PDS\app\main.py.bak-ui-20261216-0220`.
Salin kembali file itu ke `D:\PDS\app\main.py`, lalu restart container
api (`docker compose restart api` dari `D:\PDS`; nama service sesuaikan
`docker compose ps`). Endpoint `/api/documents` ikut hilang bersama
revert; data index dan dokumen tidak terpengaruh.

## Revisi v2 — komponen asli referensi (16 Desember 2026, dini hari)

User menilai v1 kurang ("jujur ini kurang sih buat ui nya. aku mau
ambil component dari referensi yang aku kasih", 02.41 WIB), jadi v2
memporting komponen aslinya, bukan cuma polanya:

- **rag-web-ui** (github.com/rag-web-ui/rag-web-ui, lisensi
  Apache-2.0; frontend Next.js + Tailwind + shadcn/ui, baseColor
  slate, cssVariables). Yang diambil dan diporting ke CSS biasa
  inline (tanpa Next.js/React/build step):
  - Token warna shadcn slate dark dari `src/app/globals.css`
    (`.dark`): `--background`, `--foreground`, `--card`,
    `--primary`, `--secondary`, `--muted`, `--accent`, `--border`,
    `--input`, `--ring`, `--radius: 0.5rem`.
  - `ui/button` (varian default/outline/ghost, h-9/h-10, rounded-md),
    `ui/badge` (rounded-full, px-2.5 py-0.5, text-xs font-semibold),
    `ui/card` (rounded-lg border bg-card shadow-sm), `ui/table`
    (header uppercase, border-b, baris dokumen), `ui/switch`
    (h-6 w-11, thumb h-5 w-5, translate-x-5), `ui/input`/`ui/select`
    (h-10 rounded-md border-input bg-background), `ui/breadcrumb`.
  - `layout/dashboard-layout`: sidebar w-64 bg-card border-r,
    header brand h-16 border-b, nav px-4 py-6, item rounded-lg
    px-4 py-3 text-sm font-medium, item aktif gradien primary/10
    plus titik penanda.
  - `knowledge-base/document-list`: tabel dokumen dengan ikon file
    berwarna per ekstensi dan Badge status (completed/processing/
    failed dipetakan ke Terindeks mint / amber).
  - `knowledge-base/document-upload-steps`: drop zone
    border-2 border-dashed rounded-lg p-8 text-center, keadaan
    drag-aktif border ring + bg accent.
  - `chat/answer` + halaman chat: bubble max-w-[80%] rounded-lg
    px-4 py-2, avatar h-8 w-8 rounded-full, sitasi sebagai chip
    sumber di bawah jawaban, indikator mengetik tiga titik bounce.
- **Dribbble shot 26860058** (adaptasi gelap): layout tiga kolom,
  sidebar workspace dengan label section uppercase kecil, panel
  tengah "Upload Knowledge" dengan breadcrumb Beranda › Knowledge
  Base, tombol "+ Tambah Baru", header tabel NAMA FILE / STATUS /
  CHUNK, baris file sebagai kartu dengan pill status, panel chat
  kanan dengan indikator RAG Aktif, input membulat + tombol kirim
  kotak, disclaimer di bawah input. Font Inter.

Perbaikan cacat v1 dari screenshot user: nama file dokumen sekarang
satu baris ellipsis dengan tooltip judul penuh (tidak lagi patah
tengah kata jadi kolom sempit), panel tengah dilebarkan 392px ->
448px, blok Status Sistem rapi dua kolom (label kiri, nilai kanan
ellipsis, tidak lagi bertabrakan), riwayat obrolan ellipsis dengan
tooltip, sidebar 232px -> 256px (w-64).

Perilaku tidak berubah: localStorage `sonar_use_rag`,
`sonar_selected_model`, `sonar_sessions`; payload `use_rag` + `model`
ke `/api/chat/stream`; streaming; kartu penolakan deterministik;
parsing sitasi `[source: ...]`; endpoint `/api/documents` dan
perlindungan SOP inti; `GET /upload` tetap berfungsi. Diff v2 hanya
mengganti isi `_CHAT_UI_HTML` dan docstring `serve_chatbot_ui`;
bagian main.py sebelum marker UI identik byte-per-byte.

Backup sebelum v2: `D:\PDS\app\main.py.bak-ui2-20261216-0250`
(versi v1). Revert ke v1: salin file itu ke `D:\PDS\app\main.py`
lalu `docker compose restart api` dari `D:\PDS`. Artefak lokal:
`ui_v2.html`, `ui_v2_style.css`, `build_ui_v2.py` di workspace Muse
(`~/workspace/sonar/`), clone referensi di `rag-web-ui-ref/`.
