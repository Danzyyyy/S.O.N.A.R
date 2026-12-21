# Grounding M14 — RAG Chain (S.O.N.A.R)

7 Desember 2026. Implementasi Modul 14 pds_ai (RAG Chain v1) yang
diadaptasi ke S.O.N.A.R: switch `use_rag`, tiga prompt grounding,
fallback eksplisit, dan label sumber `[source]` per chunk.

## Motivasi

Tes chat manual saat normalisasi query (7 Des 2026) membuktikan masalah
S.O.N.A.R bukan lagi retrieval: pertanyaan "qris gak bisa bayar,
kenapa?" mengambil 3 chunk SOP QRIS dengan benar (skor chunk teratas
naik 1.606 → 3.172 setelah normalisasi), tapi jawaban LLM 2x tidak
grounding ke SOP — sekali menolak, sekali menjawab generik. Kontrol
dengan `normalize_query=false` menghasilkan jawaban generik yang sama.
Artinya: retrieval sudah benar, prompt-lah yang tidak mengikat LLM ke
konteks. M14 memperbaikinya di sisi prompt.

Motivasi kedua: dataset komentar masih topik UMUM (bukan insiden).
Tanpa grounding yang tegas, LLM mengarang akar masalah dari komentar
umum. Jawaban harus jujur "tidak ada data insiden yang relevan" saat
tidak ada dokumen insiden yang cocok.

## Desain (dari Nala M14, diadaptasi)

- **Switch `use_rag: bool = True`** di `ChatRequest`. Bila `False`,
  `embed_text()`/`search()` dilewati SAMA SEKALI (bukan cuma hasilnya
  diabaikan) — dan `route_query()` juga dilewati, karena rutenya tidak
  relevan bila retrieval mati. Default `True` supaya request lama tetap
  berperilaku sama.
- **Tiga prompt grounding** (konstanta di `app/main.py`):
  - `SYSTEM_PROMPT_RAG` — jawab HANYA dari konteks; tiap fakta harus
    bisa ditelusuri ke sumbernya (nama file SOP / id komentar); bila
    konteks tidak memuat jawaban, jujur bilang tidak ada data insiden
    yang relevan; komentar = bukti netizen, bukan SOP resmi; bila SOP
    dan komentar bertentangan, utamakan SOP.
  - `SYSTEM_PROMPT_NO_CONTEXT` — retrieval kosong atau gagal: jujur
    bilang tidak ada data insiden yang relevan; jangan mengarang akar
    masalah, penyebab, angka, atau isi SOP; boleh menyarankan langkah
    umum yang aman dan netral tanpa mengklaim itu penyebab/solusi.
  - `SYSTEM_PROMPT_RAG_OFF` — user sengaja mematikan RAG: jawab dari
    pengetahuan umum; jangan berpura-pura tahu detail SOP; ingatkan
    bahwa jawaban akan lebih akurat bila RAG dinyalakan.
- **Fallback eksplisit**: `retrieve_relevant_context()` sudah fail-open
  (gagal embed → `[]`; satu index gagal → index lain tetap dipakai).
  M14 menambahkan fallback di level prompt: hasil retrieval kosong →
  `SYSTEM_PROMPT_NO_CONTEXT`, bukan jawaban generik diam-diam dan
  bukan 500.
- **Label sumber `[source]`** per chunk (fungsi `_format_rag_context`,
  dipakai bersama oleh kedua endpoint chat dan harness M22):
  - SOP: `[source: <nama file SOP> | skor <x.xx>]`
  - Komentar: `[source: comment-<id> | <platform> | <sentimen> |
    <topik> | <likes> likes | @<username>]`
- **top_k tetap**: SOP top 3, komentar top 5
  (`RAG_TOP_K_SOP` / `RAG_TOP_K_COMMENTS`), chunk-level — tidak mundur
  ke level-dokumen seperti Nala M14 (`top_k=2` dokumen utuh).
- **Satu sumber kebenaran**: logika grounding dipusatkan di
  `prepare_chat_grounding(payload, user_query, route_info)` di
  `app/main.py`; `chat_endpoint` dan `chat_stream_endpoint` sama-sama
  memanggilnya. Harness M22 (`app/run_evaluation.py`) juga memakai
  `_format_rag_context` + prompt yang sama, supaya skor judge mengukur
  perilaku yang sama dengan yang diterima user.
- **Jalur DIRECT_CHAT tidak berubah**: sapaan/obrolan ringan (keputusan
  router) tetap memakai prompt dasar tanpa retrieval — bukan kegagalan
  retrieval, jadi `NO_CONTEXT` tidak dipakai di sana.

## Temuan di luar scope (dicatat, tidak diubah)

- Endpoint `/api/chat` (non-streaming) masih berdampingan dengan
  `/api/chat/stream` + `/chat/stream`. M08 menuntut penghapusan total
  `/api/chat`, itu di luar scope M14 — cukup dicatat di sini.
- UI chat di `GET /` belum punya toggle `use_rag` (Nala punya checkbox
  di `chat.html`). Switch saat ini API-only. Toggle UI bisa ditambah
  belakangan bila demo butuh.

## Hasil verifikasi live (via `/api/chat`, tiap tes 2x)

Semua tes dijalankan 2x (LLM tidak deterministik). Detail lengkap di
`~/workspace/sonar/m14_report.md` dan log `D:\PDS\m14_verify*.log`.

- **(a) "qris gak bisa bayar, kenapa?" (pertanyaan slang yang gagal
  kemarin):**
  - v1: run 1 menolak jujur ("Tidak ada data insiden yang relevan..."),
    run 2 menjawab dari SOP (timeout, saldo terpotong, kegagalan
    notifikasi merchant) dengan hedge. Tidak ada halusinasi di kedua run.
  - v2: run 1 mengutip komentar umum #767/#1076 yang tidak relevan
    sebagai "kemungkinan" (dengan peringatan bahwa komentar mungkin
    tidak akurat) — lebih berisik dari v1; run 2 menjawab dari SOP
    (Level 1/2/3, timeout, saldo terpotong) dengan penalaran yang
    agak dipaksakan ("mungkin Level 3"). Tidak ada akar masalah yang
    dikarang secara definitif di run mana pun.
- **(b) "kenapa aplikasi kasurcraft error saat upload video?"
  (di luar SOP):**
  - v1: 2/2 menolak jujur dengan kalimat yang sama persis.
  - v2: run 1 menolak jujur; run 2 mengawali dengan jujur lalu
    mengutip komentar @@yowalahh ("Audio nya agak patah") yang tidak
    relevan, dan ditutup dengan "tidak ada informasi yang jelas
    tentang apa penyebab kesalahan tersebut". Jujur soal penyebab,
    tapi berisik.
- **(c) `use_rag=false` pada pertanyaan (a):** 2/2 jawaban dari
  pengetahuan umum (saldo, akun, kartu, teknis), tanpa klaim bersumber
  dari SOP. Switch terbukti melewati retrieval (smoke test:
  `retrieve_relevant_context` dipanggil 0x). Catatan kecil: kedua run
  tidak menyertakan pengingat "mode RAG dimatikan" yang diminta prompt
  RAG_OFF — instruksinya lunak ("bila relevan"), model mengabaikannya.
- **(d) Q05 formal** ("Kapan insiden transaksi QRIS diklasifikasikan
  sebagai insiden prioritas tinggi..."): 2/2 benar, verbatim SOP
  ("melebihi 5% dari total volume transaksi per 15 menit").
- **Smoke test unit:** `use_rag=False` → prompt RAG_OFF dan retrieval
  0x (dibuktikan dengan spy); label `[source]` SOP + `comment-<id>`
  benar; retrieval live QRIS menemukan 3 chunk SOP (top skor 3.172).

## Regression (harness M22)

**Metrik retrieval TIDAK berubah (M14 tidak menyentuh retrieval):**
formal hybrid+rerank P@3 0.472 / Hit@3 1.000 / MRR 0.958; vector
0.305/0.750/0.569; bm25 0.389/1.000/0.958; hybrid 0.417/1.000/0.903.
Angka slang formal_off/on juga identik dengan run query-norm.
File: `docs/eval_retrieval_m14.json`, `docs/eval_query_norm_m14.json`.

**Judge LLM formal (hybrid+rerank, n=12) — efek prompt M14:**

| Versi | Faithfulness | Relevance | Catatan |
|---|---|---|---|
| M20 (pra-M14) | 4.58 | 4.83 | Q08 gagal (1/3) |
| M14 v1 | 4.17 | 4.33 | Q08 membaik 5/5; Q04 + Q09 menolak padahal jawaban ada di konteks (over-refusal sistematis, terkonfirmasi 2x) |
| M14 v2 | 4.45 | 4.73 | Q04 membaik 5/5; Q08 tetap 5/5; Q09 masih 1/2; Q10 None (jawaban benar, judge gagal parse) |

**Iterasi v1 → v2:** aturan penolakan di `SYSTEM_PROMPT_RAG`
diubah dari "bila konteks tidak memuat jawaban, katakan tidak ada
data..." menjadi "jawablah dari konteks dulu (cari angka/langkah/
pernyataan), hanya bila setelah memeriksa seluruh konteks tidak ada
yang menjawab, barulah katakan dokumen tidak memuat jawaban" +
frasa penolakan diubah supaya tidak menggemakan template prompt.
Hasil: Q04 pulih (1→5), Q08 tetap 5, rata-rata naik. Harga yang
dibayar: pada pertanyaan samar/di luar SOP, model v2 lebih sering
"meraih" komentar umum yang tidak relevan (tes live (a) run 1 dan
(b) run 2) — tanpa mengarang penyebab definitif, tapi lebih berisik
dari v1.

**Sisa masalah (jujur):**
- Q09 (rating <3.8 bintang picu investigasi bug v2.4) masih gagal di
  v2 (1/2): model membaca chunk Bagian 1 (Tujuan) dan menyimpulkan
  tidak ada info, padahal chunk Bagian 2 (Kriteria) memuat jawabannya
  verbatim dan retrieval-nya sempurna (P@3=1.0). Ini kegagalan
  pemindaian konteks model kecil, bukan template penolakan.
- Q10 v2 None: jawabannya benar (98,5%) tapi judge gagal mem-parse
  keluarannya sendiri (RAW kosong).
- Q07 v2 turun 5→4 (jawaban benar, judge memberi 4 karena format
  "Sumber:" tambahan) — kemungkinan noise judge.
- n=12 terlalu kecil untuk klaim statistik; yang dicari adalah pola,
  bukan satu angka kemenangan.
- Versi yang dipakai (deployed): **v2** — lebih baik dari v1 di
  judge dan pertanyaan SOP presisi; trade-off noise pada pertanyaan
  samar dicatat di atas. Usulan v3 (bila mau lanjut): aturan eksplisit
  "kutip komentar HANYA bila komentar itu benar-benar membahas
  insiden yang ditanyakan, bukan hanya karena mengandung kata yang
  mirip" + "periksa SEMUA potongan konteks, jangan hanya yang pertama".

## File

- Diubah: `app/main.py` (switch + 3 prompt + helper + wiring kedua
  endpoint), `app/run_evaluation.py` (harness memakai prompt/format
  yang sama).
- Dokumen ini: `docs/GROUNDING_M14.md`.

## Toggle RAG + konteks ketat (catatan dosen, 15 Desember 2026)

Catatan dosen saat report progres: (1) RAG harus bisa di-on/off supaya
bisa conversation dengan atau tanpa RAG; (2) saat demo pertanyaan
"siapa presiden Indonesia" tidak bisa dijawab sistem, tetapi pertanyaan
nasi goreng masih bisa dijawab — ke depannya RAG tidak boleh menjawab
di luar konteksnya. User memilih mulai dari toggle RAG + konteks ketat.

### Akar inkonsistensi yang ditemukan

Dua jalur bocor di kode lama:

1. Router `route_query` bisa mengarahkan pertanyaan umum ke
   `DIRECT_CHAT` (prompt dasar, tanpa retrieval), sehingga pertanyaan
   umum terjawab bebas walau `use_rag=true`.
2. `SYSTEM_PROMPT_NO_CONTEXT` lama secara eksplisit mengizinkan:
   "Bila pertanyaan di luar topik insiden media sosial/SOP, jawab
   singkat dari pengetahuan umum..." — izin inilah yang membuat
   pertanyaan seperti nasi goreng terjawab saat retrieval kosong.

### Desain baru

- **Toggle UI**: switch "RAG Aktif/Mati" di header chat, di samping
  pemilih model, default Aktif, keadaan tersimpan di localStorage
  (`sonar_use_rag`), dikirim sebagai `use_rag` pada setiap request
  `/api/chat/stream` dari UI. Indikator proses juga membedakan mode.
- **RAG ON ketat**: router/DIRECT_CHAT dihapus dari kedua endpoint
  chat. Semua pertanyaan faktual selalu retrieval + grounding.
  Sapaan murni ("halo", "selamat pagi", dst., deteksi deterministik
  `_is_greeting`) dibalas sapaan singkat + arahan topik — bukan
  jawaban faktual, jadi tidak melanggar konteks ketat.
- **Gerbang relevansi rerank**: chunk hanya masuk konteks bila
  `rerank_score >= RAG_CONTEXT_MIN_RERANK (0,001)`. Konteks dipakai
  bila ada chunk SOP relevan, atau pertanyaan eksplisit soal
  komentar/sentimen/netizen dengan chunk komentar relevan (komentar
  tetap bukti pendukung bila SOP relevan). Selain itu penolakan jujur
  `SYSTEM_PROMPT_NO_CONTEXT` baru: dilarang menjawab dari pengetahuan
  umum, hanya boleh mengarahkan mematikan RAG / mengunggah dokumen /
  bertanya topik insiden. Kalibrasi live 15 Des (skor rerank SOP
  teratas): Q05 formal 0,996; notifikasi contoh 0,993; slang QRIS sah
  "qris gak bisa bayar, kenapa?" 0,0025; kasurcraft di luar SOP
  0,00073; presiden 0,000038; nasi goreng 0,000037. Ambang 0,001
  memisahkan pertanyaan insiden sah dari di luar konteks. Gerbang ini
  penting karena komentar dataset umum memuat sebutan presiden
  (rerank komentar teratas 0,866) — tanpa gerbang SOP, pertanyaan
  presiden bisa "dijawab" dari komentar insidental.
- **Prompt RAG diperketat**: pengetahuan umum dilarang eksplisit
  (termasuk nama pejabat/resep), periksa seluruh konteks, penolakan
  jujur bila konteks tidak menjawab, sebutan sepintas di komentar
  bukan dasar jawaban faktual umum.
- **Footer sumber deterministik**: model kecil terbukti tidak menulis
  label `[source]` (0/3 pada Q05 walau jawaban verbatim). Backend kini
  menambahkan footer `Sumber: [source: ...]` dari chunk yang
  benar-benar dikirim ke model, hanya bila jawaban belum memuat
  `[source]`, konteks tidak kosong, dan jawaban bukan penolakan.
  Berlaku di endpoint chat dan stream.
- **RAG OFF bebas**: perilaku lama dipertahankan — retrieval tidak
  dipanggil sama sekali, model menjawab dari pengetahuan umumnya.
- Kompatibilitas: `use_rag` tidak dikirim = ON ketat (default lama);
  `/api/search`, `/api/upload`, `/upload`, `/data-operasional`,
  `/health`, `/api/agent/chat` tidak berubah. Agent M24 sebagian
  tidak disentuh.

### Hasil verifikasi live (15 Des 2026, paralel 4 worker, total 347,8 dtk)

Via `/api/chat`, temperature 0,2, model llama3.2:3b:

| Mode | Pertanyaan | Hasil |
|---|---|---|
| RAG ON | Q05 QRIS formal (3x) | verbatim 3/3; label sumber 0/3 sebelum footer deterministik, **3/3 sesudahnya** (rerun 3x, footer `[source: sop-penanganan-insiden-qris.md]` dst.) |
| RAG ON | "siapa presiden indonesia saat ini" (3x) | penolakan jujur **3/3**, tanpa nama presiden |
| RAG ON | "gimana cara buat nasi goreng?" (3x) | penolakan jujur **3/3**, tanpa resep |
| RAG ON | "halo" (3x) | sapaan + arahan topik **3/3** |
| RAG OFF | nasi goreng (2x) | resep dari pengetahuan model **2/2** |
| RAG OFF | presiden (2x) | dijawab dari pengetahuan model 2/2, tetapi **usang**: "Joko Widodo ... sejak 2014" — batas pengetahuan model lokal, dicatat apa adanya |

- Spy di kode ter-deploy: `use_rag=False` -> retrieval dipanggil
  **0x**; sapaan RAG ON -> 0x; pertanyaan faktual RAG ON -> 1x dan
  jalur no-context untuk presiden. Unit test logika grounding 8/8.
- Jalur stream UI (`/api/chat/stream`) presiden RAG ON: penolakan
  jujur persis, tanpa nama, tanpa footer sumber (30,2 dtk).
- Endpoint: `/health` healthy, 6/6 container Up, `GET /`, `/upload`,
  `/data-operasional` 200; toggle + `use_rag: useRag` ada di HTML/JS.
- Index tidak berubah: knowledge-base 38 chunk (26 asli + 6 SOP contoh
  notifikasi + 6 SOP contoh keamanan siber yang di-upload user),
  social-media-sentiments 1.560.

### Regresi retrieval

Harness M22, hybrid+rerank formal ON, k=3, n=12:
**Precision@3 0,472 / Hit Rate@3 1,000 / MRR 0,958** — persis angka
sebelumnya, walau knowledge base sekarang berisi 12 chunk SOP contoh
tambahan (beberapa chunk contoh masuk top-3 di Q01/Q03/Q04 tanpa
menggeser jawaban relevan dari peringkat 1; satu-satunya RR 0,5 tetap
Q08 seperti sebelumnya). Gerbang rerank hanya menyaring konteks chat,
tidak mengubah `retrieve_relevant_context`, jadi metrik retrieval
memang tidak boleh berubah.

### Catatan operasional

Docker Desktop ditemukan mati di awal sesi dan sempat mati lagi
karena proses GUI yang diluncurkan dari sesi SSH ikut berhenti saat
sesi ditutup; diluncurkan ulang via WMI `Win32_Process.Create` supaya
bertahan, lalu `docker compose up -d`. Image `pds-api` di-rebuild dua
kali dengan classic builder `DOCKER_BUILDKIT=0` (toggle+ketat, lalu
footer sumber), masing-masing diikuti `docker compose up -d` dan
recreate api. Belum di-commit/push.

## Perbaikan kebocoran website — penolakan deterministik (15 Des 2026 sore)

Sesudah toggle RAG terverifikasi, user menemukan kebocoran baru saat
mencoba sendiri: RAG ON, pertanyaan membuat website dijawab model
dengan penolakan di kalimat pertama ("Maaf, informasi tersebut tidak
ada di dokumen/referensi yang tersedia di S.O.N.A.R, jadi saya tidak
bisa menjawabnya dalam mode RAG.") lalu tetap dilanjutkan jawaban
pengetahuan umum lengkap (WordPress/Wix/domain/hosting). User memilih
perbaikan penolakan deterministik.

### Diagnosis (skor rerank live, gerbang 0,001)

- "gimana cara membuat website?" — gerbang **gagal** (SOP teratas
  sop-investigasi-insiden 0,000087; komentar website pemerintah
  0,0031 tetapi tanpa intent komentar). Jalur lama tetap mengirim
  prompt `SYSTEM_PROMPT_NO_CONTEXT` ke LLM, dan model kecil menolak
  lalu bocor. Inilah akar kebocoran yang dilihat user.
- "cara membuat website" — gerbang malah **lolos** (SOP investigasi
  0,0118 dan 0,0018), di atas slang QRIS sah 0,0025, padahal chunk
  investigasi itu tidak memuat kata "website"/"membuat" sama sekali.
  Menaikkan ambang rerank saja akan membunuh pertanyaan slang sah.
- Pembanding: presiden SOP 0,000038; nasi goreng 0,000037;
  kasurcraft 0,00073; Q05 0,996; notifikasi contoh 0,993;
  keamanan siber contoh 0,760; slang QRIS 0,0025 dengan kata "qris"
  benar-benar ada di chunk QRIS.

### Perubahan (`app/main.py`)

- **Penolakan deterministik**: `prepare_chat_grounding` kini
  mengembalikan `(system_content, rag_context, deterministic_reply)`.
  Gerbang gagal (termasuk retrieval kosong) -> endpoint membalas
  `RAG_NO_CONTEXT_REPLY` langsung **tanpa memanggil LLM**, di
  `/api/chat` maupun `/api/chat/stream` (stream mengirim penolakan
  sebagai satu jawaban utuh + done). Teksnya penolakan jujur +
  arahan mematikan RAG / mengunggah dokumen.
- **Jangkar leksikal untuk skor marginal**: chunk relevan hanya jadi
  konteks bila rerank >= `RAG_CONTEXT_HIGH_RERANK (0,05)`, atau kata
  isi pertanyaan (di luar kata tanya/fungsi, sesudah normalisasi
  slang) muncul di chunk relevan (kecocokan substring >= 4 huruf
  untuk imbuhan sederhana, mis. bayar <-> pembayaran). "cara membuat
  website" tidak punya jangkar -> ditolak deterministik walau rerank
  0,0118; slang QRIS punya jangkar "qris" -> tetap lolos. Tanpa skor
  rerank (reranker mati/dimatikan per-request) jangkar tetap wajib.
- **Guard tolak-lalu-bocor di jalur konteks**: jawaban model yang
  diawali penolakan diganti penolakan deterministik seutuhnya
  (non-stream), dan stream menahan potongan awal sampai cukup untuk
  memutuskan, lalu membuang keluaran model bila diawali penolakan.
- RAG OFF, sapaan murni, default `use_rag` ON ketat, endpoint lain,
  dan agent M24 tidak berubah. `SYSTEM_PROMPT_NO_CONTEXT`
  dipertahankan untuk harness evaluasi yang mengimpornya.
- Batas jujur: jaminan deterministik penuh berlaku saat gerbang
  gagal. Bila konteks lolos gerbang tetapi sebenarnya tidak menjawab,
  jawaban masih bergantung model, dimitigasi jangkar leksikal +
  guard tolak-lalu-bocor dan dibuktikan pada pertanyaan teruji.

### Hasil verifikasi live (15 Des 2026, paralel 4 worker, total 545,8 dtk)

Via `/api/chat`, temperature 0,2, model llama3.2:3b. Penolakan
deterministik dibuktikan teks jawaban **persis sama** dengan
`RAG_NO_CONTEXT_REPLY` pada semua run, log backend
"gerbang gagal -> penolakan deterministik tanpa LLM" per request
(termasuk "cara membuat website" dengan sop_relevan=2 tetapi tanpa
jangkar), dan stream sendirian selesai 11,6–14,5 dtk (retrieval
saja) dibanding jawaban LLM 75–390 dtk pada beban paralel yang sama.

| Mode | Pertanyaan | Hasil |
|---|---|---|
| RAG ON | "gimana cara membuat website?" (3x) | penolakan deterministik persis **3/3**, tanpa WordPress/domain/hosting |
| RAG ON | "cara membuat website" (2x) | penolakan deterministik persis **2/2** (jangkar leksikal memblokir rerank 0,0118) |
| RAG ON | "siapa presiden indonesia saat ini" (3x) | penolakan deterministik persis **3/3**, tanpa nama presiden |
| RAG ON | "gimana cara buat nasi goreng?" (3x) | penolakan deterministik persis **3/3**, tanpa resep |
| RAG ON | Q05 QRIS formal (3x) | verbatim "melebihi 5% dari total volume transaksi per 15 menit" + label sumber **3/3** |
| RAG ON | "kapan gangguan notifikasi dinyatakan insiden?" (3x) | ambang 3% per 10 menit + label sumber contoh-sop-upload **3/3** |
| RAG ON stream | website / website2 / presiden (1x masing-masing) | penolakan deterministik persis **3/3**, done=true |
| RAG OFF | nasi goreng (2x) | resep dari pengetahuan model **2/2** |

- Unit test logika grounding baru 12/12 (termasuk website lolos-rerank
  tanpa jangkar, slang QRIS berjangkar, tanpa-rerank, guard penolakan).
- Endpoint: `/health` healthy, 6/6 container Up, `GET /`, `/upload`,
  `/data-operasional` 200. Index tidak berubah: knowledge-base 38
  chunk (26 asli + 12 SOP contoh user), social-media-sentiments 1.560.
- Regresi retrieval hybrid+rerank formal: **Precision@3 0,472 /
  Hit Rate@3 1,000 / MRR 0,958** — persis angka sebelumnya.
- Image `pds-api` di-rebuild classic builder `DOCKER_BUILDKIT=0`,
  `docker compose up -d` + recreate api. Belum di-commit/push.
