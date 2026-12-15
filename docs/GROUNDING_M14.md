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
