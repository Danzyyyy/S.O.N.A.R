# Normalisasi Query S.O.N.A.R — kamus slang D-04 di sisi query

7 Desember 2026, 20:52 WIB. Langkah setelah M18–M20, sesuai peta jalan
`pds_ai_mapping.md` butir 3. Patch dipasang dan diukur live (OFF vs ON,
harness M22, 7 Des 2026 20:03–20:50 WIB).

## Desain

1. **Satu fungsi, satu kamus.** Query dinormalisasi dengan
   `app/preprocessing.py::normalize_comment` — fungsi yang sama yang
   menormalisasi komentar sebelum di-embedding (D-04). Satu kamus
   (96 istilah aktif dari `data/slang_dict.json`), satu aturan, di dua sisi.
2. **Hanya jalur retrieval.** `retrieve_relevant_context` memakai query
   ternormalisasi untuk `embed_text`, `search_bm25`, `search_hybrid`,
   dan `reranker.rerank`. Query ASLI tetap dipakai untuk prompt LLM,
   `route_query`, dan tampilan ke user.
3. **Fail-open.** Kalau `data/slang_dict.json` gagal dimuat, API tetap jalan
   dengan kamus kosong (log warning), bukan 500.
4. **Switch.** `ChatRequest.normalize_query: bool = True` (default nyala)
   + env kill-switch `QUERY_NORMALIZE_ENABLED` (default `"true"`).
   Harness bisa mematikan normalisasi untuk perbandingan OFF vs ON.
5. **Tanpa reindex.** Dokumen tidak disentuh. Yang berubah hanya query.
6. **`/api/search` sengaja TIDAK diubah** (k-NN langsung, bukan jalur chat).

## Penyimpangan dari patch (minimal, dicatat)

- Blok load kamus + `normalize_query()` diletakkan **setelah** `logger`
  didefinisikan (bukan tepat setelah import seperti di patch), karena
  `logger.warning` di `except` akan `NameError` bila kamus gagal dimuat
  sebelum `logger = logging.getLogger(__name__)` dieksekusi. Import
  `from app.preprocessing import load_slang_dict, normalize_comment`
  tetap di blok import.
- `app/main.py` di laptop ternyata masih ber-encoding UTF-8 + BOM dan
  line ending CRLF; salinan kerja dikonversi ke LF saat edit (Python
  tidak peduli line ending; perilaku tidak berubah).

## File yang diubah / dibuat

| File | Perubahan |
|---|---|
| `app/main.py` | Edit 1–4 patch: import + load kamus + `normalize_query()`, field `normalize_query` di `ChatRequest`, wiring `normalize_query_flag` di `retrieve_relevant_context`, teruskan flag dari `chat_endpoint` + `chat_stream_endpoint` |
| `app/eval_testset_slang.py` | **baru** — 12 soal slang paralel (pertanyaan sama, `must_contain` sama persis dengan test set formal) |
| `app/run_evaluation.py` | Flag `--query-norm`: tiap metode diuji 4x (formal OFF/ON, slang OFF/ON); `evaluate()` terima parameter test set; judge hanya hybrid+rerank slang ON; tulis `docs/eval_query_norm.json` (file baru, `docs/eval_retrieval.json` M20 tidak ditimpa) |
| `docs/NORMALISASI_QUERY.md` | **baru** — dokumen ini |
| `docs/eval_query_norm.json` | **baru** — hasil run lengkap (20 kombinasi + judge) |

## Hasil evaluasi (k=3, n=12 per test set)

### Formal — regression check: TIDAK TURUN

| Metode | formal OFF (P@3/Hit@3/MRR) | formal ON |
|---|---|---|
| vector | 0.305 / 0.750 / 0.569 | 0.305 / 0.750 / 0.569 |
| bm25 | 0.389 / 1.000 / 0.958 | 0.389 / 1.000 / 0.958 |
| hybrid | 0.417 / 1.000 / 0.903 | 0.417 / 1.000 / 0.903 |
| hybrid+rerank | 0.416 / 1.000 / 0.958 | **0.472** / 1.000 / 0.958 |
| vector+rerank | 0.416 / 1.000 / 0.958 | **0.472** / 1.000 / 0.958 |

Formal ON tidak pernah di bawah OFF. Kenaikan P@3 0.416 → 0.472 pada
kedua metode rerank berasal dari Q08 (0.333 → 0.667) dan Q09
(0.667 → 1.000). Penyebabnya hampir pasti **lowercasing** (fungsi
`normalize_comment` juga me-lowercase query; soal formal hampir tidak
mengandung slang, tapi mengandung huruf kapital seperti "QRIS" dan
"Level 3 (Critical)"), bukan penggantian slang. Efek kecil, n=12.

### Slang — efeknya KECIL (jujur)

| Metode | slang OFF (P@3/Hit@3/MRR) | slang ON |
|---|---|---|
| vector | 0.306 / 0.667 / 0.569 | 0.333 / **0.750** / 0.555 |
| bm25 | 0.416 / 1.000 / 0.958 | 0.416 / 1.000 / 0.958 |
| hybrid | 0.417 / 1.000 / 0.903 | 0.417 / 1.000 / **0.847** |
| hybrid+rerank | 0.417 / 1.000 / 1.000 | 0.417 / 1.000 / 1.000 |
| vector+rerank | 0.417 / 1.000 / 1.000 | 0.417 / 1.000 / 1.000 |

Per soal:
- **Vector slang: Q12 naik** (target masuk top-3 di #3; tadinya gagal
  total) — ini satu-satunya perbaikan nyata. Q06 turun peringkat
  #1 → #2. Q02/Q03/Q04 tetap gagal di vector meski normalisasi ON
  (tiga soal SOP Investigasi yang sama seperti baseline M22).
- **Hybrid slang: Q04 turun** #1 → #3 (MRR 0.903 → 0.847). Masih di
  top-3, tapi peringkatnya turun. Ini satu-satunya kemunduran.
- **BM25 slang: identik OFF vs ON di semua 12 soal.** Sudah di
  langit-langit (Hit 1.000, MRR 0.958) sebelum normalisasi.
- **hybrid+rerank / vector+rerank slang: MRR 1.000 di kedua mode.**
  Reranker sudah kebal slang — cross-encoder membaca query + dokumen
  bersamaan, jadi normalisasi tidak menambah apa-apa di sini.

### LLM-as-judge (hybrid+rerank, slang ON, llama3.2:3b, 1–5, n=12, 0 None)

Faithfulness **4.67**, relevance **4.83**. Per soal: Q02 3/4 (paling
lemah), Q05 4/5, Q09 4/4, sisanya 5/5. Bandingkan judge formal M20:
4.58 / 4.83. Selisihnya di dalam noise judge (Q08 di sini 5/5,
padahal di judge formal M20 cuma 1/3) — jangan dibaca sebagai
"jawaban slang lebih baik".

## Kesimpulan jujur

- **Regression check lolos**: formal tidak turun; normalisasi aman
  dibiarkan nyala sebagai default.
- **Efek pada test set ini kecil**, karena test set-nya sudah hampir
  jenuh sebelum normalisasi: kata kunci yang membedakan jawaban
  ("Level 3", "auto-reversal", "v2.4.1") sudah formal bahkan di
  pertanyaan slang, jadi BM25 dan reranker sudah menemukan targetnya
  tanpa normalisasi. Yang benar-benar terbantu hanya vector search
  (Q12), yang memang paling sensitif ke parafrase.
- **Normalisasi lebih berarti untuk query user asli** yang slang-nya
  berat. Bukti anekdotal (bukan metrik): query manual
  "qris gak bisa bayar, kenapa?" — skor chunk SOP QRIS teratas naik
  1.606 → 3.172 setelah normalisasi ("tidak bisa bayar" cocok dengan
  teks SOP, "gak bisa bayar" tidak). Tapi n=12 terlalu kecil untuk
  mengklaim ini secara statistik; yang bisa diklaim hanya pola di atas.
- **Satu kemunduran tercatat**: hybrid slang Q04 #1 → #3. Bukan
  kegagalan (masih top-3), tapi alasan untuk tidak mengklaim
  "normalisasi selalu membantu".

## Checklist (patch bag. 7)

- [x] Smoke test: `normalize_query('gak bisa bayar QRIS pake hp')` →
  `tidak bisa bayar qris pake handphone` (tepat seperti harapan patch;
  `pake`/`qris` dibiarkan karena tidak ada di kamus).
- [~] Chat manual slang ("qris gak bisa bayar, kenapa?"): retrieval
  mengembalikan 3 chunk SOP QRIS + 5 komentar (terverifikasi via
  debug langsung ke `retrieve_relevant_context`), TAPI jawaban LLM
  2x run tidak grounding ke SOP — run 1 menolak
  ("Maaf, saya tidak bisa membantu..."), run 2 menjawab generik dari
  pengetahuan umum. **Ini perilaku model yang sudah ada sebelumnya,
  bukan regresi patch**: run kontrol dengan `normalize_query=false`
  menghasilkan jawaban generik yang sama. Kelemahan grounding ini
  ranah M14 (prompt grounding + fallback), bukan normalisasi query.
- [x] Evaluasi 4 kombinasi selesai (20 kombinasi metode × test set),
  JSON tersimpan di `docs/eval_query_norm.json`, formal tidak turun.
- [x] Dokumen ini ditulis; file disalin ke `~/workspace/sonar/`;
  GOAL.md diperbarui. TIDAK commit/push (push masih terblokir
  kredensial GitHub di laptop).

## Langkah berikut

M14 grounding (switch `use_rag` + prompt grounding + fallback jujur
"tidak ada data insiden yang relevan" + label sumber) — karena tes
chat manual di atas membuktikan grounding LLM-lah yang lemah, bukan
retrieval-nya.
