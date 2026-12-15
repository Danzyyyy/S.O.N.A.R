# Evaluasi RAG S.O.N.A.R — Modul 22

Framework evaluasi retrieval + LLM-as-judge, diadaptasi dari Nala
(pds_ai, Module 22). Kerangka diambil utuh; isi test set diganti ke
3 SOP S.O.N.A.R. Tidak ada contoh keuangan (kredit/klaim/POJK) di sini.

## File

| File | Isi |
|---|---|
| `app/evaluation.py` | Fungsi metrik murni: `is_relevant`, `precision_at_k`, `hit_rate_at_k`, `reciprocal_rank` |
| `app/eval_testset.py` | `QA_TESTSET`: 12 pertanyaan berlabel (4 per SOP) + `must_contain` verbatim dari SOP |
| `app/run_evaluation.py` | Harness: `evaluate(retrieved_fn, label)`, baseline "vector-only", mode `--judge` |
| `app/llm_judge.py` | `JUDGE_SYSTEM_PROMPT` + `judge_answer()` + client Ollama minimal, skor faithfulness/relevance 1–5 |

## Cara menjalankan

```bash
# 1. Pastikan container up
docker compose ps

# 2. Metrik retrieval saja (cepat, ~1 menit)
docker compose exec api python -m app.run_evaluation

# 3. + LLM-as-judge (LAMBAT, ~15 menit di CPU laptop — jalankan detached)
docker compose exec -d api sh -c "python -m app.run_evaluation --judge > /tmp/eval_m22.log 2>&1"
# cek progres:
docker compose exec api tail -n 50 /tmp/eval_m22.log
```

Laporan JSON: `docs/eval_baseline.json` (metrik + per-soal + hasil judge).

## Cara membaca metrik (k=3, meniru top-3 SOP yang dikirim ke LLM)

- **Precision@3** (0–1, makin tinggi makin baik): proporsi chunk relevan di
  3 chunk SOP teratas. Naik = konteks makin bersih, jawaban makin fokus.
- **Hit Rate@3** (0–1, 1.000 = sempurna): apakah ada minimal satu chunk
  relevan di top-3. Turun = ada pertanyaan yang sama sekali tidak dapat
  bahan benar → risiko "tidak ditemukan" atau mengarang.
- **MRR** (0–1): 1 / posisi chunk relevan pertama. Naik = chunk benar
  muncul makin di atas. Metrik paling peka terhadap urutan — inilah yang
  akan membuktikan reranking (M20) membantu atau tidak.
- **Faithfulness / Relevance judge** (1–5, rata-rata): sinyal indikatif
  dari `llama3.2:3b`. Bukan angka otoritatif — baca jawaban + skornya
  (spot-check) sebelum menyimpulkan apa pun.

## Yang diukur harness ini — dan yang tidak

- Harness memanggil `retrieve_relevant_context()` dari `app/main.py`
  (fungsi yang sama dipakai `/api/chat` dan `/api/chat/stream`), lalu
  mengambil potongan SOP-nya (kind == "sop", 3 pertama). Jadi yang diukur
  adalah potongan SOP dari retrieval chat yang sebenarnya — bukan tiruan.
- Dokumen komentar TIDAK ikut dinilai: ground truth test set ini SOP-dulu,
  karena dataset komentar saat ini topiknya umum (bukan insiden).
- Fase judge MELEWATI router (selalu pakai retrieval): yang diukur adalah
  jawaban grounded-RAG, bukan keputusan routing (itu ranah M26).
- Jawaban judge digenerate dengan prompt + parameter yang sama dengan
  `chat_endpoint` (temperature 0.2, num_predict 512, konteks maks 7000
  karakter), kecuali timeout 300 detik (CPU lambat).

## Batasan jujur — jangan overclaim

1. **Test set 12 soal terlalu kecil untuk klaim statistik umum.** Satu-dua
   soal yang kebetulan berubah hasilnya bisa menggeser rata-rata secara
   signifikan. Angka baseline = sinyal awal + regression check antar
   perubahan retrieval, bukan "sistem ini X% akurat".
2. **Relevansi berbasis kata kunci adalah proxy, bukan anotasi manusia.**
   Chunk bisa memuat kata kunci tanpa benar-benar menjawab (false positive),
   atau menjawab dengan kalimat lain tanpa kata kunci persis (false negative).
   Bias ini konsisten di kedua sisi perbandingan, jadi arah perubahan
   (membaik/memburuk) tetap valid — angka absolutnya jangan diperlakukan
   sebagai kebenaran mutlak.
3. **Hit Rate@k di sini adalah proxy Recall@k, BUKAN recall sesungguhnya.**
   Recall butuh anotasi semua chunk relevan di seluruh index (qrels).
   Jangan klaim "recall" di laporan.
4. **LLM-as-judge dengan model 3B noisy.** Skor bisa berubah antar-run
   untuk jawaban yang sama. Idealnya judge berjalan temperature=0, tapi
   `generate()` tidak mengekspos parameter itu (dicatat, bukan diklaim).
5. **Baseline "vector-only" adalah satu-satunya jalur yang ada saat ini.**
   Setelah M18 (BM25) / M19 (hybrid) / M20 (rerank) diimplementasi, tambah
   `evaluate()` kedua di `__main__` dengan candidate pool yang SAMA —
   perbandingan baru valid bila kandidatnya sama. Peringatan modul: bila
   Hit Rate@k pada pool yang sama berubah antara sebelum/sesudah reranking,
   itu bug harness, bukan efek reranking.
