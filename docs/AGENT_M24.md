# Agent LangGraph (Modul 24)

S.O.N.A.R berubah dari pipeline RAG linear menjadi agent LangGraph yang
memutuskan sendiri kapan memanggil tool. Fondasinya satu tool dulu
(pencarian SOP + komentar), sesuai materi Modul 24; tool data
operasional adalah Modul 25 dan routing dua tool adalah Modul 26,
keduanya belum dikerjakan.

## Arsitektur

```
call_model ──(ada tool_calls?)──> call_tool ──(gerbang lolos)──> call_model
    │                                │
    │                                ├──(gerbang gagal)──> refuse_deterministic ──> END
    │                                └──(tool duplikat)──> force_answer ──> END
    ├──(tidak ada tool_calls)──> END
    └──(batas putaran)──> force_answer ──> END
```

- **State**: `messages` yang terus bertambah, plus `tool_rounds`,
  `called_tools`, `tool_events`, `seen_tool_queries`,
  `force_answer_used`, `deterministic_refusal`.
- **Node**: `call_model` (model memutuskan tool/argumen),
  `call_tool` (kode aplikasi menjalankan tool, model tidak pernah
  mengeksekusi apa pun), `force_answer` (jawaban final tanpa tool
  saat batas putaran/duplikat), `refuse_deterministic` (penolakan
  konteks ketat tanpa generation tambahan).
- **Edge kondisional**: sesudah `call_model` dan sesudah `call_tool`.
- Batas putaran tool default 3 (`AGENT_MAX_TOOL_ROUNDS`, 0–10).
  Tool call duplikat (nama + query sama) tidak dieksekusi ulang.

## Tool: `cari_sop_insiden`

- Skema satu parameter `query: string`; deskripsi tool adalah sinyal
  routing utama model.
- Retrieval memakai jalur final terukur, bukan default vector polos:
  hybrid BM25+vector RRF, reranker cross-encoder, normalisasi query
  slang, SOP top-3 + komentar top-5 (temuan Bagian 7a materi:
  `search()` polos adalah regresi diam-diam terhadap Modul 18–20).
- Hasil melewati **gerbang relevansi yang sama dengan pipeline chat**
  (ambang rerank + jangkar leksikal, `_evaluate_relevance_gate`).
  Query rumusan model yang gagal gerbang dicoba sekali lagi dengan
  pertanyaan asli pengguna. Tetap gagal berarti graph berhenti di
  penolakan deterministik tanpa generation tambahan, jadi aturan
  konteks ketat S.O.N.A.R berlaku juga di jalur agent.
- Isi tool dipangkas per dokumen (SOP top-2 × 650 karakter,
  komentar top-3 × 250)
  supaya prompt model lokal 3B tidak timeout; chunk hasil rerank
  memuat bagian relevan di awal potongannya.
- Komentar adalah bukti netizen, bukan SOP resmi; label `[source]`
  sama persis dengan grounding jalur chat, termasuk guard
  tolak-lalu-bocor dan footer sumber deterministik di endpoint.

## Provider model

Mengikuti pilihan model yang sama dengan jalur chat:

- **Ollama lokal** `llama3.2:3b` (bawaan modul): tool calling native
  `/api/chat`, `num_ctx` 4096, `num_predict` 256. Untuk data insiden
  asli, karena pertanyaan + hasil tool tidak keluar laptop. Lambat di
  CPU: dua panggilan model + rerank per request.
- **Gemini API** `gemini-3.5-flash-lite`: function calling
  `generateContent` dengan `functionDeclarations`, mode AUTO.
  `thoughtSignature` dari part `functionCall` disimpan di state dan
  dikirim balik persis saat riwayat diteruskan; tanpa itu model
  thinking Gemini menolak request berikutnya dengan HTTP 400
  (temuan verifikasi 21 Des 2026). Pertanyaan dan hasil tool yang
  dipilih untuk Gemini dikirim ke Google, jadi untuk demo saja.

Keduanya dinormalisasi ke format pesan yang sama di state graph.

## Endpoint dan UI

- `POST /api/agent/chat` terpisah dari `/api/chat` dan
  `/api/chat/stream` (pipeline lama tidak disentuh), supaya perilaku
  agent bisa dibandingkan berdampingan. Respons memuat `response`,
  `model`, `provider`, `called_tools`, `tool_rounds`,
  `force_answer_used`, `deterministic_refusal`, dan `tool_events`
  (query, gerbang, skor rerank teratas, dokumen terpilih).
- UI chat punya toggle **Agent** di header. Aktif berarti kirim ke
  endpoint agent (non-stream) dan jawaban diberi catatan tool yang
  dipanggil + jumlah putaran, atau "dijawab langsung tanpa tool".

## Observability (Modul 21 + checkpoint Modul 24)

Satu request agent = satu trace Langfuse `sonar_agent`. Tiap node
membungkus dirinya dengan observation di dalam graph, bukan cuma
`trace.update()` di akhir (temuan Bagian 7b materi: trace tanpa
observation latency-nya 0 dan kosong):

- generation `agent_call_model` per panggilan model, dengan provider
  dan daftar tool yang diminta;
- span `agent_tool:cari_sop_insiden` per eksekusi tool, dengan span
  `rerank_sop`/`rerank_comment` di bawahnya dan hasil gerbang;
- span `agent_deterministic_refusal` bila gerbang gagal.

Agent dibangun ulang tiap request karena trace bersifat per-request;
compile graph tidak melakukan I/O. Semua instrumentasi fail-open.

## Verifikasi (21 Desember 2026)

Unit test graph dengan model palsu (4 kasus, semua lolos): tool lalu
jawaban; gerbang gagal berhenti sebagai penolakan deterministik
dengan model hanya dipanggil sekali; sapaan tanpa tool; tool duplikat
menuju `force_answer` dengan retrieval hanya sekali.

Live, stack Docker laptop:

- QRIS via Gemini: tool `cari_sop_insiden` dipanggil 1 putaran,
  gerbang lolos (`sop_relevant`, skor rerank teratas 0,999746),
  jawaban verbatim "melebihi 5% dari total volume transaksi per
  15 menit" + `[source: sop-penanganan-insiden-qris.md]`, 48,4 detik
  (sebagian besar rerank CPU). Trace `sonar_agent` berisi 5
  observation: generation, span tool, dua span rerank, generation.
- SOP gempa bumi via Gemini: tool dipanggil, gerbang lolos dari chunk
  SOP insiden generik (0,831458), model menjawab jujur tidak ada SOP
  gempa spesifik di dokumen, tanpa mengarang.
- Sapaan via Gemini: dijawab langsung tanpa tool, 2,4 detik, trace
  satu generation.
- Resep rendang via Gemini: model menolak di luar domain tanpa
  memanggil tool, 5,2 detik.
- Pertanyaan website via Gemini: dijawab langsung tanpa tool sebagai
  pengetahuan umum. Ini keputusan routing agent sesuai desain modul
  (pertanyaan non-tool tetap dijawab); konteks ketat deterministik
  berlaku untuk pertanyaan yang masuk jalur tool/gerbang, dan untuk
  pipeline chat mode RAG.
- QRIS via Ollama lokal `llama3.2:3b`: tool dipanggil 1 putaran,
  gerbang lolos (`sop_relevant`, skor rerank teratas 0,999924),
  jawaban benar (indikator 5% per 15 menit dan indikator lain dari
  SOP) + label sumber, **284,6 detik**. Dua percobaan sebelumnya
  timeout di panggilan model kedua (prompt 1.759 token, prompt
  processing Ollama terukur 10–12 token/detik di CPU laptop ini);
  konteks tool yang dipangkas + timeout per panggilan 240 detik
  membuatnya selesai. Trace menunjukkan rincian waktunya: panggilan
  model pertama, span tool (rerank SOP adalah bagian terbesar),
  lalu panggilan model kedua.

Catatan kejujuran: sebelum perbaikan 21 Des 2026, dua request agent
Ollama lama totalnya lebih dari 6 menit dan stack Docker sempat mati
(container exit 137, tekanan memori WSL). Perbaikan yang masuk:
konteks tool dipangkas, `num_ctx` dibatasi, anti-loop duplikat,
batas token agent 256, dan opsi provider Gemini untuk demo cepat.
Jalur Ollama tetap jalur lokal yang lambat; angka latensinya
dilaporkan apa adanya di atas.
