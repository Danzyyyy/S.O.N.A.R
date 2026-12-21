"""Skrip evaluasi RAG S.O.N.A.R (Modul 22).

Menjalankan test set SOP (app/eval_testset.py) lewat jalur retrieval
S.O.N.A.R yang sebenarnya dan mencetak metrik retrieval + (opsional)
skor LLM-as-judge.

Jalur retrieval yang dipakai (TANPA refactor, hanya dibungkus):
  retrieve_sop() memanggil retrieve_relevant_context() dari app.main —
  fungsi yang sama dipakai endpoint /api/chat dan /api/chat/stream.
  Hasilnya difilter kind == "sop" dan diambil 3 pertama (RAG_TOP_K_SOP=3),
  persis potongan SOP yang diterima LLM di chat. Dokumen komentar TIDAK
  ikut dinilai karena ground truth test set ini SOP-dulu (dataset komentar
  saat ini topiknya umum, bukan insiden).

Baseline M22: "vector-only".
main() mengevaluasi SEMUA metode di daftar METHODS (vector, bm25, hybrid,
hybrid+rerank, vector+rerank) dengan candidate pool yang sama —
perbandingan sebelum/sesudah baru valid bila kandidatnya sama.

Penggunaan:
  docker compose exec api python -m app.run_evaluation
      -> metrik retrieval semua metode (cepat, ~1 menit)
  docker compose exec api python -m app.run_evaluation --judge
      -> + generate jawaban grounded + LLM-as-judge untuk konfigurasi
         akhir (hybrid+rerank; LAMBAT, ~15 menit di CPU laptop;
         jalankan detached, lihat log)

Laporan JSON ditulis ke docs/eval_retrieval.json (bind-mount ke D:/PDS/docs).
docs/eval_baseline.json tetap menjadi baseline historis M22 (vector-only).
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.eval_testset import QA_TESTSET
from app.eval_testset_slang import QA_TESTSET_SLANG
from app.evaluation import hit_rate_at_k, precision_at_k, reciprocal_rank
from app.llm_judge import OllamaClient, judge_answer
from app.main import (
    CHAT_MAX_TOKENS,
    CONTEXT_MAX_CHARS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    SYSTEM_PROMPT_NO_CONTEXT,
    SYSTEM_PROMPT_RAG,
    _format_rag_context,
    retrieve_relevant_context,
)

K = 3  # k=3 meniru top-3 SOP yang dikirim ke LLM di chat
REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / "eval_baseline.json"
RETRIEVAL_REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / "eval_retrieval.json"
QUERY_NORM_REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / "eval_query_norm.json"
JUDGE_CHAT_TIMEOUT = 300.0  # CPU lambat; chat API memakai 180 detik

# Metode yang dievaluasi (label, search_method, use_reranking).
# Ditambah bertahap: M18 -> vector+bm25; M19 -> +hybrid; M20 -> +hybrid+rerank, +vector+rerank.
METHODS: list[tuple[str, str, bool]] = [
    ("vector", "vector", False),
    ("bm25", "bm25", False),
    ("hybrid", "hybrid", False),
    ("hybrid+rerank", "hybrid", True),
    ("vector+rerank", "vector", True),
]


def retrieve_sop(question: str) -> list[dict]:
    """Top-3 chunk SOP dari jalur retrieval chat yang sebenarnya."""
    docs = retrieve_relevant_context(question)
    sop_docs = [d for d in docs if d.get("kind") == "sop"]
    return sop_docs[:K]


def retrieve_sop_method(question: str, search_method: str, use_reranking: bool = False, normalize_query_flag: bool = True) -> list[dict]:
    """Top-3 chunk SOP lewat jalur retrieval chat dengan metode eksplisit."""
    docs = retrieve_relevant_context(
        question, search_method=search_method, use_reranking=use_reranking,
        normalize_query_flag=normalize_query_flag,
    )
    return [d for d in docs if d.get("kind") == "sop"][:K]


def evaluate(retrieved_fn, label: str, testset: list | None = None) -> dict:
    """Jalankan seluruh test set lewat retrieved_fn, cetak + kembalikan metrik."""
    items = testset if testset is not None else QA_TESTSET
    rows = []
    for i, item in enumerate(items, 1):
        retrieved = retrieved_fn(item["question"])
        p = precision_at_k(retrieved, item["must_contain"], k=K)
        h = hit_rate_at_k(retrieved, item["must_contain"], k=K)
        rr = reciprocal_rank(retrieved, item["must_contain"])
        relevant_pos = [
            j + 1
            for j, r in enumerate(retrieved)
            if _is_rel(r["text"], item["must_contain"])
        ]
        rows.append(
            {
                "q": i,
                "question": item["question"],
                "precision@3": round(p, 3),
                "hit_rate@3": h,
                "reciprocal_rank": round(rr, 3),
                "retrieved_ids": [r.get("id") for r in retrieved],
                "relevant_positions": relevant_pos,
            }
        )
        print(
            f"  Q{i:02d} P@3={p:.3f} Hit@3={h:.0f} RR={rr:.3f} "
            f"ids={rows[-1]['retrieved_ids']} rel_pos={relevant_pos}",
            flush=True,
        )

    n = len(items)
    result = {
        "label": label,
        "n": n,
        "k": K,
        "precision@3": round(sum(r["precision@3"] for r in rows) / n, 3),
        "hit_rate@3": round(sum(r["hit_rate@3"] for r in rows) / n, 3),
        "mrr": round(sum(r["reciprocal_rank"] for r in rows) / n, 3),
        "rows": rows,
    }
    print(f"--- {label} (n={n}, k={K}) ---", flush=True)
    print(f"Precision@3 : {result['precision@3']:.3f}", flush=True)
    print(f"Hit Rate@3  : {result['hit_rate@3']:.3f}", flush=True)
    print(f"MRR         : {result['mrr']:.3f}", flush=True)
    return result


def _is_rel(chunk_text: str, must_contain: list[str]) -> bool:
    from app.evaluation import is_relevant

    return is_relevant(chunk_text, must_contain)


def build_grounded_context(
    question: str, search_method: str = "hybrid", use_reranking: bool = True,
    normalize_query_flag: bool = True,
) -> tuple[str, list[dict]]:
    """Bangun rag_context persis seperti chat_endpoint di app/main.py.

    Router SENGAJA dilewati: evaluasi ini mengukur jawaban grounded-RAG,
    bukan keputusan routing (itu ranah M26). System prompt + format konteks
    disalin dari chat_endpoint agar jawaban yang dinilai sama dengan yang
    diterima user saat retrieval berjalan.

    Default = konfigurasi akhir M20 (hybrid+rerank): fase judge HANYA
    dijalankan untuk konfigurasi akhir, bukan untuk tiap metode.
    """
    docs = retrieve_relevant_context(
        question, search_method=search_method, use_reranking=use_reranking,
        normalize_query_flag=normalize_query_flag,
    )
    # M14: format konteks + label [source] dipakai bersama dengan
    # chat_endpoint (satu sumber kebenaran di app.main).
    rag_context = _format_rag_context(docs)
    return rag_context, docs


def generate_grounded_answer(
    question: str, search_method: str = "hybrid", use_reranking: bool = True,
    normalize_query_flag: bool = True,
) -> tuple[str | None, str]:
    """Generate jawaban grounded via Ollama /api/chat (jalur chat non-stream)."""
    rag_context, _docs = build_grounded_context(question, search_method, use_reranking, normalize_query_flag)
    # M14: prompt yang sama dengan chat_endpoint - retrieval ada -> RAG,
    # retrieval kosong -> NO_CONTEXT (jujur, bukan generik diam-diam).
    if rag_context:
        system_content = (
            SYSTEM_PROMPT_RAG
            + f"\n\nBerikut adalah konteks referensi / SOP pendukung yang relevan:\n{rag_context}\n\n"
            "Gunakan referensi di atas untuk memberikan jawaban yang akurat dan berbasis fakta."
        )
    else:
        system_content = SYSTEM_PROMPT_NO_CONTEXT
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]
    try:
        with httpx.Client(timeout=JUDGE_CHAT_TIMEOUT) as client:
            res = client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": CHAT_MAX_TOKENS},
                },
            )
            res.raise_for_status()
            return res.json().get("message", {}).get("content", ""), rag_context
    except Exception as e:
        print(f"  [generate gagal] {e}", flush=True)
        return None, rag_context


def run_judge_phase(search_method: str = "hybrid", use_reranking: bool = True, normalize_query_flag: bool = True, testset: list | None = None) -> dict:
    """Generate jawaban grounded per soal, lalu nilai dengan LLM-judge.

    Hanya untuk konfigurasi akhir (default hybrid+rerank); jawaban yang
    dinilai adalah jawaban dari jalur retrieval final, bukan tiap metode.
    """
    judge_client = OllamaClient(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)
    items = testset if testset is not None else QA_TESTSET
    rows = []
    for i, item in enumerate(items, 1):
        print(f"  Judge Q{i:02d} (generate jawaban...)", flush=True)
        answer, rag_context = generate_grounded_answer(
            item["question"], search_method, use_reranking, normalize_query_flag
        )
        if answer is None:
            rows.append(
                {"q": i, "question": item["question"], "answer": None,
                 "faithfulness": None, "relevance": None, "judge_raw": None}
            )
            print(f"  Q{i:02d} faithfulness=None relevance=None (generate gagal)", flush=True)
            continue
        try:
            verdict = judge_answer(judge_client, rag_context, item["question"], answer)
        except Exception as e:
            print(f"  [judge gagal Q{i:02d}] {e}", flush=True)
            verdict = {"faithfulness": None, "relevance": None, "raw": ""}
        rows.append(
            {
                "q": i,
                "question": item["question"],
                "answer": answer,
                "faithfulness": verdict.get("faithfulness"),
                "relevance": verdict.get("relevance"),
                "judge_raw": verdict.get("raw"),
                "context_preview": rag_context[:1000],
            }
        )
        print(
            f"  Q{i:02d} faithfulness={verdict.get('faithfulness')} "
            f"relevance={verdict.get('relevance')}",
            flush=True,
        )

    f_scores = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    r_scores = [r["relevance"] for r in rows if r["relevance"] is not None]
    summary = {
        "n": len(rows),
        "n_judged": len(f_scores),
        "n_none": len(rows) - len(f_scores),
        "faithfulness_mean": round(sum(f_scores) / len(f_scores), 2) if f_scores else None,
        "relevance_mean": round(sum(r_scores) / len(r_scores), 2) if r_scores else None,
        "rows": rows,
    }
    print("--- LLM-as-judge (llama3.2:3b, skala 1-5, sinyal indikatif) ---", flush=True)
    print(f"Faithfulness rata-rata : {summary['faithfulness_mean']} (n={len(f_scores)})", flush=True)
    print(f"Relevance rata-rata    : {summary['relevance_mean']} (n={len(r_scores)})", flush=True)
    print(f"Gagal dinilai (None)   : {summary['n_none']} dari {len(rows)}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi RAG S.O.N.A.R (Modul 22 + retrieval M18-M20)")
    parser.add_argument("--judge", action="store_true",
                        help="lanjutkan dengan generate jawaban + LLM-as-judge (lambat)")
    parser.add_argument("--query-norm", action="store_true",
                        help="mode normalisasi query: tiap metode diuji 4x (formal OFF/ON, slang OFF/ON); tulis ke docs/eval_query_norm.json")
    args = parser.parse_args()

    print("=== Evaluasi RAG S.O.N.A.R — retrieval M18-M20 ===", flush=True)
    print(f"Waktu: {datetime.now(timezone.utc).isoformat()}", flush=True)

    if args.query_norm:
        return _main_query_norm(args)

    methods: dict[str, dict] = {}
    for label, search_method, use_reranking in METHODS:
        print(f"--- Metode: {label} (search_method={search_method}, use_reranking={use_reranking}) ---", flush=True)
        fn = lambda q, sm=search_method, ur=use_reranking: retrieve_sop_method(q, sm, ur)
        methods[label] = evaluate(fn, label)
        # Tulis laporan parsial setiap selesai satu metode — bila Docker
        # Desktop flapping di tengah jalan, metode yang sudah selesai tidak hilang.
        _write_report(methods, None)

    report = _write_report(methods, None)
    if args.judge:
        print("--- Fase LLM-as-judge ---", flush=True)
        report["judge"] = run_judge_phase()
        _write_report(methods, report["judge"])

    print(f"Laporan JSON ditulis ke {RETRIEVAL_REPORT_PATH}", flush=True)
    return 0


def _main_query_norm(args) -> int:
    """Mode --query-norm: 4 kombinasi per metode (formal OFF/ON, slang OFF/ON).

    Regression check: formal ON tidak boleh turun dari angka M20; slang
    OFF -> ON diharapkan naik mendekati angka formal.
    """
    results: dict[str, dict] = {}
    combos = [
        ("formal_off", QA_TESTSET, False),
        ("formal_on", QA_TESTSET, True),
        ("slang_off", QA_TESTSET_SLANG, False),
        ("slang_on", QA_TESTSET_SLANG, True),
    ]
    for label, search_method, use_reranking in METHODS:
        results[label] = {}
        for combo_label, testset, norm_flag in combos:
            print(f"--- Metode: {label} | {combo_label} (normalize_query={norm_flag}) ---", flush=True)
            fn = lambda q, sm=search_method, ur=use_reranking, nf=norm_flag: retrieve_sop_method(q, sm, ur, nf)
            results[label][combo_label] = evaluate(fn, f"{label}/{combo_label}", testset=testset)
            # Laporan parsial per kombinasi — tahan Docker flapping.
            _write_qn_report(results, None)

    judge = None
    if args.judge:
        print("--- Fase LLM-as-judge (hybrid+rerank, slang ON) ---", flush=True)
        judge = run_judge_phase("hybrid", True, normalize_query_flag=True, testset=QA_TESTSET_SLANG)
        _write_qn_report(results, judge)

    print(f"Laporan JSON ditulis ke {QUERY_NORM_REPORT_PATH}", flush=True)
    return 0


def _write_qn_report(results: dict[str, dict], judge: dict | None) -> dict:
    """Tulis laporan JSON mode --query-norm (parsial bila judge belum jalan)."""
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "query-norm",
        "testset_formal_size": len(QA_TESTSET),
        "testset_slang_size": len(QA_TESTSET_SLANG),
        "k": K,
        "methods": results,
        "judge_slang_on": judge,
    }
    QUERY_NORM_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUERY_NORM_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _write_report(methods: dict[str, dict], judge: dict | None) -> dict:
    """Tulis laporan JSON (parsial bila judge belum jalan)."""
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "testset_size": len(QA_TESTSET),
        "k": K,
        "baseline": methods.get("vector"),
        "methods": methods,
        "judge": judge,
    }
    RETRIEVAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RETRIEVAL_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    sys.exit(main())
