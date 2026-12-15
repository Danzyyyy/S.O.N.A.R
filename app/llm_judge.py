"""LLM-as-judge lokal S.O.N.A.R (Modul 22).

Menilai kualitas jawaban akhir (bukan cuma retrieval) dengan model
llama3.2:3b yang sama sebagai judge, offline:
- FAITHFULNESS: apakah jawaban didukung penuh oleh konteks (1-5).
- RELEVANCE: apakah jawaban benar-benar menjawab pertanyaan (1-5).

Diadaptasi dari Nala (pds_ai, Module 22) — JUDGE_SYSTEM_PROMPT dan
judge_answer() diambil utuh. Satu-satunya perbedaan: OllamaClient kecil
di bawah ini (mirip Nala app/ollama_client.py generate()) karena S.O.N.A.R
tidak punya class OllamaClient sendiri; timeout generate 120 detik
(bukan 60) karena CPU laptop lambat memuat model.

KEJUJURAN: judge model 3B NOISY — skor hanya sinyal indikatif untuk
menangkap kasus yang jelas buruk, bukan angka otoritatif. Wajib spot-check
manual (baca jawaban + skornya) sebelum memakai angka ini untuk keputusan.

CATATAN TEMPERATURE: idealnya judge berjalan dengan temperature=0 agar
skor konsisten antar-run, tapi generate() Ollama tidak mengekspos
parameter itu di sini (sama seperti di materi Module 22) — dicatat sebagai
perbaikan potensial, BUKAN diklaim sudah diterapkan. Jangan ubah signature
generate() diam-diam.
"""

import re

import httpx

JUDGE_SYSTEM_PROMPT = """Kamu adalah evaluator jawaban AI. Kamu akan diberikan KONTEKS,
PERTANYAAN, dan JAWABAN. Tugasmu menilai dua hal dengan skor 1-5:
1. FAITHFULNESS: apakah JAWABAN didukung penuh oleh KONTEKS (bukan mengarang)?
   1 = mengarang total, 5 = seluruh klaim didukung konteks.
2. RELEVANCE: apakah JAWABAN benar-benar menjawab PERTANYAAN?
   1 = tidak nyambung, 5 = menjawab tepat sasaran.
Jawab HANYA dalam format persis:
FAITHFULNESS: <angka>
RELEVANCE: <angka>
Jangan tambahkan penjelasan lain."""


class OllamaClient:
    """Client minimal ke Ollama /api/generate (cermin Nala ollama_client)."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, system_prompt: str, user_message: str) -> str:
        with httpx.Client() as client:
            response = client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "system": system_prompt,
                    "prompt": user_message,
                    "stream": False,
                },
                timeout=120.0,
            )
            response.raise_for_status()
            return response.json()["response"]


def judge_answer(judge_client: OllamaClient, context: str, question: str, answer: str) -> dict:
    prompt = f"KONTEKS:\n{context}\n\nPERTANYAAN:\n{question}\n\nJAWABAN:\n{answer}"
    raw = judge_client.generate(system_prompt=JUDGE_SYSTEM_PROMPT, user_message=prompt)

    faithfulness = re.search(r"FAITHFULNESS:\s*(\d)", raw)
    relevance = re.search(r"RELEVANCE:\s*(\d)", raw)
    return {
        "faithfulness": int(faithfulness.group(1)) if faithfulness else None,
        "relevance": int(relevance.group(1)) if relevance else None,
        "raw": raw,
    }
