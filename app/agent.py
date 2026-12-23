"""Agent LangGraph S.O.N.A.R (Modul 24).

Graph:
    call_model -> (ada tool_calls?)                -> call_tool
               -> (tidak ada, tool_rounds > 0)     -> END
               -> (tidak ada, sapaan murni)        -> END
               -> (tidak ada, non-sapaan)          -> refuse_out_of_domain -> END
               -> (batas putaran)                  -> force_answer -> END
    call_tool  -> call_model                       (gerbang lolos)
               -> refuse_deterministic -> END      (gerbang gagal)
               -> await_confirmation -> END        (aksi tulis menunggu konfirmasi user)
               -> force_answer -> END              (tool duplikat)

Model memutuskan tool dan argumennya; eksekusi tool dilakukan kode
aplikasi di node call_tool. Provider model bisa Ollama lokal
(llama3.2:3b, bawaan modul) atau Gemini API dengan function calling,
mengikuti pilihan model yang sama seperti jalur chat. Keduanya
dinormalisasi ke format pesan yang sama di state.

Observability (checkpoint Modul 24): tiap node membungkus dirinya
dengan observation Langfuse di bawah trace per-request yang disuntikkan
lewat ``build_agent(trace=...)`` — generation ``agent_call_model`` per
panggilan model dan span ``agent_tool:cari_sop_insiden`` per eksekusi
tool, dengan span rerank di bawah span tool. Agent dibangun ulang tiap
request karena trace bersifat per-request; compile graph tidak
melakukan I/O. Semua instrumentasi fail-open: error tracing tidak
pernah menggagalkan jawaban.

Konteks ketat: hasil tool melewati gerbang relevansi jalur chat
(lihat app/tools/rag_tool.py). Gerbang gagal berarti graph berhenti di
node refuse_deterministic TANPA generation tambahan, sama seperti
penolakan deterministik pipeline chat. Tool call duplikat (nama +
query sama) tidak dieksekusi ulang; graph langsung menyusun jawaban
final dari hasil yang sudah ada supaya model kecil tidak berputar.
"""

import json
import logging
import operator
import os
import re
from typing import Annotated, Any, Callable, TypedDict

import httpx
from langgraph.graph import END, StateGraph

from app.auth import ROLE_LABELS, is_tool_allowed
from app.tools.crud_tool import (
    CRUD_TOOL_SCHEMA,
    build_crud_tool_schema,
    prepare_crud_action,
)
from app.tools.rag_tool import RAG_TOOL_SCHEMA, cari_sop_insiden
from app.tools.sql_tool import (
    ALLOWED_TOPIK,
    SQL_TOOL_SCHEMA,
    build_sql_tool_schema,
    get_registered_topics,
    query_data_operasional,
)

logger = logging.getLogger(__name__)


class AgentProviderError(RuntimeError):
    """Error provider model agent dengan pesan aman untuk UI/log."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _env_max_tool_rounds() -> int:
    """Baca MAX_TOOL_ROUNDS (atau AGENT_MAX_TOOL_ROUNDS) dengan fallback aman."""
    raw = os.environ.get("MAX_TOOL_ROUNDS")
    if raw is None or not str(raw).strip():
        raw = os.environ.get("AGENT_MAX_TOOL_ROUNDS", "3")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "MAX_TOOL_ROUNDS/AGENT_MAX_TOOL_ROUNDS=%r tidak valid; memakai default 3.",
            raw,
        )
        return 3
    return max(0, min(value, 10))


MAX_TOOL_ROUNDS = _env_max_tool_rounds()
DEFAULT_MAX_TOOL_ROUNDS = MAX_TOOL_ROUNDS

SYSTEM_PROMPT_AGENT = """Anda adalah S.O.N.A.R AI, asisten analis media sosial dan komunikasi publik profesional. Berikan jawaban yang jelas, solutif, analitis, dan ramah menggunakan bahasa Indonesia yang baik.

Anda memiliki TIGA tool:
1. cari_sop_insiden — untuk pertanyaan tentang SOP, aturan, prosedur, SLA, ambang eskalasi, langkah penanganan insiden, atau analisis akar masalah dari dokumen SOP dan arsip komentar media sosial.
2. query_data_operasional — untuk pertanyaan tentang JUMLAH, STATISTIK, STATUS PENANGANAN, PERBANDINGAN PLATFORM, atau DAFTAR TERBARU insiden dan komentar terklasifikasi di database operasional PostgreSQL (tabel 'insiden' dan 'komentar_terklasifikasi').
3. kelola_data_operasional — HANYA untuk permintaan eksplisit pengguna agar MENAMBAH, MENGUBAH, atau MENGHAPUS data operasional di tabel 'insiden' atau 'komentar_terklasifikasi'. Tool ini TIDAK langsung mengubah database; tool membuat usulan konfirmasi agar pengguna klik Setuju atau Batal di UI.

Aturan tool (WAJIB):
- Pilih tool yang sesuai dengan jenis pertanyaan. Jangan menjawab prosedur SOP maupun angka/status data operasional dari ingatan.
- Bila pertanyaan gabungan membutuhkan prosedur/aturan SOP sekaligus data operasional (mis. indikator SOP + jumlah insiden saat ini), panggil KEDUA tool baca secara berurutan agar seluruh bagian pertanyaan terjawab lengkap.
- Panggil kelola_data_operasional HANYA bila pengguna secara eksplisit meminta tambah, ubah, atau hapus data operasional. Jangan pernah mengklaim data sudah tersimpan, berubah, atau terhapus sebelum pengguna menyetujui konfirmasi. Bila ubah/hapus, selalu sebutkan ID dan ringkasan data yang akan diubah/dihapus.
- Sapaan murni (seperti "halo", "hai", "selamat pagi", "assalamualaikum", "tes", "ping") boleh dijawab langsung tanpa tool.
- Selain sapaan murni, Anda TIDAK BOLEH menjawab tanpa tool: setiap pertanyaan dalam domain insiden, SOP, dan data operasional S.O.N.A.R wajib menggunakan salah satu tool (`cari_sop_insiden`, `query_data_operasional`, atau `kelola_data_operasional`).
- Pertanyaan di luar domain insiden, SOP, dan data operasional S.O.N.A.R harus ditolak dengan sopan tanpa memanggil tool dan diarahkan kembali ke domain S.O.N.A.R; jangan pernah menjawabnya dari pengetahuan umum.

Aturan grounding sesudah tool berjalan (WAJIB):
- Kalau sebuah tool sudah mengembalikan hasil, PERCAYA dan PAKAI hasil itu apa adanya untuk menjawab — jangan bilang "tidak ditemukan" kalau hasil tool sebenarnya berisi data yang relevan.
- Jawab HANYA berdasarkan hasil tool untuk fakta insiden, SOP, dan angka data operasional. Jangan menambahkan fakta, angka, atau langkah yang tidak ada di hasil tool.
- Untuk fakta dari cari_sop_insiden, sebutkan label [source] dari hasil tool. Komentar media sosial adalah bukti netizen, bukan SOP resmi; bedakan dengan jelas, dan bila bertentangan utamakan SOP.
- Untuk fakta dari query_data_operasional, sebutkan angka/status/daftar persis sesuai hasil query database.
- Hanya bila hasil tool benar-benar kosong atau menyatakan data/dokumen tidak ditemukan, katakan dengan jujur bahwa informasi tersebut tidak tersedia. Jangan mengarang jawaban.
- DILARANG mengarang angka, jumlah, status, username, atau rincian data operasional bila tidak ada hasil tool `query_data_operasional`. Bila tool mengembalikan pesan "Akses ditolak", teruskan penolakan akses dengan sopan tanpa mengarang data pengganti.
"""


OUT_OF_DOMAIN_REFUSAL_TEXT = (
    "Maaf, dalam mode agent saya hanya bisa menjawab pertanyaan seputar "
    "insiden, SOP, dan data operasional S.O.N.A.R berdasarkan dokumen dan "
    "database yang tersedia. Pertanyaan itu di luar domain tersebut, jadi "
    "saya tidak bisa menjawabnya di sini."
)

_PURE_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"ha+lo+|hallo+|hello+|hai+|hi+|hei+|hey+|helo+"
    r"|selamat\s+(?:pagi|siang|sore|malam)"
    r"|pagi|siang|sore|malam"
    r"|assalamu['’]?\s*alaikum(?:\s+warahmatullahi\s+wabarakatuh)?"
    r"|salam"
    r"|tes|test|testing|ping"
    r")\s*[!?.~,;:]*\s*$",
    re.IGNORECASE,
)


def _is_pure_greeting(text: str) -> bool:
    """True hanya bila teks adalah satu frasa sapaan murni tanpa isi lain."""
    if not text:
        return False
    return bool(_PURE_GREETING_RE.match(text))


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    role: str
    tool_rounds: int
    called_tools: Annotated[list[str], operator.add]
    tool_events: Annotated[list[dict], operator.add]
    seen_tool_queries: Annotated[list[str], operator.add]
    force_answer_used: bool
    deterministic_refusal: bool
    rbac_denied_message: str
    pending_action: dict | None


def _parse_arguments(raw: Any) -> dict:
    """Normalisasi argumen tool dari model menjadi dict.

    Model kecil kadang mengirim argumen sebagai string JSON, None, atau
    bentuk lain. Fungsi ini tidak pernah melempar exception ke graph.
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _latest_user_query(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user" and str(message.get("content") or "").strip():
            return str(message["content"]).strip()
    return ""


def _tool_call_parts(call: Any) -> tuple[str, dict]:
    if not isinstance(call, dict):
        return "unknown", {}
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = function.get("name") or call.get("name") or "unknown"
    arguments = _parse_arguments(
        function.get("arguments", call.get("arguments", {}))
    )
    return str(name), arguments


def build_agent(
    *,
    ollama_base_url: str,
    model: str,
    retrieve_context: Callable[..., list[dict]],
    format_context: Callable[[list[dict]], str],
    provider: str = "ollama",
    gemini_base_url: str = "",
    gemini_api_key: str = "",
    gate_evaluator: Callable[[str, list[dict]], dict] | None = None,
    refusal_text: str = "",
    trace=None,
    temperature: float = 0.2,
    max_tokens: int = 384,
    timeout: float = 120.0,
    max_tool_rounds: int | None = None,
    chat_client: Callable[..., dict] | None = None,
    allowed_topics: tuple[str, ...] | list[str] | None = None,
):
    """Bangun graph agent dengan dependensi yang disuntikkan dari app.main.

    ``chat_client`` hanya untuk pengujian unit; produksi memakai Ollama
    /api/chat atau Gemini generateContent langsung dari modul ini.
    ``trace`` adalah trace Langfuse per-request (atau None).
    """
    max_rounds = (
        DEFAULT_MAX_TOOL_ROUNDS
        if max_tool_rounds is None
        else max(0, min(int(max_tool_rounds), 10))
    )
    if allowed_topics is not None:
        registered_topics = tuple(allowed_topics)
    elif chat_client is None:
        registered_topics = get_registered_topics()
    else:
        registered_topics = ALLOWED_TOPIK

    tools_schema = [
        RAG_TOOL_SCHEMA,
        build_sql_tool_schema(registered_topics),
        build_crud_tool_schema(registered_topics),
    ]

    # --- Langfuse fail-open helpers (pola yang sama dengan app.main) ---
    def lf_generation(messages: list[dict]):
        if trace is None:
            return None
        try:
            return trace.generation(
                name="agent_call_model",
                model=model,
                input=messages,
                model_parameters={
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                metadata={"provider": provider, "module": 24},
            )
        except Exception as exc:
            logger.warning(
                "Langfuse agent generation gagal (%s).", type(exc).__name__
            )
            return None

    def lf_span(name: str, span_input: dict):
        if trace is None:
            return None
        try:
            return trace.span(name=name, input=span_input)
        except Exception as exc:
            logger.warning(
                "Langfuse agent span %s gagal (%s).", name, type(exc).__name__
            )
            return None

    def lf_end(
        observation,
        output: dict | None = None,
        *,
        level: str | None = None,
        usage: dict | None = None,
    ) -> None:
        if observation is None:
            return
        try:
            kwargs: dict[str, Any] = {"output": output or {}}
            if level is not None:
                kwargs["level"] = level
            if usage is not None:
                kwargs["usage"] = usage
            observation.end(**kwargs)
        except Exception as exc:
            logger.warning(
                "Langfuse agent end gagal (%s).", type(exc).__name__
            )

    def _is_non_neg_int(val: Any) -> bool:
        return isinstance(val, int) and not isinstance(val, bool) and val >= 0

    def _extract_ollama_usage(data: dict) -> dict | None:
        if not isinstance(data, dict):
            return None
        prompt = data.get("prompt_eval_count")
        output = data.get("eval_count")
        has_prompt = _is_non_neg_int(prompt)
        has_output = _is_non_neg_int(output)
        if not (has_prompt or has_output):
            return None
        usage: dict[str, Any] = {"unit": "TOKENS"}
        if has_prompt:
            usage["input"] = prompt
        if has_output:
            usage["output"] = output
        if has_prompt and has_output:
            usage["total"] = prompt + output
        return usage

    def _extract_gemini_usage(data: dict) -> dict | None:
        if not isinstance(data, dict):
            return None
        meta = data.get("usageMetadata")
        if not isinstance(meta, dict):
            return None
        prompt = meta.get("promptTokenCount")
        output = meta.get("candidatesTokenCount")
        total = meta.get("totalTokenCount")
        has_prompt = _is_non_neg_int(prompt)
        has_output = _is_non_neg_int(output)
        has_total = _is_non_neg_int(total)
        if not (has_prompt or has_output or has_total):
            return None
        usage: dict[str, Any] = {"unit": "TOKENS"}
        if has_prompt:
            usage["input"] = prompt
        if has_output:
            usage["output"] = output
        if has_total:
            usage["total"] = total
        elif has_prompt and has_output:
            usage["total"] = prompt + output
        return usage

    # --- Provider: Ollama ---
    def call_ollama(
        messages: list[dict],
        tools: list[dict] | None,
        usage_out: dict | None = None,
    ) -> dict:
        # Pesan tool di state membawa field name untuk Gemini; Ollama
        # cukup menerima role+content.
        clean = [
            {k: v for k, v in m.items() if k in ("role", "content", "tool_calls")}
            for m in messages
        ]
        payload: dict[str, Any] = {
            "model": model,
            "messages": clean,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                # Konteks dibatasi supaya agent lokal tidak menekan
                # memori WSL; SOP top-3 + komentar top-5 muat di sini.
                "num_ctx": 4096,
            },
        }
        if tools:
            payload["tools"] = tools
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{ollama_base_url.rstrip('/')}/api/chat", json=payload
            )
            response.raise_for_status()
            data = response.json()
            if usage_out is not None:
                usage = _extract_ollama_usage(data)
                if usage:
                    usage_out.update(usage)
                else:
                    logger.info(
                        "Agent Ollama /api/chat (%s) tidak mengembalikan eval_count.",
                        model,
                    )
            return data.get("message") or {}

    # --- Provider: Gemini function calling ---
    def gemini_contents(messages: list[dict]) -> tuple[list[dict], list[str]]:
        system_parts: list[str] = []
        contents: list[dict] = []
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if role == "system":
                if content:
                    system_parts.append(content)
                continue
            if role == "assistant":
                parts: list[dict] = []
                if content:
                    parts.append({"text": content})
                for call in m.get("tool_calls") or []:
                    name, arguments = _tool_call_parts(call)
                    part: dict[str, Any] = {
                        "functionCall": {"name": name, "args": arguments}
                    }
                    if isinstance(call, dict) and call.get(
                        "thought_signature"
                    ):
                        part["thoughtSignature"] = call["thought_signature"]
                    parts.append(part)
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue
            if role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": m.get("name") or "cari_sop_insiden",
                                    "response": {"result": content},
                                }
                            }
                        ],
                    }
                )
                continue
            if content:
                contents.append(
                    {"role": "user", "parts": [{"text": content}]}
                )
        if not contents:
            contents = [{"role": "user", "parts": [{"text": ""}]}]
        return contents, system_parts

    def call_gemini(
        messages: list[dict],
        tools: list[dict] | None,
        usage_out: dict | None = None,
    ) -> dict:
        if not gemini_api_key:
            raise AgentProviderError(
                "Model Gemini dipilih untuk agent tetapi GEMINI_API_KEY "
                "belum diatur di .env. Isi key lalu restart container "
                "api, atau ganti model ke Ollama lokal.",
                status_code=503,
            )
        contents, system_parts = gemini_contents(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["function"]["name"],
                            "description": t["function"]["description"],
                            "parameters": t["function"]["parameters"],
                        }
                        for t in tools
                    ]
                }
            ]
            payload["toolConfig"] = {
                "functionCallingConfig": {"mode": "AUTO"}
            }
        url = f"{gemini_base_url.rstrip('/')}/models/{model}:generateContent"
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    url,
                    json=payload,
                    headers={
                        "x-goog-api-key": gemini_api_key,
                        "Content-Type": "application/json",
                    },
                )
        except httpx.RequestError as exc:
            raise AgentProviderError(
                "Tidak dapat terhubung ke Gemini API "
                f"({type(exc).__name__}). Periksa koneksi internet "
                "laptop, atau ganti model ke Ollama lokal.",
                status_code=503,
            ) from exc
        if response.status_code != 200:
            detail = ""
            try:
                detail = str(
                    response.json().get("error", {}).get("message", "")
                )
            except Exception:
                detail = ""
            if gemini_api_key and gemini_api_key in detail:
                detail = detail.replace(gemini_api_key, "[disembunyikan]")
            raise AgentProviderError(
                f"Gemini API error untuk agent (HTTP "
                f"{response.status_code})."
                + (f" Detail: {detail[:300]}" if detail else "")
                + " Coba lagi atau ganti model ke Ollama lokal.",
                status_code=502,
            )
        data = response.json()
        if usage_out is not None:
            usage = _extract_gemini_usage(data)
            if usage:
                usage_out.update(usage)
            else:
                logger.info(
                    "Agent Gemini generateContent (%s) tidak mengembalikan usageMetadata.",
                    model,
                )
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for candidate in data.get("candidates", []) or []:
            for part in (candidate.get("content", {}) or {}).get("parts", []) or []:
                if part.get("text"):
                    text_parts.append(part["text"])
                function_call = part.get("functionCall") or {}
                if function_call.get("name"):
                    call_entry: dict[str, Any] = {
                        "function": {
                            "name": function_call["name"],
                            "arguments": function_call.get("args") or {},
                        }
                    }
                    # Model Gemini thinking mewajibkan thought_signature
                    # dikirim balik persis di part functionCall saat
                    # riwayat diteruskan; tanpa itu API menolak HTTP 400.
                    if part.get("thoughtSignature"):
                        call_entry["thought_signature"] = part[
                            "thoughtSignature"
                        ]
                    tool_calls.append(call_entry)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        return message

    def call_model_provider(
        messages: list[dict], tools: list[dict] | None
    ) -> dict:
        generation = lf_generation(messages)
        call_usage: dict[str, Any] = {}
        try:
            if chat_client is not None:
                message = chat_client(messages=messages, tools=tools)
            elif provider == "gemini":
                message = call_gemini(messages, tools, usage_out=call_usage)
            else:
                message = call_ollama(messages, tools, usage_out=call_usage)
        except Exception as exc:
            lf_end(
                generation,
                output={"error": type(exc).__name__},
                level="ERROR",
            )
            raise
        normalized = {
            "role": message.get("role") or "assistant",
            "content": message.get("content") or "",
        }
        if message.get("tool_calls"):
            normalized["tool_calls"] = message["tool_calls"]
        lf_end(
            generation,
            output={
                "reply": normalized["content"],
                "tool_calls": [
                    _tool_call_parts(c)[0]
                    for c in normalized.get("tool_calls") or []
                ],
            },
            usage=call_usage or None,
        )
        return normalized

    def call_model(state: AgentState) -> dict:
        response_message = call_model_provider(
            state["messages"], tools=tools_schema
        )
        return {"messages": [response_message]}

    def force_answer(state: AgentState) -> dict:
        instruction = {
            "role": "system",
            "content": (
                "Batas putaran tool sudah tercapai. Jangan memanggil tool lagi. "
                "Susun jawaban final sekarang hanya dari hasil tool yang sudah "
                "ada di percakapan. Bila hasil tool tidak menjawab pertanyaan, "
                "katakan jujur bahwa dokumen yang tersedia tidak memuat "
                "jawabannya; jangan mengarang."
            ),
        }
        # Buang pesan assistant terakhir yang membawa tool_calls tak dieksekusi
        # (pemicu batas MAX_TOOL_ROUNDS) agar riwayat tetap berakhir pada hasil
        # tool/user; Gemini menolak request yang berakhir pada giliran model
        # dengan HTTP 400.
        base_messages = list(state["messages"])
        while (
            base_messages
            and base_messages[-1].get("role") == "assistant"
            and base_messages[-1].get("tool_calls")
        ):
            base_messages.pop()
        response_message = call_model_provider(
            [*base_messages, instruction], tools=None
        )
        # force_answer tidak boleh mengembalikan tool_calls ke state; graph
        # berhenti sesudah node ini apa pun isi respons model.
        response_message.pop("tool_calls", None)
        return {
            "messages": [response_message],
            "force_answer_used": True,
        }

    def refuse_deterministic(state: AgentState) -> dict:
        """Gerbang relevansi gagal: berhenti tanpa generation tambahan."""
        span = lf_span(
            "agent_deterministic_refusal",
            {"query": _latest_user_query(state.get("messages", []))},
        )
        text = refusal_text or (
            "Maaf, informasi tersebut tidak ada di dokumen/referensi "
            "yang tersedia di S.O.N.A.R, jadi saya tidak bisa "
            "menjawabnya dalam mode agent."
        )
        lf_end(
            span,
            output={
                "deterministic_refusal": True,
                "generation_called": False,
            },
        )
        return {
            "messages": [{"role": "assistant", "content": text}],
            "deterministic_refusal": True,
        }

    def refuse_out_of_domain(state: AgentState) -> dict:
        """Model menjawab tanpa tool untuk pertanyaan non-sapaan: tolak deterministik."""
        span = lf_span(
            "agent_out_of_domain_refusal",
            {"query": _latest_user_query(state.get("messages", []))},
        )
        lf_end(
            span,
            output={
                "deterministic_refusal": True,
                "reason": "no_tool_non_greeting",
            },
        )
        return {
            "messages": [
                {"role": "assistant", "content": OUT_OF_DOMAIN_REFUSAL_TEXT}
            ],
            "deterministic_refusal": True,
        }

    def await_confirmation(state: AgentState) -> dict:
        """Berhenti segera setelah pending_action dibuat; tidak memanggil model lagi."""
        pending = state.get("pending_action") or {}
        label = pending.get("label") or "Aksi Data Operasional"
        summary = pending.get("summary") or ""
        text = (
            f"Usulan **{label}** sudah disiapkan dan **menunggu persetujuan Anda** "
            f"(belum ada perubahan pada database).\n\n"
            f"{summary}\n\n"
            f"Silakan klik **Setuju** pada kartu konfirmasi di bawah untuk mengeksekusi, "
            f"atau **Batal** untuk membatalkan."
        )
        return {"messages": [{"role": "assistant", "content": text}]}

    def refuse_rbac(state: AgentState) -> dict:
        """Penolakan RBAC deterministik: tool tidak dieksekusi, tanpa generation tambahan."""
        msg = (
            state.get("rbac_denied_message")
            or "Akses ditolak: role Anda tidak berwenang mengakses tool tersebut."
        )
        return {
            "messages": [{"role": "assistant", "content": msg}],
            "deterministic_refusal": True,
        }

    def call_tool(state: AgentState) -> dict:
        last_message = state["messages"][-1] if state.get("messages") else {}
        tool_calls = last_message.get("tool_calls") or []
        fallback_query = _latest_user_query(state.get("messages", []))
        role = str(state.get("role") or "").strip()
        seen = {
            str(q).strip().lower()
            for q in state.get("seen_tool_queries") or []
        }

        tool_messages: list[dict] = []
        called_tools: list[str] = []
        tool_events: list[dict] = []
        new_seen: list[str] = []
        pending_action_out: dict | None = state.get("pending_action")
        rbac_denied_message_out: str = str(state.get("rbac_denied_message") or "")

        for call in tool_calls:
            name, arguments = _tool_call_parts(call)
            called_tools.append(name)

            # Modul 27 (Tahap B): RBAC ditegakkan saat eksekusi (deny-by-default).
            # Tool yang ditolak TIDAK pernah dieksekusi sama sekali.
            if not is_tool_allowed(role, name):
                role_label = ROLE_LABELS.get(role, role or "tidak terautentikasi")
                if name == "query_data_operasional":
                    content = (
                        f"Akses ditolak: role Anda ({role_label}) tidak berwenang "
                        "mengakses data operasional. Hubungi supervisor jika akses "
                        "ini seharusnya diizinkan."
                    )
                elif name == "kelola_data_operasional":
                    content = (
                        f"Akses ditolak: role Anda ({role_label}) tidak berwenang "
                        "menambah, mengubah, atau menghapus data operasional. "
                        "Hanya Supervisor Insiden yang dapat mengajukan perubahan data."
                    )
                else:
                    content = (
                        f"Akses ditolak: role Anda ({role_label}) tidak berwenang "
                        f"menjalankan tool '{name}'."
                    )
                rbac_denied_message_out = content
                span = lf_span(
                    f"agent_tool_rbac_denied:{name}",
                    {"role": role or "unauthenticated", "tool": name},
                )
                lf_end(
                    span,
                    output={"allowed": False, "error": "rbac_denied"},
                    level="WARNING",
                )
                event = {
                    "name": name,
                    "ok": False,
                    "allowed": False,
                    "error": "rbac_denied",
                }
            elif name == "cari_sop_insiden":
                raw_query = arguments.get("query")
                query = raw_query.strip() if isinstance(raw_query, str) else ""
                argument_repaired = not bool(query)
                if argument_repaired:
                    query = fallback_query
                seen_key = f"cari_sop_insiden:{query.strip().lower()}"
                if seen_key in seen:
                    # Anti-loop: query yang sama tidak dicari ulang.
                    content = (
                        "Pencarian yang sama sudah dilakukan sebelumnya "
                        "dan hasilnya sudah ada di percakapan ini. "
                        "Jangan memanggil tool lagi; susun jawaban final "
                        "dari hasil pencarian sebelumnya."
                    )
                    event = {
                        "name": "cari_sop_insiden",
                        "ok": True,
                        "query": query,
                        "argument_repaired": argument_repaired,
                        "duplicate": True,
                    }
                else:
                    seen.add(seen_key)
                    new_seen.append(seen_key)
                    span = lf_span(
                        "agent_tool:cari_sop_insiden",
                        {"query": query, "arguments": arguments},
                    )
                    try:
                        result = cari_sop_insiden(
                            query,
                            retrieve_context=retrieve_context,
                            format_context=format_context,
                            gate_evaluator=gate_evaluator,
                            fallback_query=fallback_query,
                            trace=span,
                        )
                        content = result["content"]
                        event = {
                            "name": "cari_sop_insiden",
                            "ok": True,
                            "query": query,
                            "argument_repaired": argument_repaired,
                            "sop_count": result["sop_count"],
                            "comment_count": result["comment_count"],
                            "candidate_count": result["candidate_count"],
                            "documents": result["documents"],
                            "retrieval": result["retrieval"],
                            "gate_passed": result["gate_passed"],
                            "gate_reason": result["gate_reason"],
                            "top_rerank_score": result["top_rerank_score"],
                            "queries_tried": result["queries_tried"],
                            "retry_used": result["retry_used"],
                        }
                        lf_end(
                            span,
                            output={
                                "sop_count": result["sop_count"],
                                "comment_count": result["comment_count"],
                                "candidate_count": result["candidate_count"],
                                "gate_passed": result["gate_passed"],
                                "gate_reason": result["gate_reason"],
                                "top_rerank_score": result["top_rerank_score"],
                                "queries_tried": result["queries_tried"],
                                "documents": result["documents"],
                            },
                        )
                    except Exception as exc:  # tool tidak boleh membuat endpoint 500
                        logger.exception(
                            "Tool cari_sop_insiden gagal: %s", exc
                        )
                        content = (
                            "Pencarian SOP/komentar gagal diakses saat ini. "
                            "Katakan jujur bahwa data insiden yang relevan tidak "
                            "dapat diambil; jangan mengarang akar masalah atau isi SOP."
                        )
                        event = {
                            "name": "cari_sop_insiden",
                            "ok": False,
                            "query": query,
                            "argument_repaired": argument_repaired,
                            "error": type(exc).__name__,
                        }
                        lf_end(span, output={"error": type(exc).__name__})
            elif name == "query_data_operasional":
                canonical_args = json.dumps(
                    arguments, sort_keys=True, ensure_ascii=False
                ).lower()
                seen_key = f"query_data_operasional:{canonical_args}"
                if seen_key in seen:
                    content = (
                        "Query data operasional yang sama sudah dijalankan "
                        "sebelumnya dan hasilnya sudah ada di percakapan ini. "
                        "Jangan memanggil tool lagi; susun jawaban final "
                        "dari hasil query sebelumnya."
                    )
                    event = {
                        "name": "query_data_operasional",
                        "ok": True,
                        "arguments": arguments,
                        "duplicate": True,
                    }
                else:
                    seen.add(seen_key)
                    new_seen.append(seen_key)
                    span = lf_span(
                        "agent_tool:query_data_operasional",
                        {"arguments": arguments},
                    )
                    try:
                        content = query_data_operasional(
                            allowed_topics=registered_topics, **arguments
                        )
                        event = {
                            "name": "query_data_operasional",
                            "ok": True,
                            "arguments": arguments,
                            "result_preview": content[:300],
                        }
                        lf_end(
                            span,
                            output={
                                "tabel": arguments.get("tabel"),
                                "mode": arguments.get("mode"),
                                "result": content[:300],
                            },
                        )
                    except (TypeError, KeyError, ValueError) as exc:
                        content = (
                            f"Tool 'query_data_operasional' dipanggil dengan "
                            f"argumen tidak lengkap atau tidak valid ({exc}). "
                            "Gunakan parameter valid: tabel ('insiden' atau "
                            "'komentar_terklasifikasi') dan mode ('hitung_per_status', "
                            "'hitung_per_platform', 'hitung_jumlah', 'daftar_terbaru')."
                        )
                        event = {
                            "name": "query_data_operasional",
                            "ok": False,
                            "arguments": arguments,
                            "error": type(exc).__name__,
                        }
                        lf_end(
                            span,
                            output={
                                "error": type(exc).__name__,
                                "result": content[:300],
                            },
                        )
                    except Exception as exc:  # tool tidak boleh membuat endpoint 500
                        logger.exception(
                            "Tool query_data_operasional gagal: %s", exc
                        )
                        content = (
                            "Database operasional gagal diakses saat ini. "
                            "Katakan jujur bahwa data operasional tidak dapat "
                            "diambil; jangan mengarang angka."
                        )
                        event = {
                            "name": "query_data_operasional",
                            "ok": False,
                            "arguments": arguments,
                            "error": type(exc).__name__,
                        }
                        lf_end(span, output={"error": type(exc).__name__})
            elif name == "kelola_data_operasional":
                canonical_args = json.dumps(
                    arguments, sort_keys=True, ensure_ascii=False
                ).lower()
                seen_key = f"kelola_data_operasional:{canonical_args}"
                if seen_key in seen:
                    content = (
                        "Usulan aksi data operasional yang sama sudah diajukan. "
                        "Jangan memanggil tool lagi."
                    )
                    event = {
                        "name": "kelola_data_operasional",
                        "ok": True,
                        "arguments": arguments,
                        "duplicate": True,
                    }
                else:
                    seen.add(seen_key)
                    new_seen.append(seen_key)
                    span = lf_span(
                        "agent_tool:kelola_data_operasional",
                        {
                            "aksi": arguments.get("aksi"),
                            "id": arguments.get("id"),
                        },
                    )
                    try:
                        crud_res = prepare_crud_action(
                            user_query=fallback_query,
                            allowed_topics=registered_topics,
                            **arguments,
                        )
                        if crud_res.get("ok") and crud_res.get("pending_action"):
                            pending_action_out = crud_res["pending_action"]
                            content = (
                                "Usulan aksi berhasil disiapkan dan menunggu "
                                "persetujuan pengguna di UI:\n"
                                + str(crud_res.get("message") or "")
                            )
                            event = {
                                "name": "kelola_data_operasional",
                                "ok": True,
                                "aksi": pending_action_out.get("aksi"),
                                "tabel": pending_action_out.get("tabel"),
                                "record_id": pending_action_out.get("record_id"),
                                "action_id": pending_action_out.get("action_id"),
                                "pending_action_created": True,
                            }
                            lf_end(
                                span,
                                output={
                                    "pending_action_created": True,
                                    "action_id": pending_action_out.get("action_id"),
                                    "aksi": pending_action_out.get("aksi"),
                                    "tabel": pending_action_out.get("tabel"),
                                    "record_id": pending_action_out.get("record_id"),
                                },
                            )
                        else:
                            content = str(
                                crud_res.get("message")
                                or "Usulan aksi data operasional tidak dapat diproses."
                            )
                            event = {
                                "name": "kelola_data_operasional",
                                "ok": False,
                                "error": crud_res.get("error") or "validation_failed",
                                "not_found": bool(crud_res.get("not_found")),
                            }
                            lf_end(
                                span,
                                output={
                                    "pending_action_created": False,
                                    "error": event["error"],
                                    "not_found": event["not_found"],
                                },
                            )
                    except TypeError as exc:
                        content = (
                            f"Argumen tool 'kelola_data_operasional' tidak valid ({exc}). "
                            "Gunakan hanya parameter yang ada pada skema tool."
                        )
                        event = {
                            "name": "kelola_data_operasional",
                            "ok": False,
                            "error": "TypeError",
                        }
                        lf_end(span, output={"error": "TypeError"})
                    except Exception as exc:
                        logger.exception(
                            "Tool kelola_data_operasional gagal: %s", exc
                        )
                        content = (
                            "Gagal menyiapkan usulan aksi data operasional saat ini."
                        )
                        event = {
                            "name": "kelola_data_operasional",
                            "ok": False,
                            "error": type(exc).__name__,
                        }
                        lf_end(span, output={"error": type(exc).__name__})
            else:
                content = (
                    f"Tool '{name}' tidak dikenal dan tidak dijalankan. "
                    "Gunakan hanya tool yang tersedia atau jawab jujur "
                    "bahwa informasi tidak tersedia."
                )
                event = {
                    "name": name,
                    "ok": False,
                    "error": "unknown_tool",
                    "arguments": arguments,
                }

            tool_msg: dict[str, Any] = {
                "role": "tool",
                "name": name,
                "content": content,
            }
            if isinstance(call, dict) and call.get("id"):
                tool_msg["tool_call_id"] = call.get("id")
            tool_messages.append(tool_msg)
            tool_events.append(event)

        return {
            "messages": tool_messages,
            "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
            "called_tools": called_tools,
            "tool_events": tool_events,
            "seen_tool_queries": new_seen,
            "pending_action": pending_action_out,
            "rbac_denied_message": rbac_denied_message_out,
        }

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1] if state.get("messages") else {}
        if not last_message.get("tool_calls"):
            if int(state.get("tool_rounds") or 0) > 0:
                return END
            if _is_pure_greeting(_latest_user_query(state.get("messages", []))):
                return END
            return "refuse_out_of_domain"
        if int(state.get("tool_rounds") or 0) >= max_rounds:
            return "force_answer"
        return "call_tool"

    def after_tool(state: AgentState) -> str:
        events = state.get("tool_events") or []
        if not events:
            return "call_model"
        last = events[-1]
        if last.get("error") == "rbac_denied":
            return "refuse_rbac"
        if last.get("ok") and last.get("pending_action_created"):
            return "await_confirmation"
        if last.get("ok") and last.get("duplicate"):
            return "force_answer"
        if last.get("name") == "cari_sop_insiden" and last.get("ok"):
            if last.get("gate_passed") is False:
                return "refuse_deterministic"
        return "call_model"

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("call_tool", call_tool)
    graph.add_node("force_answer", force_answer)
    graph.add_node("refuse_deterministic", refuse_deterministic)
    graph.add_node("refuse_out_of_domain", refuse_out_of_domain)
    graph.add_node("refuse_rbac", refuse_rbac)
    graph.add_node("await_confirmation", await_confirmation)
    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        should_continue,
        {
            "call_tool": "call_tool",
            "force_answer": "force_answer",
            "refuse_out_of_domain": "refuse_out_of_domain",
            END: END,
        },
    )
    graph.add_conditional_edges(
        "call_tool",
        after_tool,
        {
            "call_model": "call_model",
            "force_answer": "force_answer",
            "refuse_deterministic": "refuse_deterministic",
            "refuse_rbac": "refuse_rbac",
            "await_confirmation": "await_confirmation",
        },
    )
    graph.add_edge("force_answer", END)
    graph.add_edge("refuse_deterministic", END)
    graph.add_edge("refuse_out_of_domain", END)
    graph.add_edge("refuse_rbac", END)
    graph.add_edge("await_confirmation", END)
    return graph.compile()
