"""Agent LangGraph S.O.N.A.R (Modul 24).

Graph:
    call_model -> (ada tool_calls?) -> call_tool
               -> (tidak ada)      -> END
               -> (batas putaran)  -> force_answer -> END
    call_tool  -> call_model                       (gerbang lolos)
               -> refuse_deterministic -> END     (gerbang gagal)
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
from typing import Annotated, Any, Callable, TypedDict

import httpx
from langgraph.graph import END, StateGraph

from app.tools.rag_tool import RAG_TOOL_SCHEMA, cari_sop_insiden

logger = logging.getLogger(__name__)


class AgentProviderError(RuntimeError):
    """Error provider model agent dengan pesan aman untuk UI/log."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _env_max_tool_rounds() -> int:
    """Baca AGENT_MAX_TOOL_ROUNDS dengan fallback aman."""
    raw = os.environ.get("AGENT_MAX_TOOL_ROUNDS", "3")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "AGENT_MAX_TOOL_ROUNDS=%r tidak valid; memakai default 3.", raw
        )
        return 3
    return max(0, min(value, 10))


DEFAULT_MAX_TOOL_ROUNDS = _env_max_tool_rounds()

SYSTEM_PROMPT_AGENT = """Anda adalah S.O.N.A.R AI, asisten analis media sosial dan komunikasi publik profesional. Berikan jawaban yang jelas, solutif, analitis, dan ramah menggunakan bahasa Indonesia yang baik.

Anda memiliki tool cari_sop_insiden untuk mencari SOP resmi dan komentar media sosial yang relevan.

Aturan tool (WAJIB):
- Untuk pertanyaan tentang insiden, SOP, aturan, prosedur, SLA, ambang eskalasi, langkah penanganan, QRIS, keluhan aplikasi, atau analisis akar masalah, Anda WAJIB memanggil cari_sop_insiden sebelum menjawab. Jangan menjawab prosedur atau fakta insiden dari ingatan.
- Untuk sapaan dan pertanyaan umum yang jelas di luar domain insiden/SOP, jawab langsung tanpa tool.
- Tool ini bukan database operasional. Bila pertanyaan meminta angka/status spesifik dari database, katakan jujur bahwa akses data operasional lewat agent belum tersedia; jangan mengarang angka.

Aturan grounding sesudah tool berjalan (WAJIB):
- Jawab HANYA berdasarkan hasil tool untuk fakta insiden/SOP. Jangan menambahkan fakta, angka, atau langkah yang tidak ada di hasil tool.
- Setiap fakta penting harus bisa ditelusuri ke sumbernya; sebutkan label [source] dari hasil tool.
- Jawablah dari hasil tool: cari angka, langkah, atau pernyataan yang menjawab pertanyaan. Hanya bila setelah memeriksa seluruh hasil tool tidak ada bagian yang menjawab, katakan jujur bahwa dokumen yang tersedia tidak memuat jawaban atas pertanyaan ini.
- Komentar media sosial adalah bukti netizen, bukan SOP resmi. Bedakan dengan jelas antara apa kata SOP dan apa kata komentar.
- Bila SOP dan komentar bertentangan, utamakan SOP dan sebutkan perbedaannya.
- Jangan mengarang akar masalah, penyebab, atau solusi.
"""


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    tool_rounds: int
    called_tools: Annotated[list[str], operator.add]
    tool_events: Annotated[list[dict], operator.add]
    seen_tool_queries: Annotated[list[str], operator.add]
    force_answer_used: bool
    deterministic_refusal: bool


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
    tools_schema = [RAG_TOOL_SCHEMA]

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

    def lf_end(observation, output: dict | None = None) -> None:
        if observation is None:
            return
        try:
            observation.end(output=output or {})
        except Exception as exc:
            logger.warning(
                "Langfuse agent end gagal (%s).", type(exc).__name__
            )

    # --- Provider: Ollama ---
    def call_ollama(messages: list[dict], tools: list[dict] | None) -> dict:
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
            return response.json().get("message") or {}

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

    def call_gemini(messages: list[dict], tools: list[dict] | None) -> dict:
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
        try:
            if chat_client is not None:
                message = chat_client(messages=messages, tools=tools)
            elif provider == "gemini":
                message = call_gemini(messages, tools)
            else:
                message = call_ollama(messages, tools)
        except Exception as exc:
            lf_end(
                generation,
                output={"error": type(exc).__name__},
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
        response_message = call_model_provider(
            [*state["messages"], instruction], tools=None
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

    def call_tool(state: AgentState) -> dict:
        last_message = state["messages"][-1] if state.get("messages") else {}
        tool_calls = last_message.get("tool_calls") or []
        fallback_query = _latest_user_query(state.get("messages", []))
        seen = {
            str(q).strip().lower()
            for q in state.get("seen_tool_queries") or []
        }

        tool_messages: list[dict] = []
        called_tools: list[str] = []
        tool_events: list[dict] = []
        new_seen: list[str] = []

        for call in tool_calls:
            name, arguments = _tool_call_parts(call)
            called_tools.append(name)

            if name != "cari_sop_insiden":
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
            else:
                raw_query = arguments.get("query")
                query = raw_query.strip() if isinstance(raw_query, str) else ""
                argument_repaired = not bool(query)
                if argument_repaired:
                    query = fallback_query
                seen_key = query.strip().lower()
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

            tool_messages.append(
                {"role": "tool", "name": name, "content": content}
            )
            tool_events.append(event)

        return {
            "messages": tool_messages,
            "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
            "called_tools": called_tools,
            "tool_events": tool_events,
            "seen_tool_queries": new_seen,
        }

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1] if state.get("messages") else {}
        if not last_message.get("tool_calls"):
            return END
        if int(state.get("tool_rounds") or 0) >= max_rounds:
            return "force_answer"
        return "call_tool"

    def after_tool(state: AgentState) -> str:
        events = state.get("tool_events") or []
        if not events:
            return "call_model"
        last = events[-1]
        if last.get("name") == "cari_sop_insiden" and last.get("ok"):
            if last.get("duplicate"):
                return "force_answer"
            if last.get("gate_passed") is False:
                return "refuse_deterministic"
        return "call_model"

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("call_tool", call_tool)
    graph.add_node("force_answer", force_answer)
    graph.add_node("refuse_deterministic", refuse_deterministic)
    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        should_continue,
        {"call_tool": "call_tool", "force_answer": "force_answer", END: END},
    )
    graph.add_conditional_edges(
        "call_tool",
        after_tool,
        {
            "call_model": "call_model",
            "force_answer": "force_answer",
            "refuse_deterministic": "refuse_deterministic",
        },
    )
    graph.add_edge("force_answer", END)
    graph.add_edge("refuse_deterministic", END)
    return graph.compile()
