"""Agent LangGraph S.O.N.A.R (Modul 24).

Graph minimal:
    call_model -> (ada tool_calls?) -> call_tool -> call_model
               -> (tidak ada)      -> END
               -> (batas putaran)  -> force_answer -> END

Model tetap Ollama llama3.2:3b lokal. Ollama hanya memutuskan tool dan
argumennya; eksekusi tool dilakukan kode aplikasi di node call_tool.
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
    force_answer_used: bool


def _parse_arguments(raw: Any) -> dict:
    """Normalisasi argumen tool dari Ollama menjadi dict.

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


def build_agent(
    *,
    ollama_base_url: str,
    model: str,
    retrieve_context: Callable[..., list[dict]],
    format_context: Callable[[list[dict]], str],
    temperature: float = 0.2,
    max_tokens: int = 512,
    timeout: float = 180.0,
    max_tool_rounds: int | None = None,
    chat_client: Callable[..., dict] | None = None,
):
    """Bangun graph agent dengan dependensi yang disuntikkan dari app.main.

    ``chat_client`` hanya untuk pengujian unit; produksi memakai Ollama
    /api/chat langsung dari modul ini.
    """
    max_rounds = (
        DEFAULT_MAX_TOOL_ROUNDS
        if max_tool_rounds is None
        else max(0, min(int(max_tool_rounds), 10))
    )
    tools_schema = [RAG_TOOL_SCHEMA]

    def call_ollama(messages: list[dict], tools: list[dict] | None = None) -> dict:
        if chat_client is not None:
            message = chat_client(messages=messages, tools=tools)
        else:
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            }
            if tools:
                payload["tools"] = tools
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    f"{ollama_base_url.rstrip('/')}/api/chat", json=payload
                )
                response.raise_for_status()
                message = response.json().get("message") or {}

        normalized = {
            "role": message.get("role") or "assistant",
            "content": message.get("content") or "",
        }
        if message.get("tool_calls"):
            normalized["tool_calls"] = message["tool_calls"]
        return normalized

    def call_model(state: AgentState) -> dict:
        response_message = call_ollama(state["messages"], tools=tools_schema)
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
        response_message = call_ollama(
            [*state["messages"], instruction], tools=None
        )
        # force_answer tidak boleh mengembalikan tool_calls ke state; graph
        # berhenti sesudah node ini apa pun isi respons model.
        response_message.pop("tool_calls", None)
        return {
            "messages": [response_message],
            "force_answer_used": True,
        }

    def call_tool(state: AgentState) -> dict:
        last_message = state["messages"][-1] if state.get("messages") else {}
        tool_calls = last_message.get("tool_calls") or []
        fallback_query = _latest_user_query(state.get("messages", []))

        tool_messages: list[dict] = []
        called_tools: list[str] = []
        tool_events: list[dict] = []

        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = function.get("name") or call.get("name") or "unknown"
            arguments = _parse_arguments(
                function.get("arguments", call.get("arguments", {}))
            )
            called_tools.append(str(name))

            if name != "cari_sop_insiden":
                content = (
                    f"Tool '{name}' tidak dikenal dan tidak dijalankan. "
                    "Gunakan hanya tool yang tersedia atau jawab jujur "
                    "bahwa informasi tidak tersedia."
                )
                event = {
                    "name": str(name),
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
                try:
                    result = cari_sop_insiden(
                        query,
                        retrieve_context=retrieve_context,
                        format_context=format_context,
                    )
                    content = result["content"]
                    event = {
                        "name": "cari_sop_insiden",
                        "ok": True,
                        "query": query,
                        "argument_repaired": argument_repaired,
                        "sop_count": result["sop_count"],
                        "comment_count": result["comment_count"],
                        "documents": result["documents"],
                        "retrieval": result["retrieval"],
                    }
                except Exception as exc:  # tool tidak boleh membuat endpoint 500
                    logger.exception("Tool cari_sop_insiden gagal: %s", exc)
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

            tool_messages.append({"role": "tool", "content": content})
            tool_events.append(event)

        return {
            "messages": tool_messages,
            "tool_rounds": int(state.get("tool_rounds") or 0) + 1,
            "called_tools": called_tools,
            "tool_events": tool_events,
        }

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1] if state.get("messages") else {}
        if not last_message.get("tool_calls"):
            return END
        if int(state.get("tool_rounds") or 0) >= max_rounds:
            return "force_answer"
        return "call_tool"

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("call_tool", call_tool)
    graph.add_node("force_answer", force_answer)
    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        should_continue,
        {"call_tool": "call_tool", "force_answer": "force_answer", END: END},
    )
    graph.add_edge("call_tool", "call_model")
    graph.add_edge("force_answer", END)
    return graph.compile()
