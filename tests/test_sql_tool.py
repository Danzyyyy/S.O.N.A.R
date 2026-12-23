"""Unit tests untuk SQL tool data operasional (Modul 25) dan integrasinya di agent."""

from unittest.mock import MagicMock, patch

from app.agent import SYSTEM_PROMPT_AGENT, build_agent
from app.tools.sql_tool import (
    ALLOWED_MODES,
    ALLOWED_PLATFORM,
    ALLOWED_SENTIMEN,
    ALLOWED_STATUS,
    ALLOWED_TABLES,
    ALLOWED_TOPIK,
    SQL_TOOL_SCHEMA,
    _MAX_OUTPUT_CHARS,
    _MAX_ROWS,
    query_data_operasional,
)


class _DummyCursor:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=()):
        self.executed.append((sql, params))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _DummyConn:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self._cursor


def test_schema_has_strict_enums():
    props = SQL_TOOL_SCHEMA["function"]["parameters"]["properties"]
    assert set(props["tabel"]["enum"]) == set(ALLOWED_TABLES)
    assert set(props["mode"]["enum"]) == set(ALLOWED_MODES)
    assert set(props["status_penanganan"]["enum"]) == set(ALLOWED_STATUS)
    assert set(props["sentimen"]["enum"]) == set(ALLOWED_SENTIMEN)
    assert set(props["topik"]["enum"]) == set(ALLOWED_TOPIK)
    assert set(props["platform"]["enum"]) == set(ALLOWED_PLATFORM)
    assert SQL_TOOL_SCHEMA["function"]["parameters"]["required"] == ["tabel", "mode"]


def test_whitelist_rejects_invalid_inputs_without_opening_db():
    with patch("app.tools.sql_tool.get_connection") as mock_conn:
        out1 = query_data_operasional(tabel="pg_tables", mode="hitung_jumlah")
        out2 = query_data_operasional(
            tabel="insiden; DROP TABLE insiden;--", mode="hitung_jumlah"
        )
        out3 = query_data_operasional(tabel="insiden", mode="raw_sql")
        out4 = query_data_operasional(
            tabel="insiden", mode="hitung_per_status", status_penanganan="dibatalkan"
        )
        out5 = query_data_operasional(
            tabel="komentar_terklasifikasi",
            mode="hitung_jumlah",
            sentimen="marah",
        )
        out6 = query_data_operasional(
            tabel="insiden", mode="hitung_jumlah", topik="politik"
        )
        out7 = query_data_operasional(
            tabel="insiden", mode="hitung_jumlah", platform="Telegram"
        )
        out8 = query_data_operasional(
            tabel="komentar_terklasifikasi", mode="hitung_per_status"
        )
        out9 = query_data_operasional(
            tabel="komentar_terklasifikasi",
            mode="hitung_jumlah",
            status_penanganan="baru",
        )
        out10 = query_data_operasional(
            tabel="insiden", mode="daftar_terbaru", limit="5; DROP TABLE insiden"
        )

        mock_conn.assert_not_called()

    assert "tidak dikenal atau tidak diizinkan" in out1
    assert "tidak dikenal atau tidak diizinkan" in out2
    assert "tidak dikenal atau tidak diizinkan" in out3
    assert "di luar whitelist" in out4
    assert "di luar whitelist" in out5
    assert "di luar whitelist" in out6
    assert "di luar whitelist" in out7
    assert "hanya berlaku untuk tabel 'insiden'" in out8
    assert "hanya berlaku untuk tabel 'insiden'" in out9
    assert "bilangan bulat" in out10


def test_parameterized_query_and_limit_clamping():
    cur = _DummyCursor([(1,)])
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur)):
        res = query_data_operasional(
            tabel="komentar_terklasifikasi",
            mode="hitung_jumlah",
            sentimen="negatif",
            topik="qris timeout",
            platform="youtube",
        )
    assert "1." in res
    assert len(cur.executed) == 1
    sql, params = cur.executed[0]
    assert "FROM komentar_terklasifikasi" in sql
    assert "%s" in sql
    assert "QRIS timeout" not in sql
    assert "negatif" not in sql
    assert params == ("negatif", "QRIS timeout", "YouTube")

    # Limit clamped to _MAX_ROWS
    cur2 = _DummyCursor([])
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur2)):
        query_data_operasional(tabel="insiden", mode="daftar_terbaru", limit=999)
    _, params2 = cur2.executed[0]
    assert params2[-1] == _MAX_ROWS


def test_output_truncation_caps_context():
    long_rows = [
        (i, "QRIS timeout", "YouTube", "2026-12-22", "baru", "negatif", "@user", "X" * 500)
        for i in range(1, 11)
    ]
    cur = _DummyCursor(long_rows)
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur)):
        res = query_data_operasional(tabel="insiden", mode="daftar_terbaru", limit=10)
    assert len(res) <= _MAX_OUTPUT_CHARS + 80


def _fake_retrieve(query, **kwargs):
    return [
        {
            "id": "sop-qris--02",
            "kind": "sop",
            "score": 0.03,
            "rerank_score": 4.5,
            "text": "Kegagalan transaksi QRIS melebihi 5% memicu eskalasi.",
            "metadata": {"source": "sop-penanganan-insiden-qris.md"},
        }
    ]


def _fake_format(docs):
    return "\n".join(
        f"[source: {d['metadata'].get('source', d['id'])}] {d['text']}" for d in docs
    )


def test_agent_multi_hop_and_langfuse_span():
    trace = MagicMock()
    span_mock = MagicMock()
    gen_mock = MagicMock()
    trace.span.return_value = span_mock
    trace.generation.return_value = gen_mock

    calls = {"n": 0}

    def multi_hop_chat(messages, tools=None):
        calls["n"] += 1
        if calls["n"] == 1:
            names = [t["function"]["name"] for t in (tools or [])]
            assert "cari_sop_insiden" in names
            assert "query_data_operasional" in names
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "cari_sop_insiden",
                            "arguments": {"query": "indikator eskalasi QRIS"},
                        },
                    }
                ],
            }
        if calls["n"] == 2:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-2",
                        "function": {
                            "name": "query_data_operasional",
                            "arguments": {
                                "tabel": "insiden",
                                "mode": "hitung_per_status",
                                "status_penanganan": "baru",
                            },
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": "Ambang 5% [source: sop-penanganan-insiden-qris.md] dan ada 3 insiden baru.",
        }

    cur = _DummyCursor([("baru", 3)])
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur)):
        agent = build_agent(
            ollama_base_url="http://ollama:11434",
            model="llama3.2:3b",
            retrieve_context=_fake_retrieve,
            format_context=_fake_format,
            trace=trace,
            chat_client=multi_hop_chat,
        )
        state = agent.invoke(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_AGENT},
                    {"role": "user", "content": "Apa ambang QRIS dan berapa insiden baru?"},
                ],
                "role": "supervisor_insiden",
                "tool_rounds": 0,
                "called_tools": [],
                "tool_events": [],
                "seen_tool_queries": [],
                "force_answer_used": False,
                "deterministic_refusal": False,
            },
            config={"recursion_limit": 20},
        )

    assert state["called_tools"] == ["cari_sop_insiden", "query_data_operasional"]
    assert state["tool_rounds"] == 2
    assert state["force_answer_used"] is False
    span_names = [call.kwargs.get("name") or call.args[0] for call in trace.span.call_args_list]
    assert "agent_tool:cari_sop_insiden" in span_names
    assert "agent_tool:query_data_operasional" in span_names


def test_agent_handles_incomplete_sql_args_and_duplicate_anti_loop():
    # 1) Missing required args -> graceful error message, no crash
    calls = {"n": 0}

    def incomplete_args_chat(messages, tools=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "query_data_operasional",
                            "arguments": {"tabel": "insiden"},  # missing mode
                        }
                    }
                ],
            }
        return {"role": "assistant", "content": "Maaf, argumen tidak lengkap."}

    agent = build_agent(
        ollama_base_url="http://ollama:11434",
        model="llama3.2:3b",
        retrieve_context=_fake_retrieve,
        format_context=_fake_format,
        chat_client=incomplete_args_chat,
    )
    state = agent.invoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT},
                {"role": "user", "content": "berapa insiden?"},
            ],
            "role": "supervisor_insiden",
            "tool_rounds": 0,
            "called_tools": [],
            "tool_events": [],
            "seen_tool_queries": [],
            "force_answer_used": False,
            "deterministic_refusal": False,
        },
        config={"recursion_limit": 20},
    )
    assert state["tool_events"][0]["ok"] is False
    assert state["tool_events"][0]["error"] == "TypeError"

    # 2) Duplicate SQL call -> triggers anti-loop force_answer
    def duplicate_sql_chat(messages, tools=None):
        if tools is None:
            return {"role": "assistant", "content": "Jawaban paksa: ada 3 insiden baru."}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "query_data_operasional",
                        "arguments": {"tabel": "insiden", "mode": "hitung_per_status"},
                    }
                }
            ],
        }

    cur = _DummyCursor([("baru", 3)])
    with patch("app.tools.sql_tool.get_connection", return_value=_DummyConn(cur)):
        agent2 = build_agent(
            ollama_base_url="http://ollama:11434",
            model="llama3.2:3b",
            retrieve_context=_fake_retrieve,
            format_context=_fake_format,
            max_tool_rounds=3,
            chat_client=duplicate_sql_chat,
        )
        state2 = agent2.invoke(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_AGENT},
                    {"role": "user", "content": "berapa insiden?"},
                ],
                "role": "supervisor_insiden",
                "tool_rounds": 0,
                "called_tools": [],
                "tool_events": [],
                "seen_tool_queries": [],
                "force_answer_used": False,
                "deterministic_refusal": False,
            },
            config={"recursion_limit": 20},
        )
    assert state2["force_answer_used"] is True
    assert state2["tool_events"][-1].get("duplicate") is True
