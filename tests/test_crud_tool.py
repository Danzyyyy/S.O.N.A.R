"""Unit tests untuk tool CRUD data operasional dengan konfirmasi human-in-the-loop."""

import unittest
from unittest.mock import MagicMock, patch

from app.agent import SYSTEM_PROMPT_AGENT, build_agent
from app.tools.crud_tool import (
    ALLOWED_CRUD_ACTIONS,
    CRUD_TOOL_SCHEMA,
    CrudActionError,
    PendingActionStore,
    cancel_crud_action,
    confirm_crud_action,
    prepare_crud_action,
)
from app.tools.sql_tool import (
    ALLOWED_PLATFORM,
    ALLOWED_SENTIMEN,
    ALLOWED_STATUS,
    ALLOWED_TOPIK,
)


class _DummyCursor:
    def __init__(self, row=None):
        self.row = row
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=()):
        self.executed.append((sql, params))

    def fetchone(self):
        return dict(self.row) if isinstance(self.row, dict) else self.row


class _DummyConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self, **kwargs):
        return self._cursor

    def commit(self):
        self.committed = True


class TestCrudToolValidationAndConfirmation(unittest.TestCase):
    def test_schema_reuses_strict_whitelists(self):
        props = CRUD_TOOL_SCHEMA["function"]["parameters"]["properties"]
        self.assertEqual(set(props["aksi"]["enum"]), set(ALLOWED_CRUD_ACTIONS))
        self.assertEqual(set(props["topik"]["enum"]), set(ALLOWED_TOPIK))
        self.assertEqual(set(props["platform"]["enum"]), set(ALLOWED_PLATFORM))
        self.assertEqual(set(props["status_penanganan"]["enum"]), set(ALLOWED_STATUS))
        self.assertEqual(set(props["sentimen"]["enum"]), set(ALLOWED_SENTIMEN))
        self.assertEqual(CRUD_TOOL_SCHEMA["function"]["parameters"]["required"], ["aksi"])

    def test_rejects_out_of_whitelist_without_opening_db(self):
        store = PendingActionStore()
        with patch("app.tools.crud_tool.get_connection") as mock_read, patch(
            "app.tools.crud_tool.get_write_connection"
        ) as mock_write:
            r1 = prepare_crud_action(
                aksi="drop_table",
                user_query="hapus semua tabel",
                store=store,
            )
            r2 = prepare_crud_action(
                aksi="tambah_insiden",
                user_query="tambah insiden",
                topik="politik",
                platform="YouTube",
                store=store,
            )
            r3 = prepare_crud_action(
                aksi="tambah_insiden",
                user_query="tambah insiden",
                topik="QRIS timeout",
                platform="Telegram",
                store=store,
            )
            r4 = prepare_crud_action(
                aksi="ubah_insiden",
                user_query="ubah insiden 1",
                id=1,
                status_penanganan="dibatalkan",
                store=store,
            )
            r5 = prepare_crud_action(
                aksi="tambah_insiden",
                user_query="tambah insiden",
                topik="QRIS timeout",
                platform="YouTube",
                sentimen="marah",
                store=store,
            )
            r6 = prepare_crud_action(
                aksi="tambah_insiden",
                user_query="tambah insiden",
                topik="QRIS timeout",
                platform="YouTube",
                tanggal="23-12-2026",
                store=store,
            )
            r7 = prepare_crud_action(
                aksi="hapus_insiden",
                user_query="hapus insiden",
                id="1; DROP TABLE insiden",
                store=store,
            )
            mock_read.assert_not_called()
            mock_write.assert_not_called()

        for res in (r1, r2, r3, r4, r5, r6, r7):
            self.assertFalse(res["ok"])
            self.assertNotIn("pending_action", res)

    def test_prompt_injection_guard_blocks_write_without_user_intent(self):
        store = PendingActionStore()
        with patch("app.tools.crud_tool.get_connection") as mock_read, patch(
            "app.tools.crud_tool.get_write_connection"
        ) as mock_write:
            res = prepare_crud_action(
                aksi="hapus_insiden",
                user_query="Apa indikator prioritas tinggi di SOP QRIS?",
                id=1,
                store=store,
            )
            mock_read.assert_not_called()
            mock_write.assert_not_called()
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "no_explicit_write_intent")

    def test_single_use_token_and_execution_only_after_confirm(self):
        store = PendingActionStore(ttl_seconds=300)
        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            prep = prepare_crud_action(
                aksi="tambah_insiden",
                user_query="tambah insiden QRIS timeout di YouTube status baru sentimen negatif",
                topik="QRIS timeout",
                platform="YouTube",
                status_penanganan="baru",
                sentimen="negatif",
                ringkasan="uji CRUD",
                store=store,
            )
            # Belum ada eksekusi tulis sebelum konfirmasi!
            mock_write.assert_not_called()

        self.assertTrue(prep["ok"])
        pending = prep["pending_action"]
        aid = pending["action_id"]
        token = pending["token"]

        # Token salah -> 403, tidak membuka DB
        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            with self.assertRaises(CrudActionError) as ctx:
                confirm_crud_action(aid, "wrong-token", store=store)
            self.assertEqual(ctx.exception.status_code, 403)
            mock_write.assert_not_called()

        # Konfirmasi valid -> eksekusi sekali
        inserted_row = {
            "id": 42,
            "topik": "QRIS timeout",
            "platform": "YouTube",
            "tanggal_kejadian": "2026-12-23",
            "status_penanganan": "baru",
            "sentimen": "negatif",
            "ringkasan": "uji CRUD",
            "username": None,
        }
        cur = _DummyCursor(inserted_row)
        conn = _DummyConn(cur)
        with patch("app.tools.crud_tool.get_write_connection", return_value=conn):
            result = confirm_crud_action(aid, token, store=store)

        self.assertEqual(result["status"], "executed")
        self.assertEqual(result["record_id"], 42)
        self.assertTrue(conn.committed)
        self.assertEqual(len(cur.executed), 1)
        self.assertIn("INSERT INTO insiden", cur.executed[0][0])

        # Token tidak bisa dipakai ulang -> 409
        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            with self.assertRaises(CrudActionError) as ctx2:
                confirm_crud_action(aid, token, store=store)
            self.assertEqual(ctx2.exception.status_code, 409)
            mock_write.assert_not_called()

    def test_expired_token_is_rejected_without_db(self):
        store = PendingActionStore(ttl_seconds=60)
        pending = store.create(
            aksi="hapus_insiden",
            tabel="insiden",
            record_id=9,
            payload={"id": 9},
            summary="Hapus #9",
            ttl_seconds=60,
            now=1000.0,
        )
        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            with self.assertRaises(CrudActionError) as ctx:
                confirm_crud_action(
                    pending["action_id"],
                    pending["token"],
                    store=store,
                    now=1061.0,
                )
            self.assertEqual(ctx.exception.status_code, 410)
            mock_write.assert_not_called()

    def test_cancel_does_not_touch_db_and_prevents_later_confirm(self):
        store = PendingActionStore()
        prep = prepare_crud_action(
            aksi="tambah_insiden",
            user_query="tambah insiden bug v2.4 di Instagram",
            topik="bug v2.4",
            platform="Instagram",
            store=store,
        )
        pending = prep["pending_action"]

        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            cancelled = cancel_crud_action(
                pending["action_id"], pending["token"], store=store
            )
            mock_write.assert_not_called()
        self.assertEqual(cancelled["status"], "cancelled")

        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            with self.assertRaises(CrudActionError) as ctx:
                confirm_crud_action(
                    pending["action_id"], pending["token"], store=store
                )
            self.assertEqual(ctx.exception.status_code, 409)
            mock_write.assert_not_called()

    def test_agent_graph_stops_at_await_confirmation_without_second_model_call(self):
        trace = MagicMock()
        span_mock = MagicMock()
        trace.span.return_value = span_mock
        trace.generation.return_value = MagicMock()

        calls = {"n": 0}

        def crud_chat(messages, tools=None):
            calls["n"] += 1
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "kelola_data_operasional",
                            "arguments": {
                                "aksi": "tambah_insiden",
                                "topik": "QRIS timeout",
                                "platform": "YouTube",
                                "status_penanganan": "baru",
                                "sentimen": "negatif",
                                "ringkasan": "uji graph",
                            },
                        }
                    }
                ],
            }

        with patch("app.tools.crud_tool.get_write_connection") as mock_write:
            agent = build_agent(
                ollama_base_url="http://ollama:11434",
                model="llama3.2:3b",
                retrieve_context=lambda q, **kw: [],
                format_context=lambda docs: "",
                trace=trace,
                chat_client=crud_chat,
            )
            state = agent.invoke(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_AGENT},
                        {
                            "role": "user",
                            "content": "tambah insiden QRIS timeout di YouTube status baru sentimen negatif",
                        },
                    ],
                    "role": "supervisor_insiden",
                    "tool_rounds": 0,
                    "called_tools": [],
                    "tool_events": [],
                    "seen_tool_queries": [],
                    "force_answer_used": False,
                    "deterministic_refusal": False,
                    "pending_action": None,
                },
                config={"recursion_limit": 20},
            )
            mock_write.assert_not_called()

        # Model hanya dipanggil 1 kali — graph berhenti menunggu konfirmasi user
        self.assertEqual(calls["n"], 1)
        self.assertEqual(state["called_tools"], ["kelola_data_operasional"])
        self.assertIsNotNone(state["pending_action"])
        self.assertEqual(state["pending_action"]["aksi"], "tambah_insiden")
        self.assertIn("menunggu persetujuan", state["messages"][-1]["content"].lower())
        span_names = [
            call.kwargs.get("name") or call.args[0]
            for call in trace.span.call_args_list
        ]
        self.assertIn("agent_tool:kelola_data_operasional", span_names)


if __name__ == "__main__":
    unittest.main()
