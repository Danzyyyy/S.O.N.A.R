"""Unit tests Modul 27: Audit logging (append-only, fail-open, sanitasi) & RBAC + Session Auth."""

import os
import unittest
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient

from app.agent import SYSTEM_PROMPT_AGENT, build_agent
from app.audit import log_audit, summarize_tool_event_for_audit
from app.auth import (
    ROLE_ANALIS_OPERASIONAL,
    ROLE_STAF_KOMUNIKASI,
    ROLE_SUPERVISOR_INSIDEN,
    can_view_data_ops,
    can_write_data_ops,
    hash_password,
    is_tool_allowed,
    verify_password,
)
from app.main import app


def _fake_retrieve(query, **kwargs):
    return [
        {
            "id": "sop-qris--01",
            "kind": "sop",
            "score": 0.9,
            "rerank_score": 4.2,
            "text": "Kegagalan QRIS > 5% memicu eskalasi prioritas tinggi.",
            "metadata": {"source": "sop-penanganan-insiden-qris.md"},
        }
    ]


def _fake_format(docs):
    return "\n".join(
        f"[source: {d['metadata'].get('source', d['id'])}] {d['text']}"
        for d in docs
    )


class TestPasswordHashingAndPolicy(unittest.TestCase):
    def test_password_hash_is_salted_and_verifies(self):
        h1 = hash_password("ContohRahasia#123", iterations=20_000)
        h2 = hash_password("ContohRahasia#123", iterations=20_000)
        self.assertNotEqual(h1, h2)
        self.assertTrue(h1.startswith("pbkdf2_sha256$"))
        self.assertNotIn("ContohRahasia#123", h1)
        self.assertTrue(verify_password("ContohRahasia#123", h1))
        self.assertFalse(verify_password("salah", h1))
        self.assertFalse(verify_password("", h1))
        self.assertFalse(verify_password("ContohRahasia#123", "plaintext_not_valid"))

    def test_rbac_tool_and_page_matrix_deny_by_default(self):
        # RAG tool: semua role sah boleh
        for role in (ROLE_STAF_KOMUNIKASI, ROLE_ANALIS_OPERASIONAL, ROLE_SUPERVISOR_INSIDEN):
            self.assertTrue(is_tool_allowed(role, "cari_sop_insiden"))

        # SQL tool: hanya analis_operasional dan supervisor_insiden
        self.assertFalse(is_tool_allowed(ROLE_STAF_KOMUNIKASI, "query_data_operasional"))
        self.assertTrue(is_tool_allowed(ROLE_ANALIS_OPERASIONAL, "query_data_operasional"))
        self.assertTrue(is_tool_allowed(ROLE_SUPERVISOR_INSIDEN, "query_data_operasional"))

        # CRUD tool: hanya supervisor_insiden
        self.assertFalse(is_tool_allowed(ROLE_STAF_KOMUNIKASI, "kelola_data_operasional"))
        self.assertFalse(is_tool_allowed(ROLE_ANALIS_OPERASIONAL, "kelola_data_operasional"))
        self.assertTrue(is_tool_allowed(ROLE_SUPERVISOR_INSIDEN, "kelola_data_operasional"))

        # Deny-by-default untuk role kosong/tak dikenal atau tool tak dikenal
        for bad_role in (None, "", "admin", "supervisor", "unknown"):
            self.assertFalse(is_tool_allowed(bad_role, "cari_sop_insiden"))
            self.assertFalse(is_tool_allowed(bad_role, "query_data_operasional"))
            self.assertFalse(is_tool_allowed(bad_role, "kelola_data_operasional"))
        self.assertFalse(is_tool_allowed(ROLE_SUPERVISOR_INSIDEN, "drop_all_tables"))

        # Data operasional view/write
        self.assertFalse(can_view_data_ops(ROLE_STAF_KOMUNIKASI))
        self.assertTrue(can_view_data_ops(ROLE_ANALIS_OPERASIONAL))
        self.assertTrue(can_view_data_ops(ROLE_SUPERVISOR_INSIDEN))
        self.assertFalse(can_write_data_ops(ROLE_STAF_KOMUNIKASI))
        self.assertFalse(can_write_data_ops(ROLE_ANALIS_OPERASIONAL))
        self.assertTrue(can_write_data_ops(ROLE_SUPERVISOR_INSIDEN))


class TestAuditLogging(unittest.TestCase):
    def test_log_audit_fail_open_on_missing_dsn_and_logs_error(self):
        with patch.dict(os.environ, {"POSTGRES_APP_DSN": ""}, clear=False):
            with self.assertLogs("sonar.audit", level="ERROR") as cm:
                ok = log_audit(
                    user_id="budi.komunikasi",
                    role=ROLE_STAF_KOMUNIKASI,
                    pertanyaan="tes fail open",
                    tool_dipanggil="query_data_operasional",
                    akses_diizinkan=False,
                )
        self.assertFalse(ok)
        self.assertTrue(any("POSTGRES_APP_DSN" in line for line in cm.output))

    def test_log_audit_fail_open_on_db_error_and_logs_error(self):
        with patch.dict(
            os.environ,
            {"POSTGRES_APP_DSN": "postgresql://sonar_app:x@localhost:5432/sonar_operasional"},
            clear=False,
        ):
            with patch("app.audit.psycopg.connect", side_effect=psycopg.OperationalError("down")):
                with self.assertLogs("sonar.audit", level="ERROR") as cm:
                    ok = log_audit(
                        user_id="sari.analis",
                        role=ROLE_ANALIS_OPERASIONAL,
                        pertanyaan="berapa komentar negatif?",
                        tool_dipanggil="query_data_operasional",
                        akses_diizinkan=True,
                    )
        self.assertFalse(ok)
        self.assertTrue(any("OperationalError" in line for line in cm.output))

    def test_audit_summary_never_leaks_tokens_or_dumps(self):
        ev = {
            "name": "kelola_data_operasional",
            "ok": True,
            "aksi": "tambah_insiden",
            "tabel": "insiden",
            "record_id": None,
            "action_id": "abc123",
            "pending_action_created": True,
            "token": "SUPER_SECRET_TOKEN_XYZ",
        }
        summary = summarize_tool_event_for_audit(ev)
        self.assertNotIn("SUPER_SECRET_TOKEN_XYZ", summary)
        self.assertIn("tambah_insiden", summary)


class TestAgentRbacEnforcement(unittest.TestCase):
    def _run_agent_with_tool_call(self, role: str, tool_name: str, arguments: dict):
        def call_once(messages, tools=None):
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": tool_name, "arguments": arguments}}
                ],
            }

        agent = build_agent(
            ollama_base_url="http://ollama:11434",
            model="llama3.2:3b",
            retrieve_context=_fake_retrieve,
            format_context=_fake_format,
            chat_client=call_once,
        )
        return agent.invoke(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_AGENT},
                    {"role": "user", "content": "Berapa komentar negatif?"},
                ],
                "role": role,
                "tool_rounds": 0,
                "called_tools": [],
                "tool_events": [],
                "seen_tool_queries": [],
                "force_answer_used": False,
                "deterministic_refusal": False,
                "rbac_denied_message": "",
                "pending_action": None,
            },
            config={"recursion_limit": 20},
        )

    def test_staf_komunikasi_denied_sql_without_executing_query(self):
        with patch("app.agent.query_data_operasional") as mock_sql:
            state = self._run_agent_with_tool_call(
                ROLE_STAF_KOMUNIKASI,
                "query_data_operasional",
                {"tabel": "komentar_terklasifikasi", "mode": "hitung_jumlah", "sentimen": "negatif"},
            )
            mock_sql.assert_not_called()

        self.assertTrue(state["deterministic_refusal"])
        self.assertEqual(state["tool_events"][0]["allowed"], False)
        self.assertEqual(state["tool_events"][0]["error"], "rbac_denied")
        self.assertIn("Akses ditolak", state["messages"][-1]["content"])

    def test_analis_operasional_denied_crud_without_executing_prepare(self):
        with patch("app.agent.prepare_crud_action") as mock_crud:
            state = self._run_agent_with_tool_call(
                ROLE_ANALIS_OPERASIONAL,
                "kelola_data_operasional",
                {"aksi": "tambah_insiden", "topik": "QRIS timeout", "platform": "YouTube"},
            )
            mock_crud.assert_not_called()

        self.assertTrue(state["deterministic_refusal"])
        self.assertEqual(state["tool_events"][0]["allowed"], False)
        self.assertEqual(state["tool_events"][0]["error"], "rbac_denied")
        self.assertIn("Akses ditolak", state["messages"][-1]["content"])


class TestHttpSessionAndForgedRole(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_unauthenticated_page_redirects_and_agent_returns_401_and_audits(self):
        resp_root = self.client.get("/", follow_redirects=False)
        self.assertEqual(resp_root.status_code, 303)
        self.assertEqual(resp_root.headers.get("location"), "/login")

        with patch("app.main.log_audit") as mock_audit:
            resp_agent = self.client.post(
                "/api/agent/chat",
                json={"message": "Berapa komentar negatif?", "role": "supervisor_insiden"},
            )
        self.assertEqual(resp_agent.status_code, 401)
        mock_audit.assert_called_once()
        kwargs = mock_audit.call_args.kwargs
        self.assertEqual(kwargs["akses_diizinkan"], False)
        self.assertEqual(kwargs["role"], "unauthenticated")

    def test_forged_role_in_request_body_ignored_session_wins(self):
        fake_user = {
            "user_id": "budi.komunikasi",
            "nama": "Budi Santoso",
            "role": ROLE_STAF_KOMUNIKASI,
            "role_label": "Staf Komunikasi",
        }
        with patch("app.main.verify_user", return_value=fake_user), patch("app.main.log_audit"):
            login_resp = self.client.post(
                "/login",
                data={"username": "budi.komunikasi", "password": "ignored-in-mock"},
                follow_redirects=False,
            )
            self.assertEqual(login_resp.status_code, 303)

        # Kirim body dengan role palsu "supervisor_insiden"; sesi tetap "staf_komunikasi".
        captured_state = {}

        class _FakeAgent:
            def invoke(self, state, config=None):
                captured_state.update(state)
                return {
                    "messages": [{"role": "assistant", "content": "Akses ditolak: role Anda (Staf Komunikasi)..."}],
                    "called_tools": ["query_data_operasional"],
                    "tool_rounds": 1,
                    "force_answer_used": False,
                    "deterministic_refusal": True,
                    "tool_events": [{"name": "query_data_operasional", "ok": False, "allowed": False, "error": "rbac_denied"}],
                    "pending_action": None,
                }

        with patch("app.main.build_agent", return_value=_FakeAgent()), patch("app.main.log_audit") as mock_audit:
            resp = self.client.post(
                "/api/agent/chat",
                json={
                    "message": "Berapa komentar negatif?",
                    "role": "supervisor_insiden",
                    "user_id": "andi.supervisor",
                },
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured_state["role"], ROLE_STAF_KOMUNIKASI)
        mock_audit.assert_called_once()
        self.assertEqual(mock_audit.call_args.kwargs["role"], ROLE_STAF_KOMUNIKASI)
        self.assertEqual(mock_audit.call_args.kwargs["user_id"], "budi.komunikasi")
        self.assertEqual(mock_audit.call_args.kwargs["akses_diizinkan"], False)

    def test_data_operasional_respects_roles(self):
        # 1) staf_komunikasi ditolak 403 di GET /data-operasional
        staf_user = {
            "user_id": "budi.komunikasi",
            "nama": "Budi Santoso",
            "role": ROLE_STAF_KOMUNIKASI,
            "role_label": "Staf Komunikasi",
        }
        with patch("app.main.verify_user", return_value=staf_user), patch("app.main.log_audit"):
            self.client.post("/login", data={"username": "budi.komunikasi", "password": "x"}, follow_redirects=False)
        with patch("app.main.log_audit") as mock_audit:
            resp = self.client.get("/data-operasional")
        self.assertEqual(resp.status_code, 403)
        self.assertEqual(mock_audit.call_args.kwargs["akses_diizinkan"], False)

        # 2) analis_operasional ditolak 403 saat mencoba CSV import
        analis_user = {
            "user_id": "sari.analis",
            "nama": "Sari Melati",
            "role": ROLE_ANALIS_OPERASIONAL,
            "role_label": "Analis Operasional",
        }
        with patch("app.main.verify_user", return_value=analis_user), patch("app.main.log_audit"):
            self.client.post("/login", data={"username": "sari.analis", "password": "x"}, follow_redirects=False)
        with patch("app.main.log_audit") as mock_audit:
            resp_imp = self.client.post(
                "/api/data-operasional/komentar/import",
                files={"file": ("uji.csv", b"id,timestamp,platform,username,comment,sentiment,topic\n", "text/csv")},
            )
        self.assertEqual(resp_imp.status_code, 403)
        self.assertEqual(mock_audit.call_args.kwargs["akses_diizinkan"], False)


if __name__ == "__main__":
    unittest.main()
