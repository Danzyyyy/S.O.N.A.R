"""Unit tests Modul 28: Redis Answer Cache, RQ Job Queue, dan Rate Limiting."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import redis
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.auth import (
    ROLE_ANALIS_OPERASIONAL,
    ROLE_STAF_KOMUNIKASI,
    ROLE_SUPERVISOR_INSIDEN,
)
from app.cache import (
    CACHE_KEY_PREFIX,
    build_answer_cache_key,
    get_cached_answer,
    invalidate_answer_cache,
    normalize_cache_question,
    set_cached_answer,
)
from app.jobs import ingest_document_job
from app.main import app
from app.rate_limit import check_rate_limit


class _FakeRedis:
    """In-memory fake Redis minimal untuk unit test tanpa ketergantungan jaringan."""

    def __init__(self):
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.expire_calls: list[tuple[str, int]] = []

    def get(self, key: str):
        return self.store.get(key)

    def setex(self, key: str, ttl: int, value: str):
        self.store[key] = value
        self.ttls[key] = ttl
        return True

    def scan_iter(self, match: str = "*", count: int = 100):
        prefix = match.rstrip("*")
        for k in list(self.store.keys()):
            if k.startswith(prefix):
                yield k

    def delete(self, *keys: str):
        removed = 0
        for k in keys:
            if k in self.store:
                del self.store[k]
                self.ttls.pop(k, None)
                removed += 1
        return removed

    def incr(self, key: str):
        val = int(self.store.get(key, "0")) + 1
        self.store[key] = str(val)
        return val

    def expire(self, key: str, seconds: int):
        self.ttls[key] = seconds
        self.expire_calls.append((key, seconds))
        return True

    def ttl(self, key: str):
        return self.ttls.get(key, -1)


class _BrokenRedis:
    def _boom(self, *args, **kwargs):
        raise redis.ConnectionError("Connection refused (simulated)")

    get = setex = scan_iter = delete = incr = expire = ttl = ping = _boom


class TestAnswerCache(unittest.TestCase):
    def test_normalization_and_key_isolation(self):
        self.assertEqual(normalize_cache_question("  Apa   syarat QRIS? \n"), "apa syarat qris?")

        k_base = build_answer_cache_key(
            "Apa indikator insiden QRIS?",
            ROLE_SUPERVISOR_INSIDEN,
            mode="agent",
            model="gemini-3.5-flash-lite",
            use_rag=True,
        )
        # Normalisasi spasi/kapitalisasi -> key identik
        k_norm = build_answer_cache_key(
            "  apa  indikator INSIDEN qris? ",
            ROLE_SUPERVISOR_INSIDEN,
            mode="agent",
            model="gemini-3.5-flash-lite",
            use_rag=True,
        )
        self.assertEqual(k_base, k_norm)
        self.assertTrue(k_base.startswith(CACHE_KEY_PREFIX))
        # Tidak menyimpan teks mentah pertanyaan atau role di key
        self.assertNotIn("qris", k_base.lower())
        self.assertNotIn("supervisor", k_base.lower())

        # Beda role -> beda key (keamanan RBAC)
        k_staf = build_answer_cache_key(
            "Apa indikator insiden QRIS?",
            ROLE_STAF_KOMUNIKASI,
            mode="agent",
            model="gemini-3.5-flash-lite",
            use_rag=True,
        )
        self.assertNotEqual(k_base, k_staf)

        # Beda mode (agent vs chat) -> beda key
        k_chat = build_answer_cache_key(
            "Apa indikator insiden QRIS?",
            ROLE_SUPERVISOR_INSIDEN,
            mode="chat",
            model="gemini-3.5-flash-lite",
            use_rag=True,
        )
        self.assertNotEqual(k_base, k_chat)

        # Beda RAG mode (ON vs OFF) -> beda key
        k_rag_off = build_answer_cache_key(
            "Apa indikator insiden QRIS?",
            ROLE_SUPERVISOR_INSIDEN,
            mode="chat",
            model="gemini-3.5-flash-lite",
            use_rag=False,
        )
        self.assertNotEqual(k_chat, k_rag_off)

        # Beda model -> beda key
        k_ollama = build_answer_cache_key(
            "Apa indikator insiden QRIS?",
            ROLE_SUPERVISOR_INSIDEN,
            mode="agent",
            model="llama3.2:3b",
            use_rag=True,
        )
        self.assertNotEqual(k_base, k_ollama)

    def test_set_get_and_invalidate(self):
        fake = _FakeRedis()
        with patch("app.cache.redis_client", fake):
            ok = set_cached_answer(
                "Berapa komentar negatif?",
                ROLE_SUPERVISOR_INSIDEN,
                {"response": "Ada 126 komentar negatif.", "deterministic_refusal": False},
                mode="agent",
                model="gemini-3.5-flash-lite",
            )
            self.assertTrue(ok)
            # Role sama -> hit
            hit = get_cached_answer(
                "Berapa komentar negatif?",
                ROLE_SUPERVISOR_INSIDEN,
                mode="agent",
                model="gemini-3.5-flash-lite",
            )
            self.assertIsNotNone(hit)
            self.assertEqual(hit["response"], "Ada 126 komentar negatif.")
            # Role tanpa hak SQL -> miss (tidak pernah dapat cache SQL supervisor)
            miss_role = get_cached_answer(
                "Berapa komentar negatif?",
                ROLE_STAF_KOMUNIKASI,
                mode="agent",
                model="gemini-3.5-flash-lite",
            )
            self.assertIsNone(miss_role)

            deleted = invalidate_answer_cache()
            self.assertEqual(deleted, 1)
            self.assertIsNone(
                get_cached_answer(
                    "Berapa komentar negatif?",
                    ROLE_SUPERVISOR_INSIDEN,
                    mode="agent",
                    model="gemini-3.5-flash-lite",
                )
            )

    def test_cache_fail_open_when_redis_down(self):
        broken = _BrokenRedis()
        with patch("app.cache.redis_client", broken), self.assertLogs("sonar.cache", level="WARNING") as cm:
            self.assertIsNone(get_cached_answer("q", ROLE_SUPERVISOR_INSIDEN))
            self.assertFalse(set_cached_answer("q", ROLE_SUPERVISOR_INSIDEN, {"response": "a"}))
            self.assertEqual(invalidate_answer_cache(), 0)
        self.assertTrue(any("fail-open" in msg or "gagal" in msg for msg in cm.output))


class TestRateLimiting(unittest.TestCase):
    def _fake_req(self, ip: str = "127.0.0.1"):
        return SimpleNamespace(client=SimpleNamespace(host=ip))

    def test_enforces_limit_per_user_and_sets_expire_once(self):
        fake = _FakeRedis()
        req = self._fake_req("10.0.0.1")
        with patch("app.rate_limit.redis_client", fake):
            for _ in range(3):
                check_rate_limit(req, "chat", user_id="andi.supervisor", max_requests=3, window_seconds=60)
            # Expire hanya dipanggil 1x (saat count == 1)
            self.assertEqual(len(fake.expire_calls), 1)
            with self.assertRaises(HTTPException) as ctx:
                check_rate_limit(req, "chat", user_id="andi.supervisor", max_requests=3, window_seconds=60)
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertIn("Retry-After", ctx.exception.headers)
            # User lain tetap lolos walau IP sama
            check_rate_limit(req, "chat", user_id="sari.analis", max_requests=3, window_seconds=60)
            # Bucket lain untuk user yang sama tetap lolos
            check_rate_limit(req, "upload", user_id="andi.supervisor", max_requests=2, window_seconds=60)

    def test_fallback_to_ip_when_unauthenticated(self):
        fake = _FakeRedis()
        req = self._fake_req("192.168.1.77")
        with patch("app.rate_limit.redis_client", fake):
            check_rate_limit(req, "chat", user_id=None, max_requests=1, window_seconds=60)
            self.assertTrue(any("ip:192.168.1.77" in k for k in fake.store.keys()))
            with self.assertRaises(HTTPException) as ctx:
                check_rate_limit(req, "chat", user_id=None, max_requests=1, window_seconds=60)
            self.assertEqual(ctx.exception.status_code, 429)

    def test_rate_limit_fail_open_when_redis_down(self):
        broken = _BrokenRedis()
        req = self._fake_req()
        with patch("app.rate_limit.redis_client", broken), self.assertLogs("sonar.rate_limit", level="WARNING") as cm:
            check_rate_limit(req, "chat", user_id="andi.supervisor", max_requests=1, window_seconds=60)
        self.assertTrue(any("fail-open" in msg for msg in cm.output))


class TestJobQueueAndWorker(unittest.TestCase):
    def test_worker_job_fails_on_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            ingest_document_job("/app/knowledge-base/tidak-ada-sama-sekali.md")

    def test_worker_job_fails_on_zero_chunks(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as tmp:
            tmp.write("   ")
            tmp_path = tmp.name
        try:
            fake_vs = MagicMock()
            fake_vs.count.return_value = 10
            with patch("app.jobs.VectorStore", return_value=fake_vs), \
                 patch("app.jobs.ingest_knowledge_base", return_value=0):
                with self.assertRaises(RuntimeError):
                    ingest_document_job(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_worker_job_invalidates_cache_after_ingest(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as tmp:
            tmp.write("## Judul\n\nIsi SOP test.")
            tmp_path = tmp.name
        try:
            fake_vs = MagicMock()
            fake_vs.count.side_effect = [10, 12]
            with patch("app.jobs.VectorStore", return_value=fake_vs), \
                 patch("app.jobs.ingest_knowledge_base", return_value=2), \
                 patch("app.jobs.invalidate_answer_cache", return_value=4) as mock_inv:
                res = ingest_document_job(tmp_path)
            self.assertEqual(res["chunks_ingested"], 2)
            self.assertEqual(res["cache_invalidated"], 4)
            mock_inv.assert_called_once()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestUploadAndAgentCacheEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_upload_requires_login_and_supervisor_role(self):
        # Tanpa login -> 401
        res_unauth = self.client.post(
            "/api/upload",
            files={"file": ("test.md", b"# Test\nIsi dokumen", "text/markdown")},
        )
        self.assertEqual(res_unauth.status_code, 401)

        # staf_komunikasi -> 403
        staf = {"user_id": "budi.komunikasi", "role": ROLE_STAF_KOMUNIKASI, "nama": "Budi", "role_label": "Staf"}
        with patch("app.main.get_current_user", return_value=staf), patch("app.main.log_audit"):
            res_staf = self.client.post(
                "/api/upload",
                files={"file": ("test.md", b"# Test\nIsi dokumen", "text/markdown")},
            )
            self.assertEqual(res_staf.status_code, 403)

        # analis_operasional -> 403
        analis = {"user_id": "sari.analis", "role": ROLE_ANALIS_OPERASIONAL, "nama": "Sari", "role_label": "Analis"}
        with patch("app.main.get_current_user", return_value=analis), patch("app.main.log_audit"):
            res_analis = self.client.post(
                "/api/upload",
                files={"file": ("test.md", b"# Test\nIsi dokumen", "text/markdown")},
            )
            self.assertEqual(res_analis.status_code, 403)

    def test_upload_returns_503_when_redis_down(self):
        sup = {"user_id": "andi.supervisor", "role": ROLE_SUPERVISOR_INSIDEN, "nama": "Andi", "role_label": "Supervisor"}
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch("app.main.KNOWLEDGE_BASE_PATH", tmpdir), \
             patch("app.main.get_current_user", return_value=sup), \
             patch("app.main.check_rate_limit"), \
             patch("app.main.enqueue_sop_ingest", side_effect=redis.ConnectionError("Redis down")):
            res = self.client.post(
                "/api/upload",
                files={"file": ("uji-redis-down.md", b"## Uji\nIsi uji", "text/markdown")},
            )
            self.assertEqual(res.status_code, 503)
            self.assertIn("Redis", res.json()["detail"])

    def test_upload_status_endpoint_auth_and_states(self):
        res_unauth = self.client.get("/api/upload/status/job-123")
        self.assertEqual(res_unauth.status_code, 401)

        sup = {"user_id": "andi.supervisor", "role": ROLE_SUPERVISOR_INSIDEN, "nama": "Andi", "role_label": "Supervisor"}
        with patch("app.main.get_current_user", return_value=sup), \
             patch("app.main.get_ingest_job_status", return_value={"job_id": "job-1", "status": "failed", "result": None, "error": "Boom"}):
            res = self.client.get("/api/upload/status/job-1")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "failed")
            self.assertEqual(res.json()["error"], "Boom")

        with patch("app.main.get_current_user", return_value=sup), \
             patch("app.main.get_ingest_job_status", return_value=None):
            res_404 = self.client.get("/api/upload/status/missing")
            self.assertEqual(res_404.status_code, 404)

    def test_agent_cache_hit_audits_and_skips_agent_and_never_caches_crud(self):
        sup = {"user_id": "andi.supervisor", "role": ROLE_SUPERVISOR_INSIDEN, "nama": "Andi", "role_label": "Supervisor"}
        fake = _FakeRedis()
        with patch("app.cache.redis_client", fake), \
             patch("app.rate_limit.redis_client", fake), \
             patch("app.main.get_current_user", return_value=sup), \
             patch("app.main.log_audit") as mock_audit, \
             patch("app.main.build_agent") as mock_build:
            set_cached_answer(
                "Apa indikator insiden QRIS?",
                ROLE_SUPERVISOR_INSIDEN,
                {"response": "Kegagalan > 5% [source: sop-penanganan-insiden-qris.md]", "deterministic_refusal": False},
                mode="agent",
                model="gemini-3.5-flash-lite",
            )
            res = self.client.post(
                "/api/agent/chat",
                json={"message": "Apa indikator insiden QRIS?", "model": "gemini-3.5-flash-lite"},
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["cache_hit"])
            self.assertEqual(body["tool_used"], "cache")
            self.assertEqual(body["called_tools"], [])
            self.assertIn("sop-penanganan-insiden-qris.md", body["response"])
            mock_build.assert_not_called()
            mock_audit.assert_called_once()
            self.assertEqual(mock_audit.call_args.kwargs["tool_dipanggil"], "cache")

        # CRUD proposal tidak pernah disimpan ke cache
        fake2 = _FakeRedis()
        fake_agent = MagicMock()
        fake_agent.invoke.return_value = {
            "messages": [{"role": "assistant", "content": "Usulan tambah insiden siap dikonfirmasi."}],
            "called_tools": ["kelola_data_operasional"],
            "tool_rounds": 1,
            "tool_events": [{"name": "kelola_data_operasional", "ok": True, "pending_action_created": True}],
            "force_answer_used": False,
            "deterministic_refusal": False,
            "pending_action": {"action_id": "act-1", "aksi": "create", "tabel": "insiden"},
        }
        with patch("app.cache.redis_client", fake2), \
             patch("app.rate_limit.redis_client", fake2), \
             patch("app.main.get_current_user", return_value=sup), \
             patch("app.main.log_audit"), \
             patch("app.main.build_agent", return_value=fake_agent):
            res_crud = self.client.post(
                "/api/agent/chat",
                json={"message": "Tambahkan insiden QRIS baru", "model": "gemini-3.5-flash-lite"},
            )
            self.assertEqual(res_crud.status_code, 200)
            self.assertFalse(res_crud.json()["cache_hit"])
            # Tidak ada key answer cache yang tersimpan
            self.assertEqual([k for k in fake2.store if k.startswith(CACHE_KEY_PREFIX)], [])


if __name__ == "__main__":
    unittest.main()
