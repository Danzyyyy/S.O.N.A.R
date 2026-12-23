"""Unit tests untuk penegakan mode agent tidak menjawab tanpa tool (kecuali sapaan murni)."""

import unittest
from unittest.mock import MagicMock

from app.agent import (
    OUT_OF_DOMAIN_REFUSAL_TEXT,
    SYSTEM_PROMPT_AGENT,
    _is_pure_greeting,
    build_agent,
)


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
        f"[source: {d['metadata'].get('source', d['id'])}] {d['text']}"
        for d in docs
    )


def _invoke_agent(chat_client, question, trace=None):
    agent = build_agent(
        ollama_base_url="http://ollama:11434",
        model="llama3.2:3b",
        retrieve_context=_fake_retrieve,
        format_context=_fake_format,
        trace=trace,
        chat_client=chat_client,
    )
    return agent.invoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT},
                {"role": "user", "content": question},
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


class TestAgentOutOfDomainRefusal(unittest.TestCase):
    def test_is_pure_greeting_accepts_pure_greetings(self):
        for text in [
            "halo",
            "Halo!",
            "  hai. ",
            "selamat pagi",
            "Selamat malam!",
            "assalamualaikum",
            "Assalamu'alaikum.",
            "tes",
            "ping?",
            "hello",
        ]:
            with self.subTest(text=text):
                self.assertTrue(_is_pure_greeting(text))

    def test_is_pure_greeting_rejects_non_greetings(self):
        for text in [
            "",
            "   ",
            "cara buat nasi goreng",
            "halo, cara buat nasi goreng gimana",
            "hai, berapa insiden baru saat ini?",
            "selamat pagi, tolong jelaskan SOP QRIS",
            "tes koneksi database insiden",
            "ping server opensearch",
        ]:
            with self.subTest(text=text):
                self.assertFalse(_is_pure_greeting(text))

    def test_non_greeting_without_tool_is_refused_deterministically(self):
        trace = MagicMock()
        span_mock = MagicMock()
        trace.span.return_value = span_mock
        trace.generation.return_value = MagicMock()

        def recipe_chat(messages, tools=None):
            return {
                "role": "assistant",
                "content": "Berikut resep nasi goreng: panaskan minyak, tumis bawang...",
            }

        state = _invoke_agent(recipe_chat, "cara buat nasi goreng", trace=trace)

        self.assertTrue(state["deterministic_refusal"])
        self.assertEqual(state["called_tools"], [])
        self.assertEqual(state["tool_rounds"], 0)
        self.assertEqual(
            state["messages"][-1]["content"], OUT_OF_DOMAIN_REFUSAL_TEXT
        )
        self.assertNotIn("bawang", state["messages"][-1]["content"].lower())

        span_names = [
            call.kwargs.get("name") or call.args[0]
            for call in trace.span.call_args_list
        ]
        self.assertIn("agent_out_of_domain_refusal", span_names)
        span_mock.end.assert_called_once()

    def test_greeting_with_question_without_tool_is_still_refused(self):
        def recipe_chat(messages, tools=None):
            return {
                "role": "assistant",
                "content": "Halo! Cara buat nasi goreng mudah sekali...",
            }

        state = _invoke_agent(recipe_chat, "halo, cara buat nasi goreng gimana")

        self.assertTrue(state["deterministic_refusal"])
        self.assertEqual(state["called_tools"], [])
        self.assertEqual(
            state["messages"][-1]["content"], OUT_OF_DOMAIN_REFUSAL_TEXT
        )

    def test_pure_greeting_without_tool_is_allowed(self):
        trace = MagicMock()
        trace.generation.return_value = MagicMock()

        def greeting_chat(messages, tools=None):
            return {
                "role": "assistant",
                "content": "Halo! Ada yang bisa saya bantu terkait insiden atau SOP S.O.N.A.R?",
            }

        state = _invoke_agent(greeting_chat, "halo", trace=trace)

        self.assertFalse(state["deterministic_refusal"])
        self.assertEqual(state["called_tools"], [])
        self.assertEqual(state["tool_rounds"], 0)
        self.assertIn("Halo!", state["messages"][-1]["content"])
        span_names = [
            call.kwargs.get("name") or call.args[0]
            for call in trace.span.call_args_list
        ]
        self.assertNotIn("agent_out_of_domain_refusal", span_names)

    def test_final_answer_after_tool_is_not_refused(self):
        calls = {"n": 0}

        def tool_then_answer(messages, tools=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "cari_sop_insiden",
                                "arguments": {"query": "ambang QRIS"},
                            }
                        }
                    ],
                }
            return {
                "role": "assistant",
                "content": "Ambang eskalasi QRIS adalah 5% [source: sop-penanganan-insiden-qris.md].",
            }

        state = _invoke_agent(
            tool_then_answer, "apa indikator prioritas tinggi QRIS?"
        )

        self.assertFalse(state["deterministic_refusal"])
        self.assertEqual(state["called_tools"], ["cari_sop_insiden"])
        self.assertEqual(state["tool_rounds"], 1)
        self.assertIn("5%", state["messages"][-1]["content"])

    def test_out_of_domain_refusal_is_langfuse_fail_open(self):
        trace = MagicMock()
        trace.generation.return_value = MagicMock()
        trace.span.side_effect = RuntimeError("langfuse down")

        def direct_answer(messages, tools=None):
            return {"role": "assistant", "content": "Jawaban umum tanpa tool."}

        state = _invoke_agent(
            direct_answer, "siapa presiden pertama?", trace=trace
        )

        self.assertTrue(state["deterministic_refusal"])
        self.assertEqual(
            state["messages"][-1]["content"], OUT_OF_DOMAIN_REFUSAL_TEXT
        )


if __name__ == "__main__":
    unittest.main()
