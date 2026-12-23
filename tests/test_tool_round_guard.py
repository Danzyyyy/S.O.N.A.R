"""Unit tests untuk pengaman batas putaran tool (Modul 26: MAX_TOOL_ROUNDS + force_answer)."""

import os
import unittest
from unittest.mock import patch

from app.agent import (
    DEFAULT_MAX_TOOL_ROUNDS,
    MAX_TOOL_ROUNDS,
    SYSTEM_PROMPT_AGENT,
    _env_max_tool_rounds,
    build_agent,
)


def _fake_retrieve(query, **kwargs):
    return [
        {
            "id": "sop-qris--01",
            "kind": "sop",
            "score": 0.03,
            "rerank_score": 4.5,
            "text": "Kegagalan transaksi QRIS melebihi 5% memicu eskalasi prioritas tinggi. SLA respon awal < 30 menit.",
            "metadata": {"source": "sop-penanganan-insiden-qris.md"},
        }
    ]


def _fake_format(docs):
    return "\n".join(
        f"[source: {d['metadata'].get('source', d['id'])}] {d['text']}"
        for d in docs
    )


def _invoke(chat_client, question, max_tool_rounds=3):
    agent = build_agent(
        ollama_base_url="http://ollama:11434",
        model="gemini-3.5-flash-lite",
        retrieve_context=_fake_retrieve,
        format_context=_fake_format,
        max_tool_rounds=max_tool_rounds,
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
            "pending_action": None,
        },
        config={"recursion_limit": 20},
    )


class TestToolRoundGuard(unittest.TestCase):
    def test_max_tool_rounds_exported_and_env_aware(self):
        self.assertEqual(MAX_TOOL_ROUNDS, DEFAULT_MAX_TOOL_ROUNDS)
        with patch.dict(os.environ, {"MAX_TOOL_ROUNDS": "1"}, clear=False):
            self.assertEqual(_env_max_tool_rounds(), 1)
        with patch.dict(
            os.environ,
            {"MAX_TOOL_ROUNDS": "", "AGENT_MAX_TOOL_ROUNDS": "2"},
            clear=False,
        ):
            self.assertEqual(_env_max_tool_rounds(), 2)
        with patch.dict(os.environ, {"MAX_TOOL_ROUNDS": "invalid"}, clear=False):
            self.assertEqual(_env_max_tool_rounds(), 3)

    def test_looping_model_is_stopped_by_force_answer_at_limit(self):
        calls = []

        def always_call_tool(messages, tools=None):
            calls.append({"tools": tools, "last_role": messages[-1]["role"], "messages": list(messages)})
            if tools is None:
                return {
                    "role": "assistant",
                    "content": "Jawaban paksa dari hasil tool sebelumnya: SLA < 30 menit [source: sop-penanganan-insiden-qris.md].",
                }
            idx = len(calls)
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "cari_sop_insiden",
                            "arguments": {"query": f"sla qris putaran {idx}"},
                        }
                    }
                ],
            }

        state = _invoke(
            always_call_tool,
            "Berapa lama SLA respon awal insiden QRIS?",
            max_tool_rounds=1,
        )

        self.assertTrue(state["force_answer_used"])
        self.assertEqual(state["tool_rounds"], 1)
        self.assertEqual(state["called_tools"], ["cari_sop_insiden"])
        self.assertIn("SLA < 30 menit", state["messages"][-1]["content"])

        # Panggilan terakhir harus berasal dari force_answer: tools=None,
        # dan tidak boleh ada pesan assistant dengan tool_calls menggantung
        # tepat sebelum instruksi sistem force_answer.
        final_call = calls[-1]
        self.assertIsNone(final_call["tools"])
        self.assertEqual(final_call["messages"][-1]["role"], "system")
        self.assertEqual(final_call["messages"][-2]["role"], "tool")

    def test_normal_one_round_question_does_not_trigger_force_answer(self):
        calls = {"n": 0}

        def one_round_client(messages, tools=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "cari_sop_insiden",
                                "arguments": {"query": "indikator prioritas tinggi QRIS"},
                            }
                        }
                    ],
                }
            return {
                "role": "assistant",
                "content": "Indikator prioritas tinggi adalah kegagalan > 5% [source: sop-penanganan-insiden-qris.md].",
            }

        state = _invoke(
            one_round_client,
            "Apa indikator prioritas tinggi QRIS?",
            max_tool_rounds=3,
        )

        self.assertFalse(state["force_answer_used"])
        self.assertEqual(state["tool_rounds"], 1)
        self.assertEqual(state["called_tools"], ["cari_sop_insiden"])
        self.assertIn("5%", state["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
