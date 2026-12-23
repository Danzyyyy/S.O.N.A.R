"""Unit tests untuk ekstraksi token usage Langfuse (Modul 21 audit)."""

from unittest.mock import MagicMock

from app.main import _extract_gemini_usage, _extract_ollama_usage, _lf_end


def test_extract_ollama_usage_from_chat_and_generate_final_chunk():
    # Respons /api/chat non-stream maupun chunk terakhir /api/generate & stream
    payload = {
        "model": "llama3.2:3b",
        "done": True,
        "prompt_eval_count": 148,
        "eval_count": 62,
    }
    assert _extract_ollama_usage(payload) == {
        "unit": "TOKENS",
        "input": 148,
        "output": 62,
        "total": 210,
    }


def test_extract_ollama_usage_missing_or_invalid_returns_none():
    assert _extract_ollama_usage({"done": False, "message": {"content": "hi"}}) is None
    assert _extract_ollama_usage({"prompt_eval_count": True, "eval_count": -1}) is None
    assert _extract_ollama_usage({}) is None


def test_extract_gemini_usage_complete_metadata():
    payload = {
        "candidates": [{"content": {"parts": [{"text": "Halo"}]}}],
        "usageMetadata": {
            "promptTokenCount": 312,
            "candidatesTokenCount": 45,
            "totalTokenCount": 357,
        },
    }
    assert _extract_gemini_usage(payload) == {
        "unit": "TOKENS",
        "input": 312,
        "output": 45,
        "total": 357,
    }


def test_extract_gemini_usage_computes_total_when_omitted():
    payload = {
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 25,
        }
    }
    assert _extract_gemini_usage(payload) == {
        "unit": "TOKENS",
        "input": 100,
        "output": 25,
        "total": 125,
    }


def test_extract_gemini_usage_missing_returns_none():
    assert _extract_gemini_usage({"candidates": []}) is None
    assert _extract_gemini_usage({"usageMetadata": {}}) is None


def test_lf_end_forwards_usage_and_level_fail_open():
    obs = MagicMock()
    usage = {"unit": "TOKENS", "input": 10, "output": 5, "total": 15}
    _lf_end(obs, output={"reply": "ok"}, level="DEFAULT", usage=usage)
    obs.end.assert_called_once_with(
        output={"reply": "ok"},
        level="DEFAULT",
        usage=usage,
    )

    # Fail-open bila SDK error
    failing_obs = MagicMock()
    failing_obs.end.side_effect = RuntimeError("langfuse down")
    _lf_end(failing_obs, output={"reply": "ok"}, usage=usage)
