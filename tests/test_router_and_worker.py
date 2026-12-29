"""Unit tests for LLMFallbackRouter cascade/privacy and Audio-Viva Worker routing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


audio_mod = _load_module("audio_worker_main", ROOT / "services" / "audio_viva_worker" / "main.py")

from nyayasetu_shared.llm_router import LLMFallbackRouter  # noqa: E402
from nyayasetu_shared.schemas import TextQueryResponse  # noqa: E402


@pytest.mark.asyncio
async def test_llm_router_cascades_from_failing_gemini_to_groq(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "gemini-failing-model")
    monkeypatch.setenv("STRICT_LOCAL_PRIVACY", "false")

    router = LLMFallbackRouter()

    async def _fail_gemini(*_args, **_kwargs):
        raise RuntimeError("503 UNAVAILABLE")

    expected = TextQueryResponse(
        explanation="Section 103 BNS punishes murder (formerly Section 302 IPC).",
        applicable_sections=["Section 103 BNS"],
        landmark_case="Bachan Singh v. State of Punjab (1980)",
        memory_hook="103 BNS = 302 IPC Murder",
    )

    with (
        patch("nyayasetu_shared.llm_router.genai.Client") as mock_client_cls,
        patch.object(router, "_call_openai_compat", new=AsyncMock(return_value=expected)),
    ):
        mock_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=_fail_gemini))
        )
        mock_client_cls.return_value = mock_client

        result = await router.generate_structured(
            prompt="Explain Section 103 BNS",
            system_instruction="Indian Law only.",
            schema_cls=TextQueryResponse,
        )
        assert result.provider == "groq"
        assert result.data.applicable_sections == ["Section 103 BNS"]


@pytest.mark.asyncio
async def test_llm_router_respects_strict_local_privacy(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setenv("OLLAMA_BASE_URL", "")
    monkeypatch.setenv("STRICT_LOCAL_PRIVACY", "true")

    router = LLMFallbackRouter()
    with pytest.raises(RuntimeError, match="All configured LLM providers failed or were skipped"):
        await router.generate_structured(
            prompt="Private audio transcript",
            system_instruction="Indian Law only.",
            schema_cls=TextQueryResponse,
        )


def test_audio_worker_fallback_cascade():
    client = TestClient(audio_mod.app)
    fake_res = audio_mod.TranscriptionResult(
        transcript="Under Article 21 of the Constitution of India",
        language="en",
        duration_sec=4.0,
        words_per_minute=120.0,
        segments=[
            audio_mod.TranscriptSegment(
                start_sec=0.0,
                end_sec=4.0,
                start_ts="00:00",
                end_ts="00:04",
                text="Under Article 21 of the Constitution of India",
            )
        ],
        provider="gemini_audio",
        model="gemini-3.5-flash-lite",
    )

    with (
        patch.object(
            audio_mod._providers["faster_whisper"],
            "transcribe",
            new=AsyncMock(side_effect=RuntimeError("faster_whisper not installed")),
        ),
        patch.object(
            audio_mod._providers["gemini_audio"],
            "transcribe",
            new=AsyncMock(return_value=fake_res),
        ),
    ):
        resp = client.post(
            "/transcribe",
            files={"file": ("viva.wav", b"RIFF0000", "audio/wav")},
            data={"language": "en", "preferred_provider": "auto"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "gemini_audio"
        assert body["segments"][0]["start_ts"] == "00:00"


def test_legal_asr_citation_restorer():
    from nyayasetu_shared.legal_asr_norm import restore_legal_citations

    raw = (
        "under article twenty one and section four eighty two of the "
        "bharatiya nagarik suraksha sanhita citing keswananda bharti and puttaswami"
    )
    restored = restore_legal_citations(raw)
    assert "Article 21" in restored
    assert "Section 482" in restored
    assert "Bharatiya Nagarik Suraksha Sanhita (BNSS)" in restored
    assert "Kesavananda Bharati" in restored
    assert "K.S. Puttaswamy" in restored


def test_sravani_http_bridge_and_missing_config(monkeypatch):
    client = TestClient(audio_mod.app)

    # 1. Missing bridge & missing checkpoint -> 503 JSON error when explicitly requested
    monkeypatch.delenv("SRAVANI_SERVICE_URL", raising=False)
    monkeypatch.setenv("SRAVANI_MODEL_PATH", "/tmp/does_not_exist_sravani.nemo")
    resp_err = client.post(
        "/transcribe",
        files={"file": ("viva.wav", b"RIFF0000", "audio/wav")},
        data={"language": "en", "preferred_provider": "iisc_sravani"},
    )
    assert resp_err.status_code == 503

    # 2. HTTP bridge configured -> routes cleanly and restores Indian legal citations
    monkeypatch.setenv("SRAVANI_SERVICE_URL", "http://host.docker.internal:8010")
    fake_payload = {
        "transcript": "under section sixty three of the bharatiya sakshya adhiniyam citing arjun pandit rao",
        "language": "en",
        "duration_sec": 4.2,
        "words_per_minute": 110.0,
        "segments": [
            {
                "start_sec": 0.0,
                "end_sec": 4.2,
                "start_ts": "00:00",
                "end_ts": "00:04",
                "text": "under section sixty three of the bharatiya sakshya adhiniyam citing arjun pandit rao",
            }
        ],
        "provider": "iisc_sravani",
        "model": "SraVaani-Legal-IN",
    }

    mock_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(fake_payload))
    with patch("audio_worker_main.httpx.AsyncClient.post", new=AsyncMock(return_value=mock_resp)):
        resp_ok = client.post(
            "/transcribe",
            files={"file": ("viva.wav", b"RIFF0000", "audio/wav")},
            data={"language": "en", "preferred_provider": "iisc_sravani"},
        )
        assert resp_ok.status_code == 200
        body = resp_ok.json()
        assert body["provider"] == "iisc_sravani"
        assert "Section 63" in body["transcript"]
        assert "Bharatiya Sakshya Adhiniyam (BSA)" in body["transcript"]
        assert "Arjun Panditrao" in body["transcript"]

