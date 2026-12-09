"""
Tests for the speech endpoints. Whisper is replaced by a fake, so no model,
PyTorch or real audio is needed (these also run on GitHub CI).
"""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import speech_service
from app.main import app

client = TestClient(app)
FAKE_AUDIO = {"audio": ("complaint.wav", b"RIFF....fake-audio-bytes", "audio/wav")}


@pytest.fixture
def fake_whisper(monkeypatch):
    """Pretend Whisper heard a Marathi complaint."""
    calls = []

    def transcribe_bytes(data, filename, language=None):
        calls.append({"filename": filename, "language": language, "size": len(data)})
        return SimpleNamespace(text="माझं डिव्हाइस चालू होत नाहीये", language="marathi",
                               duration_s=3.2, processing_s=1.1)

    monkeypatch.setattr(speech_service, "transcribe_bytes", transcribe_bytes)
    return calls


def test_transcribe_returns_text(fake_whisper):
    response = client.post("/transcribe", files=FAKE_AUDIO, data={"language": "mr"})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "माझं डिव्हाइस चालू होत नाहीये"
    assert body["duration_s"] == 3.2
    assert fake_whisper[0]["language"] == "mr"


def test_language_is_optional(fake_whisper):
    response = client.post("/transcribe", files=FAKE_AUDIO)

    assert response.status_code == 200
    assert fake_whisper[0]["language"] is None


def test_classify_audio_transcribes_then_classifies(fake_whisper, fake_gemini, llm):
    fake_gemini.queue(llm(primary_category="Device Issue", detected_language="Marathi"))

    response = client.post("/classify/audio", files=FAKE_AUDIO)

    assert response.status_code == 200
    body = response.json()
    assert body["transcript"]["text"] == "माझं डिव्हाइस चालू होत नाहीये"
    assert body["classification"]["primary_category"] == "Device Issue"
    # The classifier received the transcript, not the audio
    assert "माझं डिव्हाइस चालू होत नाहीये" in fake_gemini.prompts[0]


def test_too_large_file_is_rejected(monkeypatch):
    monkeypatch.setattr(speech_service, "MAX_AUDIO_BYTES", 10)

    response = client.post("/transcribe", files={"audio": ("big.wav", b"x" * 11, "audio/wav")})

    assert response.status_code == 413


def test_empty_file_is_rejected():
    response = client.post("/transcribe", files={"audio": ("empty.wav", b"", "audio/wav")})
    assert response.status_code == 422


def test_unreadable_or_too_long_audio_gives_422(monkeypatch):
    def broken(data, filename, language=None):
        raise ValueError("Audio is 45.0s long; the maximum is 30s.")

    monkeypatch.setattr(speech_service, "transcribe_bytes", broken)

    response = client.post("/transcribe", files=FAKE_AUDIO)

    assert response.status_code == 422
    assert "30s" in response.json()["detail"]


def test_without_speech_libraries_the_endpoint_says_so(monkeypatch):
    monkeypatch.setattr(speech_service, "speech_available", lambda: False)

    response = client.post("/transcribe", files=FAKE_AUDIO)

    assert response.status_code == 503
    assert "not installed" in response.json()["detail"]


def test_no_speech_recognised_gives_422(monkeypatch):
    monkeypatch.setattr(speech_service, "transcribe_bytes", lambda d, f, language=None:
                        SimpleNamespace(text="", language=None, duration_s=2.0, processing_s=0.5))

    response = client.post("/classify/audio", files=FAKE_AUDIO)

    assert response.status_code == 422


def test_transcript_text_is_not_logged(fake_whisper, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="complaints")

    client.post("/transcribe", files=FAKE_AUDIO)

    assert "event=transcribed" in caplog.text
    assert "डिव्हाइस" not in caplog.text
