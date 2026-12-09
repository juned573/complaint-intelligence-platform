"""
Optional speech-to-text for the API.

The speech libraries (PyTorch, Transformers) are large and are not installed on the
text-only deployment (Vercel). This module only imports them when audio actually
arrives, so the rest of the app keeps working without them, and the audio endpoints
answer "speech not available" instead of crashing the app.
"""
import os
import tempfile
from pathlib import Path
from typing import Optional

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB, comfortably more than 30 seconds of audio


class SpeechUnavailable(RuntimeError):
    """The speech libraries are not installed in this environment."""


def speech_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def transcribe_bytes(data: bytes, filename: str, language: Optional[str] = None):
    """Transcribe an uploaded audio file. Returns a speech.transcribe.Transcript.

    Raises SpeechUnavailable if the libraries are missing, ValueError if the audio
    is too long or cannot be read.
    """
    if not speech_available():
        raise SpeechUnavailable("Speech-to-text is not installed on this server.")

    from speech.prepare_data import load_audio
    from speech.transcribe import get_transcriber

    suffix = Path(filename or "audio").suffix or ".wav"
    # Written to a temporary file only to decode it, then deleted straight away
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        try:
            audio = load_audio(tmp_path)
        except Exception as e:
            raise ValueError("The audio file could not be read. Please upload WAV, FLAC, "
                             "OGG or MP3.") from e
        return get_transcriber().transcribe(audio, language=language)
    finally:
        os.unlink(tmp_path)
