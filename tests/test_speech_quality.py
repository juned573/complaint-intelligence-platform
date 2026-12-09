"""
Tests for the audio quality checks and the automatic error tags,
using small synthetic signals instead of real recordings.
"""
import pytest

np = pytest.importorskip("numpy")

from speech.error_analysis import script_shares, tag_errors  # noqa: E402
from speech.quality import SAMPLE_RATE, check_clip, loudest_frame_db, rms_db  # noqa: E402

TEXT_5S = "मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ"   # a normal amount of text for 5 seconds


def tone(seconds: float, amplitude: float) -> np.ndarray:
    """A steady tone: constant loudness, so it is NOT speech-like."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def speechlike(seconds: float, amplitude: float, background: float = None) -> np.ndarray:
    """Bursts of sound (0.3 s 'syllables') with 0.2 s pauses over a quiet background,
    so loud and quiet parts alternate like real speech."""
    rng = np.random.default_rng(0)
    background = amplitude / 100 if background is None else background
    audio = (background * rng.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)
    step, burst = int(0.5 * SAMPLE_RATE), int(0.3 * SAMPLE_RATE)
    for start in range(0, len(audio) - burst, step):
        audio[start:start + burst] += tone(0.3, amplitude)
    return audio


# ---------- Quality checks ----------

def test_normal_clip_passes():
    report = check_clip(speechlike(5, 0.2), TEXT_5S)
    assert report.ok and report.problems == [] and report.warnings == []


def test_too_short_clip_is_excluded():
    assert "too_short" in check_clip(speechlike(0.5, 0.2), "हाँ").problems


def test_too_long_clip_is_excluded():
    assert "too_long" in check_clip(speechlike(31, 0.2), TEXT_5S * 6).problems


def test_silence_is_excluded():
    report = check_clip(np.zeros(5 * SAMPLE_RATE, dtype=np.float32), TEXT_5S)
    assert "silent" in report.problems


def test_quiet_speech_is_kept_with_a_warning():
    # Quiet overall (average below -45 dB), like a speaker far from the mic
    report = check_clip(speechlike(5, 0.006), TEXT_5S)
    assert report.ok
    assert "very_quiet" in report.warnings


def test_very_low_volume_speech_is_not_mistaken_for_silence():
    # Like FLEURS English: everything about 30 dB quieter, but the words still stand
    # well above the pauses, so it is speech, not silence
    report = check_clip(speechlike(5, 0.0015, background=0.00003), TEXT_5S)
    assert "silent" not in report.problems
    assert report.ok


def test_steady_hum_without_speech_is_silent():
    # A constant tone has no contrast between loud and quiet parts
    assert "silent" in check_clip(tone(5, 0.05), TEXT_5S).problems


def test_clipped_audio_is_excluded():
    audio = np.clip(tone(5, 3.0), -1.0, 1.0)
    assert "clipped" in check_clip(audio, TEXT_5S).problems


def test_empty_transcript_is_excluded():
    assert "empty_transcript" in check_clip(tone(5, 0.2), "").problems


def test_transcript_too_short_for_the_audio_is_excluded():
    assert "text_audio_mismatch" in check_clip(tone(20, 0.2), "हाँ").problems


def test_loudness_measures():
    assert rms_db(tone(1, 1.0)) == pytest.approx(-3.0, abs=0.1)   # a full-scale sine is about -3 dB
    assert loudest_frame_db(np.zeros(16000, dtype=np.float32)) == float("-inf")


# ---------- Error tags ----------

def test_empty_output():
    assert tag_errors("ऑर्डर नहीं आया", "") == ["empty_output"]


def test_wrong_script_urdu():
    assert "wrong_script" in tag_errors("मेरा ऑर्डर नहीं आया", "میرا آرڈر نہیں آیا")


def test_wrong_script_latin():
    assert "wrong_script" in tag_errors("मेरा ऑर्डर नहीं आया", "mera order nahi aaya")


def test_repetition_is_a_hallucination():
    assert "hallucination" in tag_errors("पैसे कट गए", "पैसे कट गए " * 4)


def test_much_shorter_output_is_truncated():
    assert "truncated" in tag_errors("मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ", "मेरा")


def test_different_numbers():
    assert "number_mismatch" in tag_errors("ऑर्डर 5 दिन लेट", "ऑर्डर 15 दिन लेट")


def test_code_switching_is_tagged():
    assert "english_words" in tag_errors("माझं payment fail झालं", "माझं पेमेंट फेल झालं")


def test_script_shares():
    shares = script_shares("नमस्ते hello")
    assert shares["devanagari"] > 0 and shares["latin"] > 0
