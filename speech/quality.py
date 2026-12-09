"""
Quality checks for audio clips and their transcripts.

Field recordings are often too short, silent, clipped (too loud) or paired with a
wrong or empty transcript. These checks flag such clips before they are used for
training or evaluation. Each check is a small function so it can be tested alone.
"""
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16_000

# Thresholds (documented in docs/dataset_card.md)
MIN_DURATION_S = 1.0
MAX_DURATION_S = 30.0          # Whisper reads at most 30 seconds at a time
MIN_SPEECH_CONTRAST_DB = 10.0  # loud parts must stand this far above the background
DIGITAL_SILENCE_DB = -80.0     # loudest 25 ms below this: nothing at all was recorded
QUIET_RMS_DB = -45.0           # average below this: very quiet, kept but flagged
# Why contrast and not a fixed level: FLEURS English is recorded about 28 dB quieter than
# FLEURS Hindi, so a fixed level marked real (quiet) English speech as silence. In a
# recording with speech the words stand well above the pauses; in silence everything is
# about the same level, whatever the recording volume.
MAX_CLIPPED_RATIO = 0.01       # more than 1% of samples at full scale = clipping
FRAME = 400                    # 25 ms at 16 kHz
MIN_CHARS_PER_SECOND = 2.0     # far fewer characters than expected for the speech
MAX_CHARS_PER_SECOND = 30.0    # far more characters than anyone can say


def duration_seconds(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    return len(audio) / float(sample_rate)


def rms_db(audio: np.ndarray) -> float:
    """Loudness in decibels relative to full scale (0 dB = maximum)."""
    if audio.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * np.log10(rms) if rms > 0 else float("-inf")


def _frame_db(audio: np.ndarray, frame: int = FRAME) -> np.ndarray:
    """Loudness of each 25 ms frame in dB (very low floor instead of minus infinity)."""
    usable = len(audio) // frame * frame
    if usable == 0:
        return np.array([rms_db(audio)])
    frames = audio[:usable].reshape(-1, frame).astype(np.float64)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10))


def loudest_frame_db(audio: np.ndarray, frame: int = FRAME) -> float:
    """Loudness of the loudest 25 ms."""
    if audio.size == 0 or not np.any(audio):
        return float("-inf")
    return float(_frame_db(audio, frame).max())


def speech_contrast_db(audio: np.ndarray, frame: int = FRAME) -> float:
    """How far the loud parts (95th percentile frame) stand above the quiet parts
    (10th percentile frame). High for speech at any volume, near zero for silence or a
    steady hum."""
    db = _frame_db(audio, frame)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def clipped_ratio(audio: np.ndarray, threshold: float = 0.999) -> float:
    """Share of samples at (almost) full scale, a sign of distorted recording."""
    if audio.size == 0:
        return 0.0
    return float(np.mean(np.abs(audio) >= threshold))


@dataclass
class QualityReport:
    duration_s: float
    rms_db: float
    loudest_frame_db: float
    clipped_ratio: float
    chars_per_second: float
    problems: list = field(default_factory=list)   # clip is excluded
    warnings: list = field(default_factory=list)   # clip is kept, but flagged for analysis

    @property
    def ok(self) -> bool:
        return not self.problems


def check_clip(audio: np.ndarray, transcript: str, sample_rate: int = SAMPLE_RATE) -> QualityReport:
    """Run every check on one clip.

    problems -> the clip is excluded (unusable for training or scoring)
    warnings -> the clip is kept, so the evaluation stays realistic, but it is
                flagged so errors on such clips can be analysed separately
    """
    duration = duration_seconds(audio, sample_rate)
    loudness = rms_db(audio)
    peak_frame = loudest_frame_db(audio)
    contrast = speech_contrast_db(audio)
    clipped = clipped_ratio(audio)
    text_len = len((transcript or "").replace(" ", ""))
    cps = text_len / duration if duration > 0 else 0.0

    problems, warnings = [], []
    if duration < MIN_DURATION_S:
        problems.append("too_short")
    if duration > MAX_DURATION_S:
        problems.append("too_long")
    if peak_frame < DIGITAL_SILENCE_DB or contrast < MIN_SPEECH_CONTRAST_DB:
        problems.append("silent")
    elif loudness < QUIET_RMS_DB:
        warnings.append("very_quiet")
    if clipped > MAX_CLIPPED_RATIO:
        problems.append("clipped")
    if text_len == 0:
        problems.append("empty_transcript")
    elif duration > 0 and not (MIN_CHARS_PER_SECOND <= cps <= MAX_CHARS_PER_SECOND):
        problems.append("text_audio_mismatch")

    return QualityReport(duration, loudness, peak_frame, clipped, cps, problems, warnings)
