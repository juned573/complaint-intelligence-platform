"""
Whisper inference: turn speech into text.

Uses Hugging Face Transformers (PyTorch) and runs on CPU by default, which is what
the development laptop and cheap field devices have. The model is loaded once and
reused for every request.

Settings (environment variables or .env):
    WHISPER_MODEL   model name or local folder, default "openai/whisper-small"
                    (a fine-tuned checkpoint folder from Colab works here too)
    WHISPER_DEVICE  "cpu" (default) or "cuda"

Usage from the command line:
    python -m speech.transcribe path/to/clip.wav --language marathi
"""
import argparse
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np

from speech.quality import MAX_DURATION_S, SAMPLE_RATE

DEFAULT_MODEL = "openai/whisper-small"

# Names Whisper expects for the languages we support
LANGUAGES = {"hi": "hindi", "mr": "marathi", "en": "english"}

# Decoding settings (how the model picks each next word).
#   greedy     always the most likely word (fast, but can get stuck repeating itself)
#   no_repeat  greedy, but never repeat the same 3 words in a row
#   fallback   OpenAI Whisper's own approach: if the output looks repetitive (it
#              compresses too well) or unlikely, decode again with a little randomness
DECODING = {
    "greedy": {},
    "no_repeat": {"no_repeat_ngram_size": 3},
    "fallback": {"temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                 "compression_ratio_threshold": 2.4, "logprob_threshold": -1.0,
                 "do_sample": False},
}


@dataclass
class Transcript:
    text: str
    language: Optional[str]      # the language we asked for, or None if auto-detected
    duration_s: float            # length of the audio
    processing_s: float          # time spent transcribing

    @property
    def real_time_factor(self) -> float:
        """Processing time divided by audio length. Below 1.0 = faster than real time."""
        return self.processing_s / self.duration_s if self.duration_s else 0.0


class WhisperTranscriber:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu",
                 decoding: str = "greedy"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if decoding not in DECODING:
            raise ValueError(f"Unknown decoding '{decoding}'. Choose from {list(DECODING)}.")
        self.model_name = model_name
        self.device = device
        self.decoding = decoding
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)
        self.model.eval()
        self._torch = torch

    def transcribe(self, audio: Union[np.ndarray, str, Path],
                   language: Optional[str] = None) -> Transcript:
        """Transcribe one clip of up to 30 seconds.

        language: "hi", "mr", "en" (or Whisper's names), or None to let Whisper detect it.
        """
        if not isinstance(audio, np.ndarray):
            from speech.prepare_data import load_audio
            audio = load_audio(Path(audio))
        duration = len(audio) / SAMPLE_RATE
        if duration > MAX_DURATION_S:
            raise ValueError(f"Audio is {duration:.1f}s long; the maximum is {MAX_DURATION_S:.0f}s.")

        whisper_language = LANGUAGES.get(language, language) if language else None
        started = time.perf_counter()
        features = self.processor(audio, sampling_rate=SAMPLE_RATE,
                                  return_tensors="pt").input_features.to(self.device)
        with self._torch.inference_mode():
            ids = self.model.generate(features, language=whisper_language, task="transcribe",
                                      max_new_tokens=225, **DECODING[self.decoding])
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return Transcript(text=text, language=whisper_language, duration_s=round(duration, 2),
                          processing_s=round(time.perf_counter() - started, 2))


@lru_cache(maxsize=1)
def get_transcriber() -> WhisperTranscriber:
    """Load the model once per process (it takes several seconds and ~1 GB of memory)."""
    return WhisperTranscriber(
        model_name=os.getenv("WHISPER_MODEL", DEFAULT_MODEL),
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        decoding=os.getenv("WHISPER_DECODING", "greedy"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe an audio file with Whisper")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--language", default=None, help="hi, mr, en, or leave out to auto-detect")
    args = parser.parse_args()
    result = get_transcriber().transcribe(args.audio, language=args.language)
    print(result.text)
    print(f"({result.duration_s}s of audio, {result.processing_s}s to transcribe, "
          f"real-time factor {result.real_time_factor:.2f})")


if __name__ == "__main__":
    main()
