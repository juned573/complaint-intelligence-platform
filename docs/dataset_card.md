# Dataset card: speech evaluation and training data

This describes the audio data used to evaluate and fine-tune Whisper for spoken
complaints in Hindi and Marathi, how it was prepared, and how it is protected.

## Sources

| Source | Languages | Licence | Used for |
|---|---|---|---|
| Google FLEURS (`google/fleurs` on Hugging Face) | Hindi (`hi_in`), Marathi (`mr_in`) | CC-BY-4.0 | Evaluation (test split), fine-tuning (train split), model selection (dev split) |
| My own recordings of complaints | Hindi, Marathi, mixed with English | Recorded by me, with my consent, for this project only | Evaluation on real complaint-style speech |

FLEURS is read speech: speakers read Wikipedia-style sentences aloud. That is cleaner
and more formal than real complaints, which is why the evaluation also includes my own
recordings of informal, mixed-language complaints recorded on a laptop/phone microphone.

## Preparation (`speech/prepare_data.py`)

1. Transcript tables for train, dev and test are downloaded for each language.
2. **Leakage check:** FLEURS has no speaker IDs, but several speakers read the same
   sentence. A sentence that appeared in both training and test data would let the
   model memorise test answers. The script counts sentences shared between splits
   and drops any shared sentence from dev and test.
3. A random subset per split can be taken (`--max-per-split`, fixed seed 42) so the
   CPU evaluation finishes in reasonable time. The evaluation runs use 150 clips per
   language.
4. Only the selected clips are extracted from the audio archives, as 16 kHz mono WAV.
5. Each clip goes through the quality checks below.
6. A manifest CSV is written per language and split (`data/manifests/{lang}_{split}.csv`)
   with the audio path, duration, loudness, quality result, raw and normalised text.

## Quality checks (`speech/quality.py`)

Clips with a **problem** are excluded; clips with a **warning** are kept but flagged.

| Check | Rule | Result |
|---|---|---|
| too_short | under 1 second | excluded |
| too_long | over 30 seconds (Whisper reads at most 30 s at a time) | excluded |
| silent | the loud parts stand less than 10 dB above the quiet parts (95th vs 10th percentile of 25 ms frames), or nothing above -80 dBFS | excluded |
| very_quiet | average loudness below -45 dBFS, but louder moments exist | **kept, flagged** |
| clipped | more than 1% of samples at full scale | excluded |
| empty_transcript | no text | excluded |
| text_audio_mismatch | under 2 or over 30 characters per second of audio | excluded |

**A decision worth noting:** the first version excluded every clip with an average
below -45 dBFS as "silent". Checking the 6 Hindi clips it flagged showed they were
real speech, about 20-25 dB quieter than typical clips (their loudest moments were
-40 to -47 dBFS, while true silence stays below -60). Quiet recordings are common in
field conditions, so excluding them would make the evaluation look better than real
use. They are now kept with a `very_quiet` warning, and the evaluation reports their
error rate separately.

**A second correction:** the next version still used a fixed level for silence (loudest
25 ms below -60 dBFS). Adding FLEURS English showed it is recorded about 28 dB quieter
than Hindi (median loudness -59.9 vs -31.6 dBFS), and that rule excluded an English clip
with a full sentence of speech. Silence is now judged by contrast: in a recording with
speech the words stand well above the pauses, while silence or a steady hum stays at
one level, whatever the recording volume. Re-running the checks kept exactly the same
Hindi and Marathi clips as before, so earlier results are unaffected. The `very_quiet`
warning still uses a fixed level, so it flags most English clips; it describes the
recording level, not a problem.

| Subset (150 random clips, seed 42) | Kept | Excluded | Kept with `very_quiet` | Male / female clips | Avg. length |
|---|---|---|---|---|---|
| Hindi test | 149 | 1 (too_long) | 6 | 76 / 74 | 11.5 s |
| Marathi test | 146 | 4 (too_long) | 8 | 100 / 50 | 13.9 s |
| English test | 150 | 0 | 117 | 49 / 101 | 9.5 s |

English is used only to check that fine-tuning on Hindi and Marathi does not make the
model forget English.

The Marathi subset has twice as many male as female clips, so the evaluation reports
WER by gender as well as overall, to check the model is not worse for one group.

The leakage check found no sentence shared between train, dev and test for either
language.

## Downloading on an unreliable connection

The Marathi test archive (720 MB) failed twice mid-download on the development
connection (a decoding error, then "connection reset by the remote host"). The
download step now retries up to 8 times with increasing waits and resumes partial
files, which got it through on the third run.

## Text normalisation (`speech/text_norm.py`)

Before scoring, both the reference and the model output are converted to Unicode NFC,
lower-cased, and stripped of punctuation (including the Devanagari danda । and ॥).
Vowel signs and the virama are kept, since they are part of Devanagari letters.

## Data protection

- Audio files, manifests and per-clip predictions live in `data/`, which is excluded
  from Git (`.gitignore`). Only aggregate reports and public-dataset examples are
  committed.
- My own recordings contain my voice. They are used only for this project, are not
  uploaded anywhere, and can be deleted at any time by deleting `data/audio/own/`.
- The API and logs never store audio or transcripts; logs record only lengths and
  timings (see `README.md`, Logging).
- No health or child data is used in this project.

## Reproducing

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-speech.txt
python -m speech.prepare_data --langs hi mr --splits test --max-per-split 150
```
