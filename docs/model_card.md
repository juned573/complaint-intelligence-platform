# Model card: speech-to-text for spoken complaints

## Model

- **Base model:** `openai/whisper-small` (244M parameters, MIT licence), used through
  Hugging Face Transformers (PyTorch).
- **Decoding:** `fallback` (re-decode with temperature when the output is repetitive or
  unlikely). Chosen in Exp 2 of `reports/experiments.md`.
- **Fine-tuned version (Marathi):** Whisper-small fully fine-tuned on FLEURS Marathi train
  (3,254 clips, 1,000 steps, batch 16, learning rate 1e-5, free Colab T4, about 1 hour),
  keeping the checkpoint with the lowest dev WER. Script: `speech/finetune_whisper.py`,
  notebook: `notebooks/finetune_whisper_colab.ipynb`, curves: `reports/finetune/`.
  The weights (about 1 GB) are not in Git.

## Intended use

Transcribing short spoken complaints (up to 30 seconds) in Hindi, Marathi and mixed
Hindi/Marathi with English, so they can be classified by the complaint workflow. The
transcript is an input to classification and to a human reviewer, not a legal record.

Not intended for: long recordings, languages other than Hindi/Marathi/English, or any
decision made on the transcript alone without the review step for low-confidence cases.

## Evaluation data

FLEURS read speech, 150 random test clips per language (149 Hindi and 146 Marathi after
quality checks). See `docs/dataset_card.md`. Own recordings of informal complaints are
planned as a second evaluation set closer to real use (`docs/recording_guide.md`).

## Results (fallback decoding, CPU)

| Model | Language | Clips | WER | CER | Real-time factor |
|---|---|---|---|---|---|
| Whisper-small (base) | Hindi | 149 | 58.2% | 25.0% | 1.69 |
| Whisper-small (base) | Marathi | 146 | 108.0% | 43.7% | 1.61 |
| **Whisper-small fine-tuned on Marathi** | Marathi | 146 | **43.3%** | **13.9%** | 1.05 |

Fine-tuning removed the looping and the drift into other scripts on Marathi and cut CER
from 43.7% to 13.9%. Details and learning curves: Exp 3 and Exp 4 in
`reports/experiments.md`.

By gender (WER): Hindi base female 59.8% / male 56.6%; Marathi base female 100.8% /
male 111.3%; **Marathi fine-tuned female 25.4% / male 51.5%**.

Real-time factor above 1 means transcription is slower than the audio on this laptop
CPU (AMD Ryzen 7 5700U): a 10 second complaint takes about 15 to 17 seconds. These
runs shared the CPU with another evaluation, so the speed is an upper bound.

## Known weaknesses

- **Male vs female speakers (fine-tuned Marathi model):** WER is about twice as high on
  male test clips (51.5%) as on female ones (25.4%), also on the same sentences. Possible
  causes are a female-leaning training set (57%) and male test clips that seem to come
  from a different recording setup or a few speakers; FLEURS has no speaker IDs, so
  these cannot be separated yet. Do not assume equal accuracy for all speakers.
- **Spelling:** the model often hears the right word but spells it wrong (nukta, vowel
  signs, aspirated letters). That is why CER is much lower than WER.
- **Marathi:** many Marathi words come out as Hindi words, some words are split into
  pieces, and a few clips drift into English. Marathi is the main target for
  fine-tuning.
- **Numbers:** spoken numbers are often wrong, and references that write digits do not
  match outputs that write words.
- **Looping:** with plain greedy decoding about 7% of Hindi clips got stuck repeating a
  word. Fallback decoding reduced this from 11 to 2 clips, at the cost of extra time on
  those clips.
- **Speed:** slower than real time on a laptop CPU.

## Evaluation limitations

- FLEURS is clean read speech of formal sentences. Real complaints are informal,
  mixed-language and recorded in noisier places, so real-world error rates are likely
  higher. The planned own-recordings set addresses part of this.
- 150 clips per language gives a rough estimate; small differences between settings
  should not be over-read.
- No number normalisation, so number-heavy references are penalised.

## Data protection

Audio and transcripts are not logged or stored by the API (only lengths and timings).
Evaluation audio and per-clip predictions stay in `data/`, excluded from Git. See
`docs/dataset_card.md` and `RISK_ASSESSMENT.md`.
