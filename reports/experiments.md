# Experiment log: Whisper speech-to-text

Every experiment, what it tested, the result, and the decision. Each entry lists the
command to reproduce it. Per-clip predictions are in `data/results/` (not in Git);
summary reports are in `reports/asr/`.

Hardware for all CPU runs: AMD Ryzen 7 5700U (8 cores), 16 GB RAM, no GPU.

---

## Exp 1: Baseline, Whisper-small on Hindi (greedy decoding)

**Question:** how well does Whisper-small, as released, transcribe Hindi read speech?

**Setup:** FLEURS Hindi test, 150 random clips (seed 42), 149 after quality checks.
Language given to the model. Greedy decoding. Text normalised before scoring.

```
python -m speech.evaluate_asr --manifests data/manifests/hi_test.csv --model openai/whisper-small --name whisper-small_baseline_hi
```

**Result:** WER 67.7%, CER 32.8%, real-time factor 1.23 (slower than real time on CPU).
Report: `reports/asr/whisper-small_baseline_hi.md`.

**Error analysis:**
- 11 clips (7%) get stuck repeating one word ("आप आप आप ...", "तो तो तो ..."). They
  cause 22% of all word errors. Without them: WER 57.3%, CER 25.8%.
- Most remaining errors are spelling rather than wrong words: missing nukta
  (दस्तावेज़ -> दस्टवे), aspirated letters swapped (छोटी -> चोटी), vowel signs.
  That is why CER (about 26%) is much lower than WER (about 57%).
- Numbers read aloud are often wrong (18 clips tagged `number_mismatch`), e.g. "1967"
  came out as nonsense syllables.
- The 6 very quiet clips did not do worse (WER 55% vs 68%), but 6 clips is too few
  to conclude anything.

**Decision:** treat the looping separately (it is a decoding problem, Exp 2) from the
spelling errors (a model problem, for fine-tuning).

---

## Exp 2: Decoding settings against looping

**Question:** can a decoding change stop the looping without hurting normal clips?

**Setup:** the 11 looping clips plus 20 random normal clips (seed 7), Whisper-small.

| Decoding | Looping clips WER | Normal clips WER | Still looping | Avg. time per clip |
|---|---|---|---|---|
| greedy (baseline) | 185.5% | 57.4% | 11 of 11 | 14.8 s |
| no_repeat (no repeated 3 tokens) | 97.6% | 67.9% | 2 of 11 | 11.4 s |
| fallback (retry with temperature if the output is repetitive or unlikely) | 78.7% | 57.4% | 1 of 11 | 29.7 s |

```
python -m speech.evaluate_asr --manifests data/manifests/hi_decoding_subset.csv --model openai/whisper-small --decoding no_repeat --name decoding-test_hi_no_repeat
python -m speech.evaluate_asr --manifests data/manifests/hi_decoding_subset.csv --model openai/whisper-small --decoding fallback --name decoding-test_hi_fallback
```

**What did not work:** `no_repeat` fixed the worst clip from 414% to 43% WER when tried
alone, but on the larger set it made normal clips worse (57% -> 68%). It blocks repeated
3-token sequences, and Whisper splits Hindi words into sub-word tokens that repeat
legitimately inside normal sentences. One good example was not enough evidence.

**What worked:** `fallback` (the method from OpenAI's Whisper release) fixed 10 of the
11 loops and left normal clips unchanged, because it only re-decodes when the first
output looks wrong. The cost is time on those clips only (about 60 s instead of 20 s).

**Decision:** use `fallback` decoding from here on.

**Check on the full Hindi set (149 clips):**

```
python -m speech.evaluate_asr --manifests data/manifests/hi_test.csv --model openai/whisper-small --decoding fallback --name whisper-small_fallback_hi
```

| Decoding | WER | CER | Looping clips | Real-time factor |
|---|---|---|---|---|
| greedy | 67.7% | 32.8% | 11 | 1.23 |
| fallback | 58.2% | 25.0% | 2 | 1.69 |

The full-set result confirms the subset: about 10 points lower WER and 9 fewer looping
clips. The real-time factor went up, partly from the extra decoding on hard clips and
partly because the Marathi evaluation was running on the same CPU at the same time, so
the speed figure from this run is an upper bound rather than a clean measurement.

By gender: female 59.8% WER (73 clips), male 56.6% (76 clips). A small gap at this
sample size, no clear sign the model is worse for one group.
Report: `reports/asr/whisper-small_fallback_hi.md`.

---

## Exp 3: Baseline, Whisper-small on Marathi (fallback decoding)

**Question:** how does the same model do on Marathi, a language with much less
training data in Whisper?

```
python -m speech.evaluate_asr --manifests data/manifests/mr_test.csv --model openai/whisper-small --decoding fallback --name whisper-small_fallback_mr
```

**Result:** WER 108.0%, CER 43.7% on 146 clips (Hindi with the same setup: 58.2% / 25.0%).
Report: `reports/asr/whisper-small_fallback_mr.md`.

**Why WER is above 100%:** WER counts substituted, deleted and inserted words, so a model
that writes more words than were spoken can exceed 100%.

**Error breakdown** (share of reference words):

| | Hindi | Marathi |
|---|---|---|
| Output words compared with reference words | +1% | +21% |
| Substitutions | 47.9% | 83.9% |
| Deletions | 4.5% | 1.7% |
| Insertions | 5.8% | 22.4% |
| CER / CER ignoring spaces | 25.0% / 27.8% | 43.7% / 44.9% |

**What this shows:**
- My first guess was that word splitting was the main Marathi problem (e.g.
  रुग्णालयाने -> रुगना लया ने). The insertions confirm splitting happens and explain
  the WER above 100%, but CER barely changes when spaces are ignored, so the letters
  themselves are mostly wrong too. Splitting is not the main problem.
- The main problem is that the model does not know Marathi spelling and vocabulary
  well. It often writes Hindi words instead (पाँच for पाच, अच्छे), and 7 clips drifted
  into English or another script (`wrong_script`).
- Part of the measured error comes from the evaluation, not the model: 44 of 146
  Marathi references write numbers as digits ("802 11", "2 4ghz") while the model
  writes them as words (41 clips tagged `number_mismatch`). A number normaliser for
  Marathi would make the comparison fairer; it is listed as a known limitation.
- By gender (100 male, 46 female clips): male 111.3% WER, female 100.8%. Both are high;
  the gap is in the opposite direction from the clip imbalance and not large enough to
  conclude a bias.

**Decision:** fine-tune on Marathi. The errors point to missing language knowledge,
which is what training on Marathi speech addresses, while the decoding fix from Exp 2
is already in place.
