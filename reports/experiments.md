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

---

## Exp 4: Full fine-tuning of Whisper-small on Marathi

**Question:** does training on Marathi speech fix the base model's Marathi errors, and
where does it start to overfit?

**Setup:** all weights trained (full fine-tuning) on FLEURS Marathi train, 3,254 clips
after quality checks. 1,000 steps, batch size 16 (about 5 passes over the data),
learning rate 1e-5 with 200 warm-up steps, fp16, gradient checkpointing. Validation on
200 dev clips every 200 steps; the checkpoint with the lowest dev WER is kept. Free
Colab T4 GPU, about 1 hour.

```
python -m speech.finetune_whisper --lang mr --model openai/whisper-small --max-steps 1000 --eval-steps 200 --output models/whisper-small-mr
```

Notebook: `notebooks/finetune_whisper_colab.ipynb`. Curves and history:
`reports/finetune/`.

![Learning curves](finetune/learning_curves.png)

| Step | Validation loss | Dev WER | Dev CER |
|---|---|---|---|
| before training | | 122.0% | |
| 200 | 0.438 | 58.4% | 18.8% |
| 400 | 0.360 | 50.0% | 15.4% |
| 600 | 0.356 | 47.0% | 14.4% |
| 800 | 0.378 | 46.9% | 14.3% |
| 1000 | 0.392 | 46.7% | 14.3% |

**Reading the curves:**
- Training loss fell from about 1.05 to 0.06; validation loss bottomed out at steps
  400-600 and then rose. The widening gap after step 600 is overfitting: the model keeps
  fitting the training clips but gets slightly worse at predicting unseen ones.
- Dev WER kept creeping down after step 600 (47.0% -> 46.7%) while validation loss rose.
  Loss also measures confidence: after 600 steps the model becomes more confident on
  tokens it gets wrong, which raises the loss, while the words it outputs barely change,
  so WER stays flat.
- So the last 400 steps added almost nothing. With the same data, stopping around step
  600 would give the same accuracy for 60% of the compute and a less over-confident
  model. More training data, rather than more steps, is what would help next.
- The kept checkpoint is step 1000 (lowest dev WER), the automatic rule. Its difference
  from step 600 is within noise for 200 clips.

**Test-set result** (the same 146 FLEURS Marathi test clips and fallback decoding as Exp 3;
the test split was never used during training or checkpoint selection):

```
python -m speech.evaluate_asr --manifests data/manifests/mr_test.csv --model models/whisper-small-mr --decoding fallback --name whisper-small-mr-finetuned_fallback_mr
```

| Marathi test | Base Whisper-small | Fine-tuned | Change |
|---|---|---|---|
| WER | 108.0% | 43.3% | -64.7 points |
| CER | 43.7% | 13.9% | -29.8 points |
| Looping clips | 9 | 0 | |
| Wrong script / drifting into English | 7 | 0 | |
| `number_mismatch` clips | 41 | 30 | |
| Real-time factor (CPU) | 1.61 | 1.05 | |

Report: `reports/asr/whisper-small-mr-finetuned_fallback_mr.md`. The real-time factor
improved partly because fewer clips needed re-decoding and partly because the baseline
run shared the CPU with another evaluation.

**A gap between male and female speakers appeared:**

| | Female | Male |
|---|---|---|
| Test clips | 46 | 100 |
| WER before -> after | 100.8% -> 25.4% | 111.3% -> 51.5% |
| CER before -> after | 38.0% -> 7.7% | 46.3% -> 16.7% |
| WER without clips containing digits | 24.9% | 50.0% |
| Median clip WER | 23.0% | 50.9% |
| Same 6 sentences read by both | 20.5% | 54.3% |
| Average loudness | -41.6 dBFS | -27.4 dBFS |
| Share of FLEURS Marathi train clips | 57% | 43% |

Checks before believing it: the gap is not caused by numbers, by a few very bad clips
(male WER is 49.7% without its 5 worst), or by different sentences (it holds on
sentences read by both). Both groups improved a lot and neither got worse, but female
speakers improved much more.

Possible causes, which this data cannot separate: the training data leans female (57%),
and the male test clips look like a different recording setup or a small number of
speakers (much louder on average). FLEURS has no speaker IDs, so "male" here may mean
"a few particular men", and speaker and gender effects are mixed together.

Next steps: cluster clips by speaker using voice embeddings to report per-speaker error,
rebalance or oversample male speech in training, and add more male speakers from other
Marathi datasets (Common Voice, AI4Bharat Kathbath). Until then, the model should not be
assumed to work equally well for all speakers.

**Decision:** keep the fine-tuned model as the Marathi model (it is better for everyone
than the base model) and report the gap as a known limitation in the model card.

**Did training on Marathi only hurt the other languages? (forgetting check)**

```
python -m speech.evaluate_asr --manifests data/manifests/hi_test.csv --model models/whisper-small-mr --decoding fallback --name whisper-small-mr-finetuned_fallback_hi
python -m speech.evaluate_asr --manifests data/manifests/en_test.csv --model openai/whisper-small --decoding fallback --name whisper-small_fallback_en
```

| Hindi test (149 clips) | Base model | Marathi fine-tuned |
|---|---|---|
| WER | 58.2% | 75.9% |
| CER | 25.0% | 27.2% |
| Clips worse / better | | 125 / 8 |

Yes, for Hindi. The model now writes Hindi as if it were Marathi: है becomes the Marathi
spelling हे (33 times) or the Marathi word आहे, कई becomes काही and लोग becomes लोक, the Hindi
न in लेने/बनाने becomes the Marathi ण, and words are joined the way Marathi attaches
endings (के लिए -> केलीये). The letters stay mostly right (CER +2 points) but many words now
carry Marathi spellings (WER +18 points). This is catastrophic forgetting: the two
languages share a script and many sounds, so learning one pushed the other aside.

English baseline for the same check: the base model gets 6.4% WER / 2.8% CER on 150 FLEURS
English clips (female 6.5%, male 6.2%), so English is already good and is the number to
protect. The Marathi model on the same English clips:

```
python -m speech.evaluate_asr --manifests data/manifests/en_test.csv --model models/whisper-small-mr --decoding fallback --name whisper-small-mr-finetuned_fallback_en
```

| English test (150 clips) | Base model | Marathi fine-tuned |
|---|---|---|
| WER | 6.4% | 7.2% |
| CER | 2.8% | 3.2% |

English got only slightly worse. Hindi and Marathi share the Devanagari script and many
sounds, so the model confused them; English uses a different alphabet, which keeps it
apart.

**Consequence:** a Marathi-only model cannot replace the base model in an app that
receives Hindi, Marathi and mixed complaints. That leads to Exp 5: train Hindi and Marathi
together, mix in some English so it is not forgotten, and balance male and female
speakers.


---

## Exp 5: Hindi + Marathi together, English replay, gender-balanced

**Question:** can one model improve Hindi and Marathi together without forgetting
English, and does hearing male and female speakers equally often close the gap from
Exp 4?

**Setup:** full fine-tuning of Whisper-small on FLEURS Hindi train (2,115 clips) and
Marathi train (3,254), plus 596 English train clips mixed in only so English is not
forgotten (replay). Clips are drawn by weight so Hindi and Marathi each get 42.5% of the
draws and English 15%, and within each language men and women are drawn equally often
(the under-represented group is repeated more; nothing is dropped). 1,500 steps, batch
16 (about 4 passes), learning rate 1e-5, 200 warm-up steps. Validation every 250 steps
on 100 dev clips per language, with the language detected by the model rather than
given. The checkpoint with the lowest average Hindi/Marathi dev WER is kept. Free Colab
T4, 88 minutes of training.

```
python -m speech.finetune_whisper --langs hi mr --replay en --balance-gender --max-steps 1500 --eval-steps 250 --max-dev 100 --output models/whisper-small-hi-mr
```

Training mix as printed by the script:

| Language | Gender | Clips | Share of draws |
|---|---|---|---|
| Hindi | female | 867 | 0.212 |
| Hindi | male | 1,248 | 0.212 |
| Marathi | female | 1,865 | 0.212 |
| Marathi | male | 1,389 | 0.212 |
| English | female | 362 | 0.075 |
| English | male | 234 | 0.075 |

**Dev results (WER, 100 clips per language):**

| Step | Hindi | Marathi | English | Validation loss |
|---|---|---|---|---|
| before training | 71.3% | 125.8% | 7.9% | |
| 250 | 37.2% | 62.5% | 7.5% | 0.367 |
| 500 | 31.7% | 50.8% | 8.3% | 0.327 |
| 750 | 28.7% | 49.2% | 8.8% | 0.319 |
| 1000 | 28.5% | 47.5% | 8.3% | 0.318 |
| 1250 (kept) | 26.6% | 45.1% | 8.2% | 0.322 |
| 1500 | 27.6% | 44.7% | 8.5% | 0.322 |

**Reading it:**
- Hindi improved from 71% to 27% dev WER, where the Marathi-only model of Exp 4 had made
  Hindi worse. Training the two together removed the forgetting.
- Marathi reached about 45% dev WER, close to the Marathi-only model (46.7% on its
  200-clip dev set), so sharing the training with Hindi did not cost Marathi.
- English stayed at about 8% (7.9% before), so the replay did its job.
- Validation loss was lowest at step 1000 and flat afterwards, later than in Exp 4
  (step 600), which fits having almost twice as much training data.
- The "missing keys ... proj_out.weight" message when the best checkpoint is reloaded is
  expected: Whisper's output layer shares its weights with the token embeddings, so it
  is rebuilt from them.

**What happened to the first run:** it finished, but the model was written to Colab's
temporary disk and was lost when the session expired, before it could be downloaded.
The numbers above come from its saved log. The run is repeated with identical settings
and the output written to Google Drive, so the test-set evaluation (and the check of the
male/female gap) uses the same configuration.

**Test-set results:** pending the re-run.