"""
Evaluate a Whisper model on prepared manifests and write a report.

For every clip that passed the quality checks:
- transcribe it (on CPU by default)
- score it against the reference with WER and CER
- tag the likely cause of any errors (speech/error_analysis.py)
- record how long it took (real-time factor)

Optionally (--classify), for clips that have an expected complaint category (your own
recordings), the transcript is also sent through the complaint classifier. That is
the measure that reflects real use: does a spoken complaint still end up in the right
category? It uses the Gemini quota, so it is off by default.

Outputs:
    data/results/{name}_predictions.csv   every clip (kept out of Git: it can contain
                                          your own recordings' text)
    reports/asr/{name}.md                 summary, per-language scores, error tags,
                                          worst public-dataset examples (committed)

Usage:
    python -m speech.evaluate_asr --manifests data/manifests/hi_test.csv data/manifests/mr_test.csv \
        --model openai/whisper-small --name whisper-small_baseline
"""
import argparse
import time
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

from speech.error_analysis import tag_errors
from speech.metrics import corpus_scores, utterance_scores
from speech.text_norm import normalize_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
REPORT_DIR = PROJECT_ROOT / "reports" / "asr"
LANG_NAMES = {"hi": "Hindi", "mr": "Marathi", "en": "English"}


def run(manifests, model_name, name, forced_language=True, limit=0, classify=False,
        decoding="greedy"):
    from speech.transcribe import WhisperTranscriber

    df = pd.concat([pd.read_csv(m, dtype=str, keep_default_na=False) for m in manifests],
                   ignore_index=True)
    skipped = df[df["keep"].str.lower() != "true"]
    df = df[df["keep"].str.lower() == "true"]
    if limit:
        df = df.groupby("lang", group_keys=False).head(limit)

    print(f"Loading {model_name} (decoding: {decoding}) ...")
    transcriber = WhisperTranscriber(model_name, decoding=decoding)
    classify_complaint = None
    if classify:
        from app.classifier import classify_complaint

    rows = []
    started = time.perf_counter()
    for i, r in enumerate(df.itertuples(index=False), 1):
        result = transcriber.transcribe(PROJECT_ROOT / r.audio_path,
                                        language=r.lang if forced_language else None)
        scores = utterance_scores(r.text_raw, result.text)
        row = {
            "utt_id": r.utt_id, "lang": r.lang, "source": r.source,
            "gender": getattr(r, "gender", ""),
            "duration_s": result.duration_s, "processing_s": result.processing_s,
            "reference": normalize_text(r.text_raw), "hypothesis": normalize_text(result.text),
            "wer": scores["wer"], "cer": scores["cer"],
            "tags": "|".join(tag_errors(r.text_raw, result.text)) if scores["wer"] else "",
            "warnings": getattr(r, "warnings", ""),
            "expected_category": r.expected_category, "predicted_category": "",
        }
        if classify_complaint and r.expected_category:
            row["predicted_category"] = classify_complaint(result.text).primary_category
        rows.append(row)
        print(f"[{i}/{len(df)}] {r.lang} WER={_pct(scores['wer'])} "
              f"({result.processing_s}s for {result.duration_s}s audio)")

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / f"{name}_predictions.csv", index=False, encoding="utf-8")
    report = build_report(results, skipped, model_name, name, forced_language,
                          time.perf_counter() - started, decoding)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    return results


def _pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def build_report(results, skipped, model_name, name, forced_language, seconds,
                 decoding="greedy") -> str:
    lines = [
        f"# ASR evaluation: {name}",
        "",
        f"- Model: `{model_name}`  |  Decoding: `{decoding}`  |  Language: "
        f"{'given to the model' if forced_language else 'auto-detected'}  |  Date: {date.today()}",
        f"- Clips scored: {len(results)}  |  Skipped by quality checks: {len(skipped)}  |  "
        f"Total run time: {seconds / 60:.1f} min on CPU",
        "",
        "## Scores",
        "",
        "| Language | Source | Clips | WER | CER | Avg. clip length | Real-time factor |",
        "|---|---|---|---|---|---|---|",
    ]
    for (lang, source), g in results.groupby(["lang", "source"]):
        s = corpus_scores(g["reference"], g["hypothesis"])
        rtf = g["processing_s"].sum() / g["duration_s"].sum()
        lines.append(f"| {LANG_NAMES.get(lang, lang)} | {source} | {s['clips']} | {_pct(s['wer'])} | "
                     f"{_pct(s['cer'])} | {g['duration_s'].mean():.1f}s | {rtf:.2f} |")
    lines += ["", "Real-time factor = processing time / audio length (below 1.0 is faster "
              "than real time).", ""]

    genders = results[results["gender"].isin(["male", "female"])] if "gender" in results else results.iloc[0:0]
    if len(genders):
        lines += ["## By speaker gender", "",
                  "An overall score can hide a model that works worse for one group of speakers.", "",
                  "| Language | Gender | Clips | WER | CER |", "|---|---|---|---|---|"]
        for (lang, gender), g in genders.groupby(["lang", "gender"]):
            s = corpus_scores(g["reference"], g["hypothesis"])
            lines.append(f"| {LANG_NAMES.get(lang, lang)} | {gender} | {s['clips']} | "
                         f"{_pct(s['wer'])} | {_pct(s['cer'])} |")
        lines.append("")

    quiet = results["warnings"].str.contains("very_quiet", na=False)
    if quiet.any():
        lines += ["## Very quiet recordings vs normal recordings", "",
                  "| Language | Recordings | Clips | WER | CER |", "|---|---|---|---|---|"]
        for lang, g in results.groupby("lang"):
            for label, part in (("very quiet", g[quiet[g.index]]), ("normal", g[~quiet[g.index]])):
                if len(part):
                    s = corpus_scores(part["reference"], part["hypothesis"])
                    lines.append(f"| {LANG_NAMES.get(lang, lang)} | {label} | {s['clips']} | "
                                 f"{_pct(s['wer'])} | {_pct(s['cer'])} |")
        lines.append("")

    lines += ["## Likely causes of errors (automatic tags)", "",
              "| Language | Tag | Clips |", "|---|---|---|"]
    for lang, g in results.groupby("lang"):
        counts = Counter(t for tags in g["tags"] for t in tags.split("|") if t)
        for tag, n in counts.most_common():
            lines.append(f"| {LANG_NAMES.get(lang, lang)} | {tag} | {n} |")
    lines.append("")

    classified = results[results["predicted_category"] != ""]
    if len(classified):
        correct = (classified["predicted_category"] == classified["expected_category"]).sum()
        lines += ["## Spoken complaints: category from the transcript", "",
                  f"{correct}/{len(classified)} spoken complaints got the expected category.", ""]

    worst = results[results["source"] == "fleurs"].sort_values("wer", ascending=False).head(10)
    lines += ["## Worst public-dataset clips (FLEURS)", "",
              "| Clip | WER | Tags | Reference | Model output |", "|---|---|---|---|---|"]
    for r in worst.itertuples(index=False):
        lines.append(f"| {r.utt_id} | {_pct(r.wer)} | {r.tags} | {r.reference} | {r.hypothesis} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Whisper with WER/CER")
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--name", required=True, help="name for the output files")
    parser.add_argument("--auto-language", action="store_true",
                        help="let Whisper detect the language instead of giving it")
    parser.add_argument("--limit", type=int, default=0, help="max clips per language (0 = all)")
    parser.add_argument("--classify", action="store_true",
                        help="also classify transcripts of clips with an expected category")
    parser.add_argument("--decoding", default="greedy", choices=["greedy", "no_repeat", "fallback"],
                        help="how the model picks each next word (see speech/transcribe.py)")
    args = parser.parse_args()
    run(args.manifests, args.model, args.name, not args.auto_language, args.limit, args.classify,
        args.decoding)


if __name__ == "__main__":
    main()
