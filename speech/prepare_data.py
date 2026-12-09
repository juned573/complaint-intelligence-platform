"""
Prepare speech data for evaluation and training.

Sources:
- Google FLEURS (Hindi and Marathi), from Hugging Face "google/fleurs", licence CC-BY-4.0
- Your own recordings, listed in a metadata CSV (see docs/dataset_card.md)

Steps for FLEURS:
1. Download the transcript tables (TSV) for train, dev and test.
2. Check that no sentence appears in more than one split. Several speakers read the
   same sentence, so a sentence shared across splits would leak test text into training.
3. Optionally keep a random subset per split (--max-per-split) to fit CPU time.
4. Download the audio archive for each requested split and extract only the kept clips.
5. Run the quality checks from speech/quality.py on every clip.
6. Write a manifest CSV per language and split: data/manifests/{lang}_{split}.csv

Usage (from the project folder):
    python -m speech.prepare_data --langs hi mr --splits test --max-per-split 150
    python -m speech.prepare_data --own data/own_recordings/metadata.csv
"""
import argparse
import os
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from speech.quality import SAMPLE_RATE, check_clip
from speech.text_norm import normalize_text

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"
MANIFEST_DIR = DATA_DIR / "manifests"

FLEURS_REPO = "google/fleurs"
FLEURS_CODES = {"hi": "hi_in", "mr": "mr_in", "en": "en_us"}
TSV_COLUMNS = ["sentence_id", "file_name", "raw_transcription", "transcription",
               "phonemes", "num_samples", "gender"]
SPLITS = ("train", "dev", "test")


# ---------- Audio helpers ----------

def load_audio(path: Path) -> np.ndarray:
    """Read any audio file as 16 kHz mono float32."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        import librosa  # handles formats soundfile cannot read (mp3, m4a with ffmpeg)
        audio, sr = librosa.load(str(path), sr=None, mono=True)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


# ---------- FLEURS ----------

def download(filename: str, attempts: int = 8) -> str:
    """Download a file from the FLEURS repo, retrying when the connection drops.
    Partial downloads are resumed, so each retry continues where the last one stopped."""
    import time

    from huggingface_hub import hf_hub_download

    for attempt in range(1, attempts + 1):
        try:
            return hf_hub_download(FLEURS_REPO, filename, repo_type="dataset")
        except Exception as e:  # network errors come in many types (OSError, httpx, ...)
            if attempt == attempts:
                raise
            wait = min(10 * attempt, 60)
            print(f"Download of {filename} interrupted ({type(e).__name__}); "
                  f"retry {attempt}/{attempts - 1} in {wait}s")
            time.sleep(wait)


def read_fleurs_tsv(lang: str, split: str) -> pd.DataFrame:
    code = FLEURS_CODES[lang]
    path = download(f"data/{code}/{split}.tsv")
    df = pd.read_csv(path, sep="\t", header=None, names=TSV_COLUMNS,
                     quoting=3, dtype=str, keep_default_na=False)
    df["split"] = split
    return df


def check_sentence_leakage(tables: dict) -> dict:
    """Count sentences shared between splits. All counts should be zero."""
    ids = {split: set(df["sentence_id"]) for split, df in tables.items()}
    overlaps = {}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps[f"{a}-{b}"] = len(ids[a] & ids[b])
    return overlaps


def extract_clips(lang: str, split: str, file_names: set, out_dir: Path) -> None:
    """Download the split's audio archive and extract only the requested files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = {f for f in file_names if not (out_dir / f).exists()}
    if not missing:
        return
    code = FLEURS_CODES[lang]
    archive = download(f"data/{code}/audio/{split}.tar.gz")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in missing:
                with tar.extractfile(member) as src, open(out_dir / name, "wb") as dst:
                    dst.write(src.read())
                missing.discard(name)
                if not missing:
                    break


def prepare_fleurs(lang: str, splits: list, max_per_split: int, seed: int) -> None:
    tables = {s: read_fleurs_tsv(lang, s) for s in SPLITS}
    leakage = check_sentence_leakage(tables)
    print(f"[{lang}] sentences shared between splits: {leakage}")
    if any(leakage.values()):
        print(f"[{lang}] WARNING: sentence overlap found; shared sentences are dropped from dev/test")

    train_sentences = set(tables["train"]["sentence_id"])
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    for split in splits:
        df = tables[split]
        if split != "train":
            df = df[~df["sentence_id"].isin(train_sentences)]
        if max_per_split and len(df) > max_per_split:
            df = df.sample(n=max_per_split, random_state=seed)

        out_dir = AUDIO_DIR / lang / split
        extract_clips(lang, split, set(df["file_name"]), out_dir)

        rows = []
        for r in df.itertuples(index=False):
            path = out_dir / r.file_name
            if not path.exists():
                print(f"[{lang}/{split}] missing audio, skipped: {r.file_name}")
                continue
            audio = load_audio(path)
            qc = check_clip(audio, r.transcription)
            rows.append({
                "utt_id": f"fleurs_{lang}_{split}_{Path(r.file_name).stem}",
                "lang": lang,
                "split": split,
                "source": "fleurs",
                "sentence_id": r.sentence_id,
                "gender": r.gender.lower(),
                "audio_path": _relative(path),
                "duration_s": round(qc.duration_s, 2),
                "rms_db": round(qc.rms_db, 1),
                "loudest_frame_db": round(qc.loudest_frame_db, 1),
                "clipped_ratio": round(qc.clipped_ratio, 4),
                "chars_per_second": round(qc.chars_per_second, 1),
                "problems": "|".join(qc.problems),
                "warnings": "|".join(qc.warnings),
                "keep": qc.ok,
                "text_raw": r.raw_transcription,
                "text_norm": normalize_text(r.transcription),
                "expected_category": "",
            })

        manifest = pd.DataFrame(rows)
        out = MANIFEST_DIR / f"{lang}_{split}.csv"
        manifest.to_csv(out, index=False, encoding="utf-8")
        kept = int(manifest["keep"].sum()) if len(manifest) else 0
        print(f"[{lang}/{split}] {len(manifest)} clips, {kept} passed quality checks -> {_relative(out)}")


# ---------- Own recordings ----------

def prepare_own(metadata_csv: Path) -> None:
    """Convert your own recordings to 16 kHz WAV, check them and write data/manifests/own.csv.

    metadata CSV columns: file, lang, transcript, expected_category
    (file paths are relative to the metadata file's folder)
    """
    meta = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False)
    out_dir = AUDIO_DIR / "own"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in meta.itertuples(index=False):
        src = metadata_csv.parent / r.file
        audio = load_audio(src)
        wav = out_dir / (Path(r.file).stem + ".wav")
        sf.write(str(wav), audio, SAMPLE_RATE)
        qc = check_clip(audio, r.transcript)
        rows.append({
            "utt_id": f"own_{Path(r.file).stem}",
            "lang": r.lang,
            "split": "test",
            "source": "own",
            "sentence_id": "",
            "gender": "",
            "audio_path": _relative(wav),
            "duration_s": round(qc.duration_s, 2),
            "rms_db": round(qc.rms_db, 1),
            "loudest_frame_db": round(qc.loudest_frame_db, 1),
            "clipped_ratio": round(qc.clipped_ratio, 4),
            "chars_per_second": round(qc.chars_per_second, 1),
            "problems": "|".join(qc.problems),
            "warnings": "|".join(qc.warnings),
            "keep": qc.ok,
            "text_raw": r.transcript,
            "text_norm": normalize_text(r.transcript),
            "expected_category": getattr(r, "expected_category", ""),
        })

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / "own.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"[own] {len(rows)} clips -> {_relative(out)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--langs", nargs="*", default=["hi", "mr"], choices=list(FLEURS_CODES))
    parser.add_argument("--splits", nargs="*", default=["test"], choices=list(SPLITS))
    parser.add_argument("--max-per-split", type=int, default=150,
                        help="random subset size per split (0 = all clips)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--own", type=Path, help="metadata CSV of your own recordings")
    args = parser.parse_args()

    if args.own:
        prepare_own(args.own)
    else:
        for lang in args.langs:
            prepare_fleurs(lang, args.splits, args.max_per_split, args.seed)


if __name__ == "__main__":
    main()
