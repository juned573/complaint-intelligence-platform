"""
Internal review tool: listen to clips, compare Whisper's output with the reference,
and record a verdict for each clip.

Run (from the project folder):
    python -m uvicorn speech.review_app:app --port 8003
Then open http://127.0.0.1:8003

It reads the predictions written by speech/evaluate_asr.py (data/results/*_predictions.csv)
and saves verdicts to data/review/{name}_review.csv. Everything stays on this machine.
It is an internal tool: it is not part of the public app and has no login.
"""
import csv
import difflib
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
MANIFEST_DIR = DATA_DIR / "manifests"
REVIEW_DIR = DATA_DIR / "review"

VERDICTS = {
    "model_wrong": "Model wrong",
    "reference_wrong": "Reference wrong",
    "audio_problem": "Audio problem",
    "ok": "OK",
}
REVIEW_FIELDS = ["utt_id", "verdict", "corrected_text", "note", "reviewed_at"]

templates = Environment(loader=FileSystemLoader(Path(__file__).parent / "templates"),
                        autoescape=select_autoescape(["html"]))
app = FastAPI(title="ASR review tool", docs_url=None, redoc_url=None)


# ---------- Data helpers ----------

def _read_csv(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def list_runs() -> list:
    return sorted(p.name[: -len("_predictions.csv")] for p in RESULTS_DIR.glob("*_predictions.csv"))


def load_predictions(name: str) -> list:
    if name not in list_runs():
        raise HTTPException(status_code=404, detail="Unknown evaluation run")
    return _read_csv(RESULTS_DIR / f"{name}_predictions.csv")


def audio_paths() -> dict:
    """utt_id -> audio file, from the manifests written by prepare_data."""
    paths = {}
    for manifest in MANIFEST_DIR.glob("*.csv"):
        for row in _read_csv(manifest):
            paths[row["utt_id"]] = row["audio_path"]
    return paths


def load_reviews(name: str) -> dict:
    return {r["utt_id"]: r for r in _read_csv(REVIEW_DIR / f"{name}_review.csv")}


def save_review(name: str, review: dict) -> None:
    reviews = load_reviews(name)
    reviews[review["utt_id"]] = review
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with open(REVIEW_DIR / f"{name}_review.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(reviews.values())


def word_diff(reference: str, hypothesis: str) -> list:
    """Word-level alignment for display: (kind, reference words, hypothesis words)."""
    ref, hyp = reference.split(), hypothesis.split()
    parts = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_opcodes():
        parts.append((op, " ".join(ref[i1:i2]), " ".join(hyp[j1:j2])))
    return parts


def _wer_value(row: dict) -> float:
    try:
        return float(row.get("wer") or 0)
    except ValueError:
        return 0.0


# ---------- Pages ----------

@app.get("/", response_class=HTMLResponse)
def home(name: Optional[str] = None, lang: Optional[str] = None, only: str = "unreviewed"):
    runs = list_runs()
    if not runs:
        return HTMLResponse("<p>No evaluation results yet. Run speech.evaluate_asr first.</p>")
    name = name or runs[-1]
    rows = load_predictions(name)
    reviews = load_reviews(name)
    if lang:
        rows = [r for r in rows if r["lang"] == lang]
    if only == "unreviewed":
        rows = [r for r in rows if r["utt_id"] not in reviews]
    rows.sort(key=_wer_value, reverse=True)  # worst clips first
    counts = {key: sum(1 for r in reviews.values() if r["verdict"] == key) for key in VERDICTS}
    page = templates.get_template("review_list.html").render(
        name=name, runs=runs, rows=rows, lang=lang, only=only,
        reviewed=len(reviews), counts=counts, verdicts=VERDICTS)
    return HTMLResponse(page)


@app.get("/clip/{name}/{utt_id}", response_class=HTMLResponse)
def clip(name: str, utt_id: str):
    rows = {r["utt_id"]: r for r in load_predictions(name)}
    if utt_id not in rows:
        raise HTTPException(status_code=404, detail="Unknown clip")
    row = rows[utt_id]
    page = templates.get_template("review_clip.html").render(
        name=name, row=row, diff=word_diff(row["reference"], row["hypothesis"]),
        review=load_reviews(name).get(utt_id), verdicts=VERDICTS)
    return HTMLResponse(page)


@app.get("/audio/{name}/{utt_id}")
def audio(name: str, utt_id: str):
    """Serve a clip's audio. Only clips listed in the run and the manifests can be served."""
    if utt_id not in {r["utt_id"] for r in load_predictions(name)}:
        raise HTTPException(status_code=404, detail="Unknown clip")
    relative = audio_paths().get(utt_id)
    if not relative:
        raise HTTPException(status_code=404, detail="Audio not found")
    path = (PROJECT_ROOT / relative).resolve()
    if DATA_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(path, media_type="audio/wav")


@app.post("/clip/{name}/{utt_id}")
def review_clip(name: str, utt_id: str, verdict: str = Form(...),
                corrected_text: str = Form(""), note: str = Form("")):
    if verdict not in VERDICTS:
        raise HTTPException(status_code=422, detail="Unknown verdict")
    if utt_id not in {r["utt_id"] for r in load_predictions(name)}:
        raise HTTPException(status_code=404, detail="Unknown clip")
    save_review(name, {
        "utt_id": utt_id, "verdict": verdict, "corrected_text": corrected_text.strip(),
        "note": note.strip(), "reviewed_at": datetime.now().isoformat(timespec="seconds"),
    })
    return RedirectResponse(url=f"/?name={name}", status_code=303)
