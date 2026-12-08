"""
Tests for the internal review tool, using temporary folders instead of real data.
"""
import csv

import pytest
from fastapi.testclient import TestClient

from speech import review_app

PRED_FIELDS = ["utt_id", "lang", "source", "duration_s", "processing_s", "reference",
               "hypothesis", "wer", "cer", "tags", "warnings", "expected_category",
               "predicted_category"]


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def tool(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(review_app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(review_app, "DATA_DIR", data)
    monkeypatch.setattr(review_app, "RESULTS_DIR", data / "results")
    monkeypatch.setattr(review_app, "MANIFEST_DIR", data / "manifests")
    monkeypatch.setattr(review_app, "REVIEW_DIR", data / "review")

    base = {"source": "fleurs", "duration_s": "5", "processing_s": "7", "cer": "0.1",
            "tags": "", "warnings": "", "expected_category": "", "predicted_category": ""}
    _write(data / "results" / "run1_predictions.csv", PRED_FIELDS, [
        {**base, "utt_id": "clip_good", "lang": "hi", "reference": "ऑर्डर नहीं आया",
         "hypothesis": "ऑर्डर नहीं आया", "wer": "0.0"},
        {**base, "utt_id": "clip_bad", "lang": "mr", "reference": "माझं डिव्हाइस चालू होत नाहीये",
         "hypothesis": "माझं डिवाइस चालू नाहीये", "wer": "0.4", "tags": "truncated"},
        {**base, "utt_id": "clip_outside", "lang": "hi", "reference": "x", "hypothesis": "y",
         "wer": "1.0"},
    ])
    audio = data / "audio" / "mr" / "test" / "clip_bad.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"RIFF-fake-wav")
    outside = tmp_path / "secret.txt"
    outside.write_text("not audio")
    _write(data / "manifests" / "mr_test.csv", ["utt_id", "audio_path"], [
        {"utt_id": "clip_bad", "audio_path": "data/audio/mr/test/clip_bad.wav"},
        {"utt_id": "clip_outside", "audio_path": "secret.txt"},
    ])
    return TestClient(review_app.app)


def test_list_shows_worst_clips_first(tool):
    page = tool.get("/?name=run1&only=all").text
    assert page.index("clip_outside"[-14:]) < page.index("clip_bad"[-14:]) < page.index("clip_good"[-14:])


def test_clip_page_shows_the_word_differences(tool):
    page = tool.get("/clip/run1/clip_bad").text
    assert "डिवाइस" in page and "rep-hyp" in page


def test_audio_of_a_listed_clip_is_served(tool):
    response = tool.get("/audio/run1/clip_bad")
    assert response.status_code == 200
    assert response.content == b"RIFF-fake-wav"


def test_files_outside_the_data_folder_are_never_served(tool):
    assert tool.get("/audio/run1/clip_outside").status_code == 404


def test_unknown_clip_or_run_is_rejected(tool):
    assert tool.get("/audio/run1/not_a_clip").status_code == 404
    assert tool.get("/clip/no_such_run/clip_bad").status_code == 404


def test_saving_a_verdict(tool, tmp_path):
    response = tool.post("/clip/run1/clip_bad", follow_redirects=False,
                         data={"verdict": "model_wrong", "note": "dropped a word"})

    assert response.status_code == 303
    saved = review_app.load_reviews("run1")["clip_bad"]
    assert saved["verdict"] == "model_wrong"
    assert saved["note"] == "dropped a word"
    # Reviewed clips disappear from the "not reviewed yet" list
    assert "clip_bad"[-14:] not in tool.get("/?name=run1").text


def test_unknown_verdict_is_rejected(tool):
    response = tool.post("/clip/run1/clip_bad", data={"verdict": "maybe"})
    assert response.status_code == 422


def test_word_diff_marks_replacements_and_deletions():
    diff = review_app.word_diff("a b c d", "a x c")
    kinds = [kind for kind, _, _ in diff]
    assert "replace" in kinds and "delete" in kinds
