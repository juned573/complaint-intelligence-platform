"""
Tests for transcript normalisation and the WER/CER metrics.
No audio and no model needed.
"""
import unicodedata

import pytest

pytest.importorskip("jiwer")

from speech.metrics import corpus_scores, utterance_scores  # noqa: E402
from speech.text_norm import normalize_text  # noqa: E402


# ---------- Normalisation ----------

def test_danda_and_punctuation_are_removed():
    assert normalize_text("मेरा ऑर्डर नहीं आया। कृपया मदद करें!") == "मेरा ऑर्डर नहीं आया कृपया मदद करें"


def test_vowel_signs_are_kept():
    # The matras in "नहीं" are part of the word and must survive normalisation
    assert normalize_text("नहीं") == "नहीं"


def test_latin_words_are_lowercased_and_spaces_collapsed():
    assert normalize_text("  Payment   FAIL झालं ") == "payment fail झालं"


def test_same_letter_in_different_unicode_forms_matches():
    decomposed = unicodedata.normalize("NFD", "क़")  # क + nukta as two code points
    assert normalize_text(decomposed) == normalize_text("क़")


def test_empty_text():
    assert normalize_text("") == ""


# ---------- WER / CER ----------

def test_perfect_transcript_scores_zero():
    scores = utterance_scores("माझं डिव्हाइस चालू होत नाहीये", "माझं डिव्हाइस चालू होत नाहीये")
    assert scores == {"wer": 0.0, "cer": 0.0}


def test_one_wrong_word_out_of_four():
    scores = utterance_scores("pump motor not starting", "pump motor is starting")
    assert scores["wer"] == pytest.approx(0.25)


def test_punctuation_differences_are_not_errors():
    assert utterance_scores("ऑर्डर नहीं आया।", "ऑर्डर नहीं आया")["wer"] == 0.0


def test_cer_is_lower_than_wer_for_a_small_spelling_slip():
    # one vowel sign different: the whole word is wrong, but only one character is
    scores = utterance_scores("नहीं आया", "नही आया")
    assert scores["wer"] == pytest.approx(0.5)
    assert scores["cer"] < scores["wer"]


def test_corpus_scores_skip_empty_references():
    scores = corpus_scores(["ऑर्डर नहीं आया", ""], ["ऑर्डर नहीं आया", "anything"])
    assert scores["clips"] == 1
    assert scores["wer"] == 0.0


def test_corpus_wer_counts_all_words_together():
    scores = corpus_scores(["a b c d", "e f"], ["a b c x", "e f"])
    assert scores["wer"] == pytest.approx(1 / 6)


# ---------- Decoding settings ----------

def test_decoding_presets():
    from speech.transcribe import DECODING

    assert DECODING["greedy"] == {}
    assert DECODING["no_repeat"]["no_repeat_ngram_size"] == 3
    assert DECODING["fallback"]["temperature"][0] == 0.0  # always try greedy first
