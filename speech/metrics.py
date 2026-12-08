"""
Speech recognition metrics.

WER (word error rate): (substituted + deleted + inserted words) / words in the reference.
CER (character error rate): the same, counted in characters.

CER matters for Hindi and Marathi: one wrong vowel sign makes a whole word wrong for
WER, while CER shows the transcript was still mostly right. Both texts are normalised
first (speech/text_norm.py) so punctuation and Unicode forms are not counted as errors.

Corpus scores add up all errors and divide by all reference words, so long clips
count more than short ones. That is the standard way WER is reported.
"""
import jiwer

from speech.text_norm import normalize_text


def _pairs(references, hypotheses):
    refs, hyps = [], []
    for ref, hyp in zip(references, hypotheses):
        ref = normalize_text(ref)
        if ref:  # an empty reference cannot be scored
            refs.append(ref)
            hyps.append(normalize_text(hyp))
    return refs, hyps


def utterance_scores(reference: str, hypothesis: str) -> dict:
    """WER and CER for one clip."""
    refs, hyps = _pairs([reference], [hypothesis])
    if not refs:
        return {"wer": None, "cer": None}
    return {"wer": jiwer.wer(refs[0], hyps[0]), "cer": jiwer.cer(refs[0], hyps[0])}


def corpus_scores(references, hypotheses) -> dict:
    """WER and CER over a whole set of clips."""
    refs, hyps = _pairs(references, hypotheses)
    if not refs:
        return {"wer": None, "cer": None, "clips": 0}
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "clips": len(refs)}
