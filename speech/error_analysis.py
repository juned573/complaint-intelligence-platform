"""
Automatic tags that group recognition errors by their likely cause.

They do not replace listening to the audio. They point to which clips to listen to
first and give a count per cause, so the error analysis can say, for example,
"most Marathi errors come from the model writing Hindi spellings".

Tags:
    empty_output       the model returned nothing
    wrong_script       the reference is Devanagari but the output is mostly another
                       script (Whisper sometimes writes Hindi in Urdu script or in Latin)
    hallucination      the output is much longer than the reference or repeats itself
    truncated          the output is much shorter than the reference
    number_mismatch    the reference and the output contain different digits
    english_words      the reference contains Latin-script words (code-switching)
"""
import re

from speech.text_norm import normalize_text

_DIGITS = re.compile(r"\d+")


def script_shares(text: str) -> dict:
    """Share of letters in Devanagari, Latin and Arabic script."""
    counts = {"devanagari": 0, "latin": 0, "arabic": 0, "other": 0}
    for ch in text:
        if not ch.isalpha() and not ("ऀ" <= ch <= "ॿ"):
            continue
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif ch.isascii():
            counts["latin"] += 1
        elif 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F:
            counts["arabic"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def _has_repetition(words: list, n: int = 3, times: int = 3) -> bool:
    """True if any run of n words appears at least `times` times (a sign of looping)."""
    if len(words) < n * times:
        return False
    seen = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i:i + n])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= times:
            return True
    return False


def tag_errors(reference: str, hypothesis: str) -> list:
    """Return the list of tags that apply to one clip."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    tags = []

    if not hyp_words:
        return ["empty_output"]

    ref_scripts, hyp_scripts = script_shares(ref), script_shares(hyp)
    if ref_scripts["devanagari"] > 0.5 and hyp_scripts["devanagari"] < 0.5:
        tags.append("wrong_script")

    if len(hyp_words) > 1.5 * max(len(ref_words), 1) or _has_repetition(hyp_words):
        tags.append("hallucination")
    elif len(hyp_words) < 0.5 * len(ref_words):
        tags.append("truncated")

    if sorted(_DIGITS.findall(ref)) != sorted(_DIGITS.findall(hyp)):
        tags.append("number_mismatch")

    if ref_scripts["latin"] > 0 and ref_scripts["devanagari"] > 0:
        tags.append("english_words")

    return tags
