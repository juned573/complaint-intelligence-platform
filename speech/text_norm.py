"""
Text normalisation for scoring speech recognition.

WER and CER compare words and characters, so the reference and the model output
must be written the same way first. Otherwise a missing full stop or a different
Unicode form of the same letter would count as an error.

What we normalise:
- Unicode NFC, so the same Devanagari letter is always stored the same way
- lower case (matters for English words inside Hindi/Marathi sentences)
- punctuation removed, including the Devanagari danda (।) and double danda (॥)
- repeated spaces collapsed

What we keep: Devanagari vowel signs and virama (they are part of the letters, not
punctuation), digits, and both scripts, since complaints mix Devanagari and Latin.
"""
import re
import unicodedata

_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalise a transcript so it can be compared word by word."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).lower()
    kept = []
    for ch in text:
        category = unicodedata.category(ch)
        if category.startswith("P") or category.startswith("S"):
            kept.append(" ")  # punctuation and symbols become word breaks
        else:
            kept.append(ch)
    return _SPACES.sub(" ", "".join(kept)).strip()
