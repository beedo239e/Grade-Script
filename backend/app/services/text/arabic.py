"""Arabic + English text helpers shared by OCR, mapping and grading.

normalize_mixed() is what the grader compares on: it removes tashkeel/tatweel, unifies
the letter forms that handwriting OCR most often confuses (أ/إ/آ -> ا, ة -> ه, ى -> ي),
converts Arabic-Indic digits, and strips Arabic and Latin punctuation.
"""
from __future__ import annotations

import re
import string
import unicodedata

_TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_ALEF = re.compile(r"[آأإٱ]")
_AR_LETTER = re.compile(r"[ء-يٮ-ۓ]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PUNCT = string.punctuation + "،؛؟«»…–—“”‘’ـ"
_PUNCT_TABLE = str.maketrans({c: " " for c in _PUNCT})

ARABIC_STOPWORDS = {
    "في", "من", "على", "الى", "إلى", "عن", "مع", "هو", "هي", "هم", "ان", "أن", "إن", "كان", "كانت",
    "التي", "الذي", "الذين", "هذا", "هذه", "ذلك", "تلك", "ما", "ماذا", "لا", "لم", "لن", "قد", "ثم",
    "او", "أو", "و", "ف", "ب", "ل", "كل", "بعض", "عند", "اذا", "إذا", "حيث", "بين", "كما", "لكن",
    "ايضا", "أيضا", "يتم", "يكون", "تكون", "به", "بها", "له", "لها", "منها", "منه", "فيها", "فيه",
}
ENGLISH_STOPWORDS = {
    "the", "is", "at", "which", "on", "a", "an", "and", "or", "to", "in", "for", "with", "as", "by",
    "that", "it", "of", "are", "be", "this", "from", "was", "were", "its", "into", "can",
}
STOPWORDS = ARABIC_STOPWORDS | ENGLISH_STOPWORDS

# Arabic option letters used in Egyptian/Arab MCQ sheets -> Latin option letters
ARABIC_MCQ_LETTERS = {"أ": "A", "ا": "A", "ب": "B", "ج": "C", "د": "D", "ه": "E", "هـ": "E", "و": "F"}


def strip_tashkeel(text: str) -> str:
    return _TASHKEEL.sub("", text).replace("ـ", "")


def normalize_arabic_letters(text: str) -> str:
    text = _ALEF.sub("ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


def normalize_mixed(text: str) -> str:
    """Lowercase Latin, normalize Arabic, drop punctuation, collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).translate(_AR_DIGITS)
    text = strip_tashkeel(text)
    text = normalize_arabic_letters(text).lower()
    text = text.translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", text).strip()


def strip_al(word: str) -> str:
    """Remove the Arabic definite article and common attached prefixes for keyword matching."""
    for p in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if word.startswith(p) and len(word) - len(p) >= 2:
            return word[len(p):]
    return word


def detect_script(text: str) -> str:
    """'ar', 'en', 'mixed' or 'unknown' from the letters present."""
    ar = len(_AR_LETTER.findall(text or ""))
    en = len(_LATIN_LETTER.findall(text or ""))
    if ar == 0 and en == 0:
        return "unknown"
    if ar and en and min(ar, en) / (ar + en) > 0.2:
        return "mixed"
    return "ar" if ar > en else "en"


def content_words(text: str, limit: int | None = None) -> list[str]:
    """Distinct non-stopword words (Arabic words compared without the definite article)."""
    words = []
    for w in normalize_mixed(text).split():
        if w in STOPWORDS:
            continue
        is_ar = bool(_AR_LETTER.search(w))
        core = strip_al(w) if is_ar else w
        if len(core) < (2 if is_ar else 4):
            continue
        words.append(core)
    words = list(dict.fromkeys(words))
    return words[:limit] if limit else words


def contains_concept(normalized_student: str, concept: str) -> bool:
    """True if every content word of `concept` appears in the student text (prefix-tolerant for Arabic)."""
    c_words = content_words(concept) or [normalize_mixed(concept)]
    student_words = {strip_al(w) if _AR_LETTER.search(w) else w for w in normalized_student.split()}
    for cw in c_words:
        if cw in student_words or cw in normalized_student:
            continue
        return False
    return True
