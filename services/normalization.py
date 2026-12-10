"""Uzbek Latin text normalization for both PDF passages and search queries."""
from __future__ import annotations

import re
import unicodedata

# All Unicode apostrophe, turned-comma, modifier, backtick, acute, and prime variants
# commonly encountered in Uzbek Latin PDFs (o', g', ma'lumot, ta'lim, e'lon).
APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",  # ‘ LEFT SINGLE QUOTATION MARK
        "\u2019": "'",  # ’ RIGHT SINGLE QUOTATION MARK
        "\u201b": "'",  # ‛ SINGLE HIGH-REVERSED-9 QUOTATION MARK
        "\u02bb": "'",  # ʻ MODIFIER LETTER TURNED COMMA
        "\u02bc": "'",  # ʼ MODIFIER LETTER APOSTROPHE
        "\u02bd": "'",  # ʽ MODIFIER LETTER REVERSED COMMA
        "\u02be": "'",  # ʾ MODIFIER LETTER RIGHT HALF RING
        "\u02bf": "'",  # ʿ MODIFIER LETTER LEFT HALF RING
        "\u0060": "'",  # ` GRAVE ACCENT
        "\u00b4": "'",  # ´ ACUTE ACCENT
        "\u02b9": "'",  # ʹ MODIFIER LETTER PRIME
        "\u2032": "'",  # ′ PRIME
    }
)

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
SOFT_HYPHEN_BREAK_RE = re.compile(r"\u00ad\s*\n\s*")
WORD_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z'])[-\u2010\u2011]\s*\n\s*([a-z'])")
DIGIT_HYPHEN_BREAK_RE = re.compile(r"(\d)[-\u2010\u2011]\s*\n\s*([A-Za-z'])")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_uzbek_text(text: str | None) -> str:
    """Normalize Uzbek text: unify apostrophes, rejoin hyphenated line breaks, collapse whitespace."""
    if not text:
        return ""

    # Translate apostrophes BEFORE NFKC because NFKC decomposes U+00B4 (´) into SPACE + U+0301
    normalized = text.translate(APOSTROPHE_TRANSLATION)
    normalized = unicodedata.normalize("NFKC", normalized)
    normalized = normalized.translate(APOSTROPHE_TRANSLATION)

    normalized = ZERO_WIDTH_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # Fix soft hyphens and syllabic line-break hyphenation while keeping numeric hyphens (e.g. 154-modda)
    normalized = SOFT_HYPHEN_BREAK_RE.sub("", normalized)
    normalized = normalized.replace("\u00ad", "")
    normalized = WORD_HYPHEN_BREAK_RE.sub(r"\1\2", normalized)
    normalized = DIGIT_HYPHEN_BREAK_RE.sub(r"\1-\2", normalized)

    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized
