"""Unit tests for Uzbek Latin text normalization."""
from services.normalization import normalize_uzbek_text


def test_normalize_unifies_all_uzbek_apostrophe_variants() -> None:
    """All curly, modifier, grave, acute, and prime apostrophes normalize to ASCII '."""
    variants = [
        "O'zbekiston",
        "O\u2018zbekiston",  # ‘
        "O\u2019zbekiston",  # ’
        "O\u02bbzbekiston",  # ʻ
        "O\u02bczbekiston",  # ʼ
        "O`zbekiston",       # `
        "O\u00b4zbekiston",  # ´
        "O\u02b9zbekiston",  # ʹ
        "O\u2032zbekiston",  # ′
    ]
    for sample in variants:
        assert normalize_uzbek_text(sample) == "O'zbekiston"


def test_normalize_unifies_g_and_tutuq_belgisi_words() -> None:
    """Words with g' and glottal stop (ta'lim, ma'lumot) normalize identically across fonts."""
    raw = "G\u2018azna bo\u02bblimi ta\u2019lim va ma\u02bclumot to\u2018g\u2018risida"
    assert normalize_uzbek_text(raw) == "G'azna bo'limi ta'lim va ma'lumot to'g'risida"


def test_normalize_rejoins_hyphenated_line_breaks_and_preserves_number_hyphens() -> None:
    """Syllabic line-break hyphens rejoin while Uzbek numeric ordinal hyphens stay intact."""
    raw = "Ish haqi hisob-\nlanadi hamda o\u2018-\nzgarishlar 154-\nmodda va 2025-\nyilda ko'riladi."
    expected = "Ish haqi hisoblanadi hamda o'zgarishlar 154-modda va 2025-yilda ko'riladi."
    assert normalize_uzbek_text(raw) == expected


def test_normalize_removes_soft_hyphens_and_collapses_whitespace() -> None:
    """Soft hyphens, tabs, non-breaking spaces, and multiple newlines collapse cleanly."""
    raw = "  Meh\u00ad\nnat\xa0\xa0kodeksi   \t  bo'lim-\r\nlari \n\n  "
    assert normalize_uzbek_text(raw) == "Mehnat kodeksi bo'limlari"


def test_normalize_handles_empty_and_none() -> None:
    """Empty or None inputs return an empty string."""
    assert normalize_uzbek_text("") == ""
    assert normalize_uzbek_text("   \n\t  ") == ""
    assert normalize_uzbek_text(None) == ""


def test_normalize_repairs_cyrillic_homoglyphs_inside_latin_words_only() -> None:
    """Cyrillic look-alikes (о, а, е) inside Uzbek Latin words convert to Latin without touching real Cyrillic."""
    corrupted = "\u041e'zbekist\u043en y\u043ezm\u0430 nutq va \u0430\u043d\u043d\u043e\u0442\u0430\u0446\u0438\u044f"
    assert normalize_uzbek_text(corrupted) == "O'zbekiston yozma nutq va \u0430\u043d\u043d\u043e\u0442\u0430\u0446\u0438\u044f"

