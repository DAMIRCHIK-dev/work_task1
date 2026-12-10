"""Unit tests for similarity calibration, stopwords, wider snippets, and safe highlighting."""
import pytest

from services.embedding import resolve_model_prefixes
from services.search import (
    _build_postgres_prefix_tsquery,
    cosine_to_percent,
    expand_with_neighbor_sentence,
    extract_query_terms,
    highlight_snippet,
)


def test_cosine_to_percent_default_empirical_calibration() -> None:
    """Default [0.775, 0.905] calibration puts nonsense (~0.795) <30% and relevant (~0.85-0.90) in 58-96%."""
    assert cosine_to_percent(0.760) == 0.0
    assert cosine_to_percent(0.7949) < 30.0
    assert 58.0 <= cosine_to_percent(0.852) <= 95.0
    assert 85.0 <= cosine_to_percent(0.895) <= 95.0
    assert cosine_to_percent(0.910) == 100.0


def test_cosine_to_percent_is_monotonic_and_validates_bounds() -> None:
    """Higher raw cosine scores produce strictly increasing percentages inside bounds."""
    raw_scores = [0.78, 0.80, 0.83, 0.86, 0.89]
    percentages = [cosine_to_percent(s, min_score=0.775, max_score=0.905) for s in raw_scores]
    assert percentages == sorted(percentages)
    assert len(set(percentages)) == len(raw_scores)

    with pytest.raises(ValueError):
        cosine_to_percent(0.8, min_score=0.9, max_score=0.9)


def test_resolve_model_prefixes_handles_e5_and_bge_m3() -> None:
    """e5 models receive passage/query prefixes while bge-m3 defaults to empty prefixes."""
    assert resolve_model_prefixes("intfloat/multilingual-e5-base") == ("passage: ", "query: ")
    assert resolve_model_prefixes("intfloat/multilingual-e5-large") == ("passage: ", "query: ")
    assert resolve_model_prefixes("BAAI/bge-m3") == ("", "")


def test_extract_query_terms_drops_uzbek_stopwords() -> None:
    """Stopwords like qanday, bor, qancha, necha, va, uchun, bilan are excluded."""
    terms = extract_query_terms("homilador xodimga qanday imtiyoz bor va necha kun")
    assert "qanday" not in terms
    assert "bor" not in terms
    assert "va" not in terms
    assert "necha" not in terms
    assert "homilador" in terms
    assert "imtiyoz" in terms


def test_highlight_snippet_ignores_stopwords_and_escapes_html() -> None:
    """Only non-stopword matches are highlighted in <mark>, while HTML tags are escaped."""
    snippet = "Homilador ayollarga qanday qo'shimcha imtiyoz bor <script>alert(1)</script>."
    highlighted = str(
        highlight_snippet(snippet, ["homilador", "qanday", "imtiyoz", "bor"])
    )

    assert "<mark>Homilador</mark>" in highlighted
    assert "<mark>imtiyoz</mark>" in highlighted
    assert "<mark>qanday</mark>" not in highlighted
    assert "<mark>bor</mark>" not in highlighted
    assert "<script>" not in highlighted
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in highlighted


def test_expand_with_neighbor_sentence_deduplicates_overlap() -> None:
    """Wider snippet includes non-overlapping adjacent sentences without duplicating overlapped sentence."""
    prev_text = "Birinchi kirish gapi. Ikkinchi umumiy gap."
    core_text = "Ikkinchi umumiy gap. Uchinchi asosiy antenatal qoida."
    next_text = "Uchinchi asosiy antenatal qoida. To'rtinchi yakuniy tushuntirish."

    expanded = expand_with_neighbor_sentence(core_text, prev_text, next_text)
    assert expanded.startswith("Birinchi kirish gapi.")
    assert expanded.endswith("To'rtinchi yakuniy tushuntirish.")
    assert expanded.count("Ikkinchi umumiy gap.") == 1
    assert expanded.count("Uchinchi asosiy antenatal qoida.") == 1


def test_postgres_prefix_tsquery_builder_handles_uzbek_stems_and_apostrophes() -> None:
    """Generated raw tsquery drops stopwords and safely splits Uzbek apostrophe words."""
    terms = extract_query_terms("154-modda ta'lim va o'rganilgan tajribasi qanday")
    assert "qanday" not in terms
    assert "va" not in terms

    tsquery = _build_postgres_prefix_tsquery(terms)
    assert "154:*" in tsquery
    assert "(ta:* & lim:*)" in tsquery
    assert "(o:* & rgan:*)" in tsquery
    assert "'" not in tsquery
