"""Unit tests for similarity percentage rescaling, prefix resolution, and safe highlighting."""
import pytest

from services.embedding import resolve_model_prefixes
from services.search import (
    _build_postgres_prefix_tsquery,
    cosine_to_percent,
    extract_query_terms,
    highlight_snippet,
)


def test_cosine_to_percent_rescales_compressed_e5_range() -> None:
    """Min-max calibration maps [0.68, 0.92] linearly onto [0.0, 100.0] and clamps bounds."""
    assert cosine_to_percent(0.50, min_score=0.68, max_score=0.92) == 0.0
    assert cosine_to_percent(0.68, min_score=0.68, max_score=0.92) == 0.0
    assert cosine_to_percent(0.80, min_score=0.68, max_score=0.92) == 50.0
    assert cosine_to_percent(0.86, min_score=0.68, max_score=0.92) == 75.0
    assert cosine_to_percent(0.92, min_score=0.68, max_score=0.92) == 100.0
    assert cosine_to_percent(0.99, min_score=0.68, max_score=0.92) == 100.0


def test_cosine_to_percent_is_monotonic_and_validates_bounds() -> None:
    """Higher raw cosine scores produce non-decreasing percentages; invalid bounds raise ValueError."""
    raw_scores = [0.69, 0.73, 0.78, 0.83, 0.88, 0.91]
    percentages = [cosine_to_percent(s, min_score=0.68, max_score=0.92) for s in raw_scores]
    assert percentages == sorted(percentages)
    assert len(set(percentages)) == len(raw_scores)

    with pytest.raises(ValueError):
        cosine_to_percent(0.8, min_score=0.9, max_score=0.9)


def test_resolve_model_prefixes_handles_e5_and_bge_m3() -> None:
    """e5 models receive passage/query prefixes while bge-m3 defaults to empty prefixes."""
    assert resolve_model_prefixes("intfloat/multilingual-e5-base") == ("passage: ", "query: ")
    assert resolve_model_prefixes("intfloat/multilingual-e5-large") == ("passage: ", "query: ")
    assert resolve_model_prefixes("BAAI/bge-m3") == ("", "")


def test_highlight_snippet_marks_uzbek_stems_and_escapes_html() -> None:
    """Matched Uzbek query roots are wrapped in <mark> while untrusted HTML is escaped."""
    snippet = "Xodimning ish haqini hisoblash <script>alert(1)</script> tartibi."
    highlighted = str(highlight_snippet(snippet, ["ish", "haqi", "hisoblanadi"]))

    assert "<mark>ish</mark>" in highlighted
    assert "<mark>haqini</mark>" in highlighted
    assert "<mark>hisoblash</mark>" in highlighted
    assert "<script>" not in highlighted
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in highlighted


def test_postgres_prefix_tsquery_builder_handles_uzbek_stems_and_apostrophes() -> None:
    """Generated raw tsquery drops question stopwords and safely splits Uzbek apostrophe words."""
    terms = extract_query_terms("154-modda ta'lim va ish haqi qanday hisoblanadi")
    assert "qanday" not in terms
    assert "va" not in terms

    tsquery = _build_postgres_prefix_tsquery(terms)
    assert "154:*" in tsquery
    assert "(ta:* & li:*)" in tsquery
    assert "hisobla:*" in tsquery
    assert "'" not in tsquery

