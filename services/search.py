"""Semantic and hybrid vector + PostgreSQL full-text search over Uzbek PDF chunks."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db import connection
from django.db.models import FloatField, Value
from django.utils.html import escape
from django.utils.safestring import SafeString, mark_safe
from pgvector.django import CosineDistance

from documents.models import Document, DocumentChunk
from services.embedding import EmbeddingProvider, get_embedding_service
from services.normalization import normalize_uzbek_text

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")

UZBEK_QUERY_STOPWORDS = frozenset(
    {
        "va",
        "ham",
        "uchun",
        "bilan",
        "qanday",
        "nima",
        "qaysi",
        "qachon",
        "qayerda",
        "necha",
        "nechta",
        "kim",
        "bu",
        "shu",
        "o'sha",
        "yoki",
        "lekin",
        "ammo",
        "agar",
        "bo'yicha",
        "haqida",
        "qilib",
        "bo'ladi",
        "kerak",
    }
)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Single ranked passage returned to the search results page."""

    chunk_id: int
    document_id: int
    filename: str
    page_number: int
    text: str
    snippet: str
    highlighted_snippet: SafeString
    raw_similarity: float
    keyword_score: float
    effective_score: float
    similarity_percent: float


def cosine_to_percent(
    raw_cosine: float,
    min_score: float | None = None,
    max_score: float | None = None,
) -> float:
    """Rescale compressed cosine similarity (e.g. e5 ~0.68-0.92) into meaningful 0-100%."""
    low = settings.SIMILARITY_MIN_SCORE if min_score is None else min_score
    high = settings.SIMILARITY_MAX_SCORE if max_score is None else max_score
    if high <= low:
        raise ValueError("max_score must be strictly greater than min_score.")

    scaled = ((raw_cosine - low) / (high - low)) * 100.0
    clamped = max(0.0, min(100.0, scaled))
    return round(clamped, 1)


def extract_query_terms(normalized_query: str) -> list[str]:
    """Extract informative content tokens from a normalized Uzbek query."""
    tokens = TOKEN_RE.findall(normalized_query.lower())
    terms: list[str] = []
    seen: set[str] = set()

    for token in tokens:
        stripped = token.strip("'")
        if not stripped or stripped in UZBEK_QUERY_STOPWORDS:
            continue
        if len(stripped) < 2 and not stripped.isdigit():
            continue
        if stripped not in seen:
            seen.add(stripped)
            terms.append(stripped)
    return terms


def _term_stem(term: str) -> str:
    """Compute a conservative root prefix so Uzbek agglutinative suffixes still match."""
    if term.isdigit() or len(term) <= 4:
        return term
    if len(term) <= 6:
        return term[:-1]
    return term[: max(4, int(len(term) * 0.72))]


def _build_postgres_prefix_tsquery(terms: list[str]) -> str:
    """Build a safe PostgreSQL 'simple' prefix tsquery handling Uzbek apostrophes cleanly."""
    ts_groups: list[str] = []
    for term in terms:
        stemmed = _term_stem(term)
        sub_parts = [p for p in re.split(r"[^a-z0-9]+", stemmed) if p]
        if not sub_parts:
            continue
        if len(sub_parts) == 1:
            part = sub_parts[0]
            if len(part) >= 2 or part.isdigit():
                ts_groups.append(f"{part}:*")
        else:
            joined = " & ".join(f"{part}:*" for part in sub_parts)
            ts_groups.append(f"({joined})")
    return " | ".join(ts_groups)


def build_snippet(text: str, terms: list[str], max_chars: int = 520) -> str:
    """Extract a readable snippet centered near the first matched query term if long."""
    if len(text) <= max_chars:
        return text

    lower_text = text.lower()
    match_pos = -1
    for term in terms:
        stem = _term_stem(term)
        pos = lower_text.find(stem)
        if pos != -1 and (match_pos == -1 or pos < match_pos):
            match_pos = pos

    if match_pos == -1:
        cut = text.rfind(" ", 0, max_chars)
        end = cut if cut > max_chars // 2 else max_chars
        return f"{text[:end].rstrip()}..."

    half = max_chars // 2
    start = max(0, match_pos - half)
    if start > 0:
        space_after_start = text.find(" ", start)
        if 0 < space_after_start < match_pos:
            start = space_after_start + 1

    end = min(len(text), start + max_chars)
    if end < len(text):
        space_before_end = text.rfind(" ", start, end)
        if space_before_end > start + half:
            end = space_before_end

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def highlight_snippet(snippet: str, terms: list[str]) -> SafeString:
    """Safely HTML-escape snippet text and highlight matched Uzbek query words/stems."""
    if not snippet:
        return mark_safe("")
    if not terms:
        return mark_safe(escape(snippet))

    patterns: list[str] = []
    for term in sorted(terms, key=len, reverse=True):
        stem = re.escape(_term_stem(term))
        if term.isdigit():
            patterns.append(rf"\b{stem}\b")
        else:
            patterns.append(rf"\b{stem}[A-Za-z']{{0,6}}")

    highlight_re = re.compile("|".join(patterns), flags=re.IGNORECASE)

    parts: list[str] = []
    last_idx = 0
    for match in highlight_re.finditer(snippet):
        start, end = match.span()
        if start > last_idx:
            parts.append(escape(snippet[last_idx:start]))
        parts.append(f"<mark>{escape(snippet[start:end])}</mark>")
        last_idx = end

    if last_idx < len(snippet):
        parts.append(escape(snippet[last_idx:]))

    return mark_safe("".join(parts))


def _cosine_similarity_py(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute exact cosine similarity in Python (used only for non-PostgreSQL local tests)."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _search_non_postgres_fallback(
    ready_chunks,
    query_vector: list[float],
    terms: list[str],
    kw_weight: float,
    top_k: int,
) -> list[SearchResult]:
    """In-memory vector + keyword scoring used only when running tests on SQLite."""
    results: list[SearchResult] = []
    stems = [_term_stem(t) for t in terms]

    for chunk in ready_chunks:
        emb = chunk.embedding
        if isinstance(emb, str):
            emb = json.loads(emb)
        vec = [float(x) for x in emb]
        raw_cosine = _cosine_similarity_py(query_vector, vec)

        keyword_score = 0.0
        if kw_weight > 0 and stems:
            lower_text = chunk.text.lower()
            matched = sum(1 for s in stems if s in lower_text)
            keyword_score = matched / len(stems)

        effective_score = min(1.0, raw_cosine + kw_weight * keyword_score)
        snippet = build_snippet(chunk.text, terms)
        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=chunk.document.original_filename,
                page_number=chunk.page_number,
                text=chunk.text,
                snippet=snippet,
                highlighted_snippet=highlight_snippet(snippet, terms),
                raw_similarity=round(raw_cosine, 4),
                keyword_score=round(keyword_score, 4),
                effective_score=round(effective_score, 4),
                similarity_percent=cosine_to_percent(effective_score),
            )
        )

    results.sort(
        key=lambda item: (item.effective_score, item.raw_similarity),
        reverse=True,
    )
    return results[:top_k]


def search_documents(
    query: str,
    top_k: int = 10,
    embedder: EmbeddingProvider | None = None,
    hybrid_weight: float | None = None,
) -> list[SearchResult]:
    """Search across all READY document chunks and return Top-K passages sorted by similarity."""
    normalized_query = normalize_uzbek_text(query)
    if not normalized_query:
        return []

    ready_chunks = DocumentChunk.objects.filter(
        document__status=Document.Status.READY
    ).select_related("document")

    service = embedder or get_embedding_service()
    query_vector = service.embed_query(normalized_query)

    terms = extract_query_terms(normalized_query)
    kw_weight = (
        settings.HYBRID_KEYWORD_WEIGHT if hybrid_weight is None else hybrid_weight
    )

    if connection.vendor != "postgresql":
        return _search_non_postgres_fallback(
            ready_chunks, query_vector, terms, kw_weight, top_k
        )

    tsquery_raw = _build_postgres_prefix_tsquery(terms) if kw_weight > 0 else ""

    candidate_limit = max(top_k * 5, 50)
    vector_candidate_ids = list(
        ready_chunks.annotate(distance=CosineDistance("embedding", query_vector))
        .order_by("distance")
        .values_list("id", flat=True)[:candidate_limit]
    )

    candidate_id_set = set(vector_candidate_ids)

    if tsquery_raw:
        search_vector = SearchVector("text", config="simple")
        search_query = SearchQuery(tsquery_raw, config="simple", search_type="raw")
        fts_candidate_ids = list(
            ready_chunks.annotate(fts_rank=SearchRank(search_vector, search_query))
            .filter(fts_rank__gt=0.0)
            .order_by("-fts_rank")
            .values_list("id", flat=True)[: max(top_k * 2, 20)]
        )
        candidate_id_set.update(fts_candidate_ids)

    if not candidate_id_set:
        return []

    scored_qs = ready_chunks.filter(id__in=candidate_id_set).annotate(
        distance=CosineDistance("embedding", query_vector)
    )
    if tsquery_raw:
        scored_qs = scored_qs.annotate(
            fts_rank=SearchRank(
                SearchVector("text", config="simple"),
                SearchQuery(tsquery_raw, config="simple", search_type="raw"),
            )
        )
    else:
        scored_qs = scored_qs.annotate(
            fts_rank=Value(0.0, output_field=FloatField())
        )

    results: list[SearchResult] = []
    for chunk in scored_qs:
        raw_cosine = max(-1.0, min(1.0, 1.0 - float(chunk.distance)))
        fts_val = float(chunk.fts_rank or 0.0)
        keyword_score = min(1.0, fts_val / (fts_val + 0.1)) if fts_val > 0.0 else 0.0

        effective_score = min(1.0, raw_cosine + kw_weight * keyword_score)
        similarity_pct = cosine_to_percent(effective_score)

        snippet = build_snippet(chunk.text, terms)
        highlighted = highlight_snippet(snippet, terms)

        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=chunk.document.original_filename,
                page_number=chunk.page_number,
                text=chunk.text,
                snippet=snippet,
                highlighted_snippet=highlighted,
                raw_similarity=round(raw_cosine, 4),
                keyword_score=round(keyword_score, 4),
                effective_score=round(effective_score, 4),
                similarity_percent=similarity_pct,
            )
        )

    results.sort(
        key=lambda item: (item.effective_score, item.raw_similarity),
        reverse=True,
    )
    return results[:top_k]
