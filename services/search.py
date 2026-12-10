"""Semantic and hybrid vector + DF-filtered rare-keyword search over Uzbek PDF chunks."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db import connection
from django.db.models import Count, Q
from django.utils.html import escape
from django.utils.safestring import SafeString, mark_safe
from pgvector.django import CosineDistance

from documents.models import Document, DocumentChunk
from services.chunking import split_into_sentences
from services.embedding import EmbeddingProvider, get_embedding_service
from services.normalization import normalize_uzbek_text
from services.qa import DirectAnswer, QAService, get_qa_service

TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
MCQ_OPTION_RE = re.compile(r"\b[a-dA-D]\)\s+\S")
TOC_DOTS_RE = re.compile(r"\.{5,}")

UZBEK_INTERROGATIVE_WORDS = frozenset(
    {
        "nima",
        "nimalar",
        "nimadan",
        "nimaga",
        "nega",
        "qanday",
        "qanaqa",
        "qancha",
        "necha",
        "nechta",
        "nechanchi",
        "qaysi",
        "qachon",
        "qayerda",
        "qayerga",
        "qayerdan",
        "kim",
        "kimga",
        "kimning",
        "kimlar",
    }
)

UZBEK_QUERY_STOPWORDS = frozenset(
    {
        "va",
        "ham",
        "hamda",
        "uchun",
        "bilan",
        "qanday",
        "qanaqa",
        "qancha",
        "necha",
        "nechta",
        "nima",
        "nimalar",
        "nimadan",
        "qaysi",
        "qachon",
        "qayerda",
        "qayerga",
        "qayerdan",
        "kim",
        "kimga",
        "kimning",
        "bor",
        "yo'q",
        "emas",
        "edi",
        "ekan",
        "bu",
        "shu",
        "u",
        "ular",
        "biz",
        "siz",
        "o'z",
        "o'sha",
        "har",
        "barcha",
        "hamma",
        "yoki",
        "lekin",
        "ammo",
        "biroq",
        "agar",
        "chunki",
        "sababli",
        "tufayli",
        "bo'yicha",
        "haqida",
        "to'g'risida",
        "asosida",
        "orqali",
        "kabi",
        "singari",
        "qadar",
        "keyin",
        "oldin",
        "avval",
        "so'ng",
        "ichida",
        "ustida",
        "ostida",
        "orasida",
        "bo'ladi",
        "bo'lgan",
        "bo'lib",
        "bo'lsa",
        "bo'lish",
        "bo'lishi",
        "qilish",
        "qilib",
        "qilinadi",
        "qilgan",
        "etish",
        "etiladi",
        "etilgan",
        "kerak",
        "lozim",
        "mumkin",
        "shart",
        "esa",
        "deb",
        "degan",
        "doir",
        "oid",
        "ko'ra",
        "muvofiq",
        "beriladi",
        "hal",
    }
)

# Common Uzbek inflectional suffixes ordered longest-first for conservative root extraction.
UZBEK_SUFFIXES = (
    "larimizni",
    "larining",
    "laridan",
    "lariga",
    "larini",
    "larida",
    "larimiz",
    "laringiz",
    "iladigan",
    "adigan",
    "ydigan",
    "lardan",
    "larga",
    "larni",
    "larda",
    "ilgan",
    "lari",
    "lar",
    "ning",
    "sini",
    "sidan",
    "siga",
    "sida",
    "imiz",
    "ingiz",
    "ganda",
    "gani",
    "dagi",
    "dan",
    "gan",
    "ish",
    "ga",
    "ka",
    "qa",
    "da",
    "ni",
    "si",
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
    """Rescale compressed cosine similarity into meaningful 0-100%."""
    low = settings.SIMILARITY_MIN_SCORE if min_score is None else min_score
    high = settings.SIMILARITY_MAX_SCORE if max_score is None else max_score
    if high <= low:
        raise ValueError("max_score must be strictly greater than min_score.")

    scaled = ((raw_cosine - low) / (high - low)) * 100.0
    clamped = max(0.0, min(100.0, scaled))
    return round(clamped, 1)


def _term_stem(term: str) -> str:
    """Strip Uzbek inflectional suffixes conservatively while keeping at least a 3-char root."""
    if term.isdigit() or len(term) <= 3:
        return term

    for suffix in UZBEK_SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= 3:
            return term[: -len(suffix)]

    if len(term) >= 5 and term[-1] in {"i", "a"} and len(term) - 1 >= 4:
        return term[:-1]

    if len(term) >= 8:
        return term[: max(4, int(len(term) * 0.78))]
    return term


def extract_query_terms(normalized_query: str) -> list[str]:
    """Extract informative non-stopword content tokens from a normalized Uzbek query."""
    tokens = TOKEN_RE.findall(normalized_query.lower())
    terms: list[str] = []
    seen: set[str] = set()

    for token in tokens:
        stripped = token.strip("'")
        if not stripped or stripped in UZBEK_QUERY_STOPWORDS:
            continue
        if len(stripped) < 2 and not stripped.isdigit():
            continue
        stem = _term_stem(stripped)
        if stem in UZBEK_QUERY_STOPWORDS:
            continue
        if stripped not in seen:
            seen.add(stripped)
            terms.append(stripped)
    return terms


def _stem_to_tsquery_group(stem: str) -> str:
    """Convert a single Uzbek stem (possibly containing ') into a safe PostgreSQL raw tsquery group."""
    sub_parts = [p for p in re.split(r"[^a-z0-9]+", stem) if p]
    if not sub_parts:
        return ""
    if len(sub_parts) == 1:
        part = sub_parts[0]
        return f"{part}:*" if (len(part) >= 2 or part.isdigit()) else ""
    joined = " & ".join(f"{part}:*" for part in sub_parts)
    return f"({joined})"


def _build_postgres_prefix_tsquery(terms: list[str]) -> str:
    """Build a safe PostgreSQL 'simple' prefix tsquery handling Uzbek apostrophes cleanly."""
    ts_groups: list[str] = []
    for term in terms:
        group = _stem_to_tsquery_group(_term_stem(term))
        if group and group not in ts_groups:
            ts_groups.append(group)
    return " | ".join(ts_groups)


def _select_rare_stems_with_idf(
    ready_chunks,
    terms: list[str],
    max_df_ratio: float | None = None,
) -> tuple[list[tuple[str, float]], list[str]]:
    """Filter out corpus-frequent words using chunk DF and return ((rare_stem, idf), rare_terms)."""
    if not terms:
        return [], []

    df_cap = getattr(settings, "KEYWORD_MAX_DF_RATIO", 0.18) if max_df_ratio is None else max_df_ratio
    unique_stems: list[tuple[str, str]] = []
    seen_stems: set[str] = set()
    for term in terms:
        stem = _term_stem(term)
        if stem not in seen_stems:
            seen_stems.add(stem)
            unique_stems.append((term, stem))

    agg_kwargs = {
        f"df_{idx}": Count("id", filter=Q(text__icontains=stem))
        for idx, (_, stem) in enumerate(unique_stems)
    }
    counts = ready_chunks.aggregate(total=Count("id"), **agg_kwargs)
    total_chunks = int(counts.get("total") or 0)
    if total_chunks == 0:
        return [], []

    rare_stem_idfs: list[tuple[str, float]] = []
    rare_terms: list[str] = []
    apply_df_filter = total_chunks >= 5

    for idx, (orig_term, stem) in enumerate(unique_stems):
        df = int(counts.get(f"df_{idx}") or 0)
        if df == 0:
            continue
        if apply_df_filter and (df / total_chunks) > df_cap:
            continue
        idf = math.log(1.0 + (total_chunks / df))
        rare_stem_idfs.append((stem, idf))
        rare_terms.append(orig_term)

    return rare_stem_idfs, rare_terms


def _is_unanswered_quiz_chunk(text: str) -> bool:
    """Detect raw multiple-choice test sheets (a) ... b) ... c) ...) lacking an answer key."""
    if text.count("?") < 1:
        return False
    if len(MCQ_OPTION_RE.findall(text)) < 3:
        return False
    low = text.lower()
    return "to'g'ri javob" not in low and "javob:" not in low


def _is_toc_chunk(text: str) -> bool:
    """Detect Table-of-Contents ('Mundarija') chunks dominated by dotted page leaders."""
    if len(TOC_DOTS_RE.findall(text)) >= 2:
        return True
    return text.lstrip().upper().startswith("MUNDARIJA")


def is_question_query(normalized_query: str) -> bool:
    """Return True when the user query asks a question (ends with '?' or has an interrogative word)."""
    if normalized_query.rstrip().endswith("?"):
        return True
    tokens = {tok.strip("'") for tok in TOKEN_RE.findall(normalized_query.lower())}
    return bool(tokens & UZBEK_INTERROGATIVE_WORDS)


def _structural_penalty(text: str) -> float:
    """Downweight unanswered MCQ quiz banks and TOC index pages so prose definitions rank first."""
    if _is_unanswered_quiz_chunk(text):
        return 0.030
    if _is_toc_chunk(text):
        return 0.020
    return 0.0


def _compute_rare_keyword_score(text: str, rare_stem_idfs: list[tuple[str, float]]) -> float:
    """Compute [0, 1] IDF-weighted match score over corpus-attested rare query stems."""
    if not rare_stem_idfs:
        return 0.0

    total_idf = max(3.1, sum(idf for _, idf in rare_stem_idfs))
    lower_text = text.lower()
    matched_idf = 0.0
    for stem, idf in rare_stem_idfs:
        pattern = rf"\b{re.escape(stem)}"
        if re.search(pattern, lower_text):
            matched_idf += idf

    return min(1.0, matched_idf / total_idf)


def expand_with_neighbor_sentence(
    chunk_text: str,
    prev_chunk_text: str | None = None,
    next_chunk_text: str | None = None,
) -> str:
    """Return the winning chunk expanded with up to 1 non-overlapping neighboring sentence."""
    core_sentences = split_into_sentences(chunk_text, max_sentence_words=200)
    if not core_sentences:
        return chunk_text

    core_norm = {s.strip() for s in core_sentences}
    parts: list[str] = []

    if prev_chunk_text:
        prev_sents = [
            s for s in split_into_sentences(prev_chunk_text, max_sentence_words=200)
            if s.strip() not in core_norm and s.strip() not in chunk_text
        ]
        if prev_sents:
            parts.append(prev_sents[-1])

    parts.append(chunk_text)

    if next_chunk_text:
        next_sents = [
            s for s in split_into_sentences(next_chunk_text, max_sentence_words=200)
            if s.strip() not in core_norm and s.strip() not in chunk_text
        ]
        if next_sents:
            parts.append(next_sents[0])

    return " ".join(parts)


def build_snippet(text: str, terms: list[str], max_chars: int = 960) -> str:
    """Extract a readable wider snippet centered near matched query terms if very long."""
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
    """Safely HTML-escape snippet text and highlight matched non-stopword Uzbek stems."""
    if not snippet:
        return mark_safe("")

    clean_terms: list[str] = []
    for raw_term in terms:
        low = raw_term.lower().strip("'")
        if not low or low in UZBEK_QUERY_STOPWORDS:
            continue
        stem = _term_stem(low)
        if stem in UZBEK_QUERY_STOPWORDS:
            continue
        clean_terms.append(low)

    if not clean_terms:
        return mark_safe(escape(snippet))

    patterns: list[str] = []
    for term in sorted(set(clean_terms), key=len, reverse=True):
        stem = re.escape(_term_stem(term))
        if term.isdigit():
            patterns.append(rf"\b{stem}\b")
        else:
            patterns.append(rf"\b{stem}[A-Za-z']{{0,9}}")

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


def _fetch_neighbor_map(chunks: list[DocumentChunk]) -> dict[tuple[int, int, int], str]:
    """Fetch immediate same-page neighbor chunk texts in a single SQL query."""
    if not chunks:
        return {}

    neighbor_q = Q()
    for ch in chunks:
        indices = [ch.chunk_index + 1]
        if ch.chunk_index > 0:
            indices.append(ch.chunk_index - 1)
        neighbor_q |= Q(
            document_id=ch.document_id,
            page_number=ch.page_number,
            chunk_index__in=indices,
        )

    rows = DocumentChunk.objects.filter(neighbor_q).values_list(
        "document_id", "page_number", "chunk_index", "text"
    )
    return {(doc_id, page_no, c_idx): txt for doc_id, page_no, c_idx, txt in rows}


def _finalize_top_results(
    ranked_items: list[tuple[DocumentChunk, float, float, float]],
    display_terms: list[str],
) -> list[SearchResult]:
    """Build SearchResult objects for Top-K chunks with neighbor-sentence wider snippets."""
    top_chunks = [item[0] for item in ranked_items]
    neighbor_map = _fetch_neighbor_map(top_chunks)

    results: list[SearchResult] = []
    for chunk, raw_cosine, keyword_score, effective_score in ranked_items:
        prev_text = neighbor_map.get((chunk.document_id, chunk.page_number, chunk.chunk_index - 1))
        next_text = neighbor_map.get((chunk.document_id, chunk.page_number, chunk.chunk_index + 1))
        wider_text = expand_with_neighbor_sentence(chunk.text, prev_text, next_text)
        snippet = build_snippet(wider_text, display_terms)
        highlighted = highlight_snippet(snippet, display_terms)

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
                similarity_percent=cosine_to_percent(effective_score),
            )
        )
    return results


def _search_non_postgres_fallback(
    ready_chunks,
    query_vector: list[float],
    terms: list[str],
    rare_stem_idfs: list[tuple[str, float]],
    highlight_terms: list[str],
    kw_weight: float,
    top_k: int,
) -> list[SearchResult]:
    """In-memory vector + rare-keyword scoring used only when running tests on SQLite."""
    scored: list[tuple[DocumentChunk, float, float, float]] = []

    for chunk in ready_chunks:
        emb = chunk.embedding
        if isinstance(emb, str):
            emb = json.loads(emb)
        vec = [float(x) for x in emb]
        raw_cosine = _cosine_similarity_py(query_vector, vec)

        keyword_score = (
            _compute_rare_keyword_score(chunk.text, rare_stem_idfs)
            if kw_weight > 0
            else 0.0
        )
        effective_score = max(
            -1.0,
            min(1.0, raw_cosine + kw_weight * keyword_score - _structural_penalty(chunk.text)),
        )
        scored.append((chunk, raw_cosine, keyword_score, effective_score))

    scored.sort(key=lambda item: (item[3], item[1]), reverse=True)
    return _finalize_top_results(scored[:top_k], highlight_terms or terms)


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

    rare_stem_idfs: list[tuple[str, float]] = []
    rare_terms: list[str] = []
    if kw_weight > 0 and terms:
        rare_stem_idfs, rare_terms = _select_rare_stems_with_idf(ready_chunks, terms)
    else:
        rare_terms = terms

    if connection.vendor != "postgresql":
        return _search_non_postgres_fallback(
            ready_chunks,
            query_vector,
            terms,
            rare_stem_idfs,
            rare_terms or terms,
            kw_weight,
            top_k,
        )

    tsquery_raw = _build_postgres_prefix_tsquery(rare_terms) if (kw_weight > 0 and rare_terms) else ""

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

    display_terms = rare_terms if rare_terms else terms
    scored: list[tuple[DocumentChunk, float, float, float]] = []
    for chunk in scored_qs:
        raw_cosine = max(-1.0, min(1.0, 1.0 - float(chunk.distance)))
        keyword_score = (
            _compute_rare_keyword_score(chunk.text, rare_stem_idfs)
            if kw_weight > 0
            else 0.0
        )
        effective_score = max(
            -1.0,
            min(1.0, raw_cosine + kw_weight * keyword_score - _structural_penalty(chunk.text)),
        )
        scored.append((chunk, raw_cosine, keyword_score, effective_score))

    scored.sort(key=lambda item: (item[3], item[1]), reverse=True)
    return _finalize_top_results(scored[:top_k], display_terms)


def search_with_direct_answer(
    query: str,
    top_k: int = 10,
    embedder: EmbeddingProvider | None = None,
    qa_service: QAService | None = None,
) -> tuple[DirectAnswer | None, list[SearchResult]]:
    """Run semantic search and, for question queries, extract a pinpointed answer and promote its chunk."""
    normalized_query = normalize_uzbek_text(query)
    results = search_documents(normalized_query, top_k=top_k, embedder=embedder)
    if not results or not getattr(settings, "QA_ENABLED", True):
        return None, results

    if not is_question_query(normalized_query):
        return None, results

    # Pick Top-3 authoritative prose chunks (skipping unanswered quizzes/TOC and sub-threshold noise)
    qa_candidates: list[tuple[int, str, str, int]] = []
    for res in results:
        if res.similarity_percent < 30.0:
            continue
        if _is_unanswered_quiz_chunk(res.text) or _is_toc_chunk(res.text):
            continue
        qa_candidates.append((res.chunk_id, res.snippet, res.filename, res.page_number))
        if len(qa_candidates) >= 3:
            break

    if not qa_candidates:
        return None, results

    qa = qa_service or get_qa_service()
    direct_answer = qa.extract_best_answer(normalized_query, qa_candidates)
    if direct_answer is None:
        return None, results

    # Promote the chunk that directly answers the question to #1 if it was #2 or #3
    ans_idx = next(
        (idx for idx, item in enumerate(results) if item.chunk_id == direct_answer.chunk_id),
        0,
    )
    if ans_idx > 0:
        promoted = results[ans_idx]
        top_eff = results[0].effective_score
        if promoted.effective_score < top_eff:
            boosted_eff = min(1.0, round(top_eff + 0.002, 4))
            promoted = SearchResult(
                chunk_id=promoted.chunk_id,
                document_id=promoted.document_id,
                filename=promoted.filename,
                page_number=promoted.page_number,
                text=promoted.text,
                snippet=promoted.snippet,
                highlighted_snippet=promoted.highlighted_snippet,
                raw_similarity=promoted.raw_similarity,
                keyword_score=promoted.keyword_score,
                effective_score=boosted_eff,
                similarity_percent=cosine_to_percent(boosted_eff),
            )
        reordered = [promoted, *results[:ans_idx], *results[ans_idx + 1 :]]
        return direct_answer, reordered

    return direct_answer, results
