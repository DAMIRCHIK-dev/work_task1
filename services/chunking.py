"""Page-scoped text chunking (~150-250 words with ~30-word overlap, never crossing pages)."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from services.normalization import normalize_uzbek_text

SENTENCE_END_CHARS = (".", "!", "?", ".”", "!”", "?”", ".'", "!'", "?'", "»")


class PageText(Protocol):
    """Protocol representing any page object carrying 1-based page_number and text."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A single chunk of normalized text strictly belonging to one PDF page."""

    page_number: int
    chunk_index: int
    text: str
    word_count: int


def _find_sentence_boundary(
    words: list[str],
    min_end: int,
    target_end: int,
    max_end: int,
) -> int:
    """Find the sentence-ending word position closest to target_end within [min_end, max_end]."""
    best_end: int | None = None
    best_distance: int | None = None

    for idx in range(min_end, max_end + 1):
        word = words[idx - 1]
        if word.endswith(SENTENCE_END_CHARS):
            distance = abs(idx - target_end)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_end = idx

    return best_end if best_end is not None else target_end


def chunk_page_text(
    text: str,
    page_number: int,
    target_words: int = 200,
    max_words: int = 250,
    overlap_words: int = 30,
) -> list[TextChunk]:
    """Split a single page's text into ~150-250 word chunks with ~30-word overlap."""
    if target_words <= 0:
        raise ValueError("target_words must be positive.")
    if overlap_words < 0 or overlap_words >= target_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < target_words.")
    if max_words < target_words:
        max_words = target_words

    cleaned = normalize_uzbek_text(text)
    if not cleaned:
        return []

    words = cleaned.split()
    total_words = len(words)
    if total_words == 0:
        return []

    min_chunk_words = max(overlap_words + 1, int(target_words * 0.75))  # 150 for target=200
    chunks: list[TextChunk] = []
    start = 0
    chunk_idx = 0

    while start < total_words:
        remaining = total_words - start
        if remaining <= max_words:
            chunk_words = words[start:]
            chunks.append(
                TextChunk(
                    page_number=page_number,
                    chunk_index=chunk_idx,
                    text=" ".join(chunk_words),
                    word_count=len(chunk_words),
                )
            )
            break

        min_end = min(total_words, start + min_chunk_words)
        target_end = min(total_words, start + target_words)
        max_end = min(total_words, start + max_words)

        end = _find_sentence_boundary(words, min_end, target_end, max_end)
        chunk_words = words[start:end]
        chunks.append(
            TextChunk(
                page_number=page_number,
                chunk_index=chunk_idx,
                text=" ".join(chunk_words),
                word_count=len(chunk_words),
            )
        )
        chunk_idx += 1

        next_start = end - overlap_words
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def chunk_extracted_pages(
    pages: Iterable[PageText],
    target_words: int = 200,
    max_words: int = 250,
    overlap_words: int = 30,
) -> list[TextChunk]:
    """Chunk each extracted page independently so chunks never cross page boundaries."""
    all_chunks: list[TextChunk] = []
    for page in pages:
        page_chunks = chunk_page_text(
            text=page.text,
            page_number=page.page_number,
            target_words=target_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        all_chunks.extend(page_chunks)
    return all_chunks
