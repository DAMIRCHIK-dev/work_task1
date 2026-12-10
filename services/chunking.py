"""Sentence-based page-scoped chunking (~60-100 words, ~1 sentence overlap, never crossing pages)."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from services.normalization import normalize_uzbek_text

# Split after sentence-ending punctuation (. ! ?) followed by optional closing quote/bracket and whitespace,
# while avoiding splits after single-letter initials (A.) or standalone item numbers (1.).
SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\b[A-ZА-ЯЎҚҒҲ]\.)(?<!\b\d\.)(?<!\b\d\d\.)(?<=[.!?])(?:[”\"'»)\]]+)?\s+(?=[A-ZА-ЯЎҚҒҲ0-9«\"“(])"
)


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


def split_into_sentences(text: str, max_sentence_words: int = 100) -> list[str]:
    """Split normalized Uzbek text into sentences, subdividing run-on sentences exceeding max_sentence_words."""
    cleaned = normalize_uzbek_text(text)
    if not cleaned:
        return []

    raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    sentences: list[str] = []

    for sent in raw_sentences:
        words = sent.split()
        if len(words) <= max_sentence_words:
            sentences.append(sent)
            continue

        # Subdivide oversized clauses on semicolons first, then word windows if still too long
        clauses = [c.strip() for c in re.split(r"(?<=;)\s+", sent) if c.strip()]
        for clause in clauses:
            c_words = clause.split()
            if len(c_words) <= max_sentence_words:
                sentences.append(clause)
            else:
                step = max(1, max_sentence_words - 15)
                for pos in range(0, len(c_words), step):
                    window = c_words[pos : pos + max_sentence_words]
                    if window:
                        sentences.append(" ".join(window))
                    if pos + max_sentence_words >= len(c_words):
                        break

    return sentences


def chunk_page_text(
    text: str,
    page_number: int,
    min_words: int = 60,
    max_words: int = 100,
    sentence_overlap: int = 1,
) -> list[TextChunk]:
    """Group page sentences into ~min_words..max_words chunks with ~sentence_overlap overlap."""
    if min_words <= 0 or max_words <= 0:
        raise ValueError("min_words and max_words must be positive.")
    if max_words < min_words:
        max_words = min_words
    if sentence_overlap < 0:
        raise ValueError("sentence_overlap must be non-negative.")

    sentences = split_into_sentences(text, max_sentence_words=max_words)
    if not sentences:
        return []

    sent_word_counts = [len(s.split()) for s in sentences]
    total_sentences = len(sentences)

    chunks: list[TextChunk] = []
    start = 0
    chunk_idx = 0

    while start < total_sentences:
        end = start
        current_words = sent_word_counts[start]

        while end + 1 < total_sentences:
            next_words = sent_word_counts[end + 1]
            remaining_after = sum(sent_word_counts[end + 1 :])

            # Absorb tiny trailing tail at end of page instead of leaving a micro-chunk
            if remaining_after < max(20, min_words // 3) and current_words + remaining_after <= max_words + 25:
                end = total_sentences - 1
                current_words += remaining_after
                break

            if current_words < min_words:
                if current_words + next_words <= max_words:
                    end += 1
                    current_words += next_words
                    continue
                # If current chunk is still very tiny (< half min_words), allow slight overflow
                if current_words < max(20, min_words // 2) and current_words + next_words <= max_words + 30:
                    end += 1
                    current_words += next_words
                break

            # Already >= min_words: add another sentence only if it stays comfortably within max_words
            if current_words + next_words <= int(min_words + (max_words - min_words) * 0.65):
                end += 1
                current_words += next_words
                continue
            break

        chunk_text = " ".join(sentences[start : end + 1])
        chunks.append(
            TextChunk(
                page_number=page_number,
                chunk_index=chunk_idx,
                text=chunk_text,
                word_count=len(chunk_text.split()),
            )
        )
        chunk_idx += 1

        if end >= total_sentences - 1:
            break

        span = end - start + 1
        if sentence_overlap > 0 and span > sentence_overlap:
            start = end - sentence_overlap + 1
        else:
            start = end + 1

    return chunks


def chunk_extracted_pages(
    pages: Iterable[PageText],
    min_words: int = 60,
    max_words: int = 100,
    sentence_overlap: int = 1,
) -> list[TextChunk]:
    """Chunk each extracted page independently so chunks never cross page boundaries."""
    all_chunks: list[TextChunk] = []
    for page in pages:
        page_chunks = chunk_page_text(
            text=page.text,
            page_number=page.page_number,
            min_words=min_words,
            max_words=max_words,
            sentence_overlap=sentence_overlap,
        )
        all_chunks.extend(page_chunks)
    return all_chunks
