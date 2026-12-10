"""Unit tests for Extractive QA answer cleaning, quiz/TOC filtering, and answer promotion."""
from __future__ import annotations

import math

import pytest
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile

from documents.models import Document, DocumentChunk
from services.qa import DirectAnswer, clean_answer_span, find_supporting_sentence
from services.search import (
    _is_toc_chunk,
    _is_unanswered_quiz_chunk,
    is_question_query,
    search_with_direct_answer,
)


class StubEmbedder:
    def __init__(self, vec: list[float]) -> None:
        self._vec = vec

    def embed_query(self, query: str) -> list[float]:
        return self._vec

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._vec for _ in texts]


class StubQAService:
    def __init__(self, answer_map: dict[int, tuple[str, float]]) -> None:
        self._answer_map = answer_map

    def extract_best_answer(self, query: str, candidates: list[tuple[int, str, str, int]], min_score=None):
        best = None
        for chunk_id, text, filename, page_number in candidates:
            if chunk_id in self._answer_map:
                ans, score = self._answer_map[chunk_id]
                sent, html = find_supporting_sentence(text, ans)
                cand = DirectAnswer(
                    answer=ans,
                    sentence=sent,
                    highlighted_sentence=html,
                    filename=filename,
                    page_number=page_number,
                    chunk_id=chunk_id,
                    score=score,
                )
                if best is None or cand.score > best.score:
                    best = cand
        return best


def _unit_vec(cosine: float, dim: int, slot: int = 1) -> list[float]:
    v = [0.0] * dim
    v[0] = cosine
    v[slot] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return v


def test_clean_answer_span_and_supporting_sentence() -> None:
    """Punctuation around QA answer spans is trimmed and supporting sentence is highlighted safely."""
    assert clean_answer_span(" 'tovush,' ") == "tovush"
    assert clean_answer_span(" «fonema».") == "fonema"

    text = "Nutq og'zaki va yozma bo'ladi. Nutqning eng kichik birligi tovush hisoblanadi."
    sent, html = find_supporting_sentence(text, "tovush")
    assert sent == "Nutqning eng kichik birligi tovush hisoblanadi."
    assert "<strong><mark>tovush</mark></strong>" in str(html)


def test_quiz_and_toc_detection_and_question_intent() -> None:
    """Unanswered MCQ quizzes and dotted TOC chunks are detected accurately."""
    quiz = "11. Nutqning eng kichik birligi nima? a) So'z b) Fonema c) Tovush d) Gap"
    answered_quiz = f"{quiz} To'g'ri javob: c) Tovush"
    prose = "Nutqning eng kichik (minimal) birligi tovush hisoblanadi."
    toc = "MUNDARIJA 1.1 Kirish .......... 4 2.1 Nutq .......... 16"

    assert _is_unanswered_quiz_chunk(quiz) is True
    assert _is_unanswered_quiz_chunk(answered_quiz) is False
    assert _is_unanswered_quiz_chunk(prose) is False
    assert _is_toc_chunk(toc) is True
    assert _is_toc_chunk(prose) is False

    assert is_question_query("nutqning eng kichik birligi nima") is True
    assert is_question_query("yillik dam olish necha kun") is True
    assert is_question_query("pishiriq retsepti") is False


@pytest.mark.django_db
def test_search_with_direct_answer_skips_quiz_and_promotes_answer_chunk() -> None:
    """Unanswered quiz chunk is downweighted/skipped and the prose answer chunk ('tovush') is promoted to #1."""
    dim = settings.EMBEDDING_DIM
    qvec = _unit_vec(1.0, dim)

    doc = Document.objects.create(
        file=SimpleUploadedFile("ona_tili.pdf", b"%PDF-1.4"),
        original_filename="ona_tili.pdf",
        status=Document.Status.READY,
        page_count=250,
    )

    quiz_chunk = DocumentChunk.objects.create(
        document=doc,
        page_number=241,
        chunk_index=0,
        text="11. Nutqning eng kichik birligi nima? a) So'z b) Fonema c) Tovush d) Gap",
        embedding=_unit_vec(0.89, dim, slot=1),
    )
    intro_chunk = DocumentChunk.objects.create(
        document=doc,
        page_number=16,
        chunk_index=0,
        text="Nutq tilning eng katta birligi bo'lib, fikr almashish vositasidir.",
        embedding=_unit_vec(0.88, dim, slot=2),
    )
    answer_chunk = DocumentChunk.objects.create(
        document=doc,
        page_number=16,
        chunk_index=1,
        text="Tovush tilning eng kichik birligi fonema, nutqning eng kichik birligi tovush hisoblanadi.",
        embedding=_unit_vec(0.87, dim, slot=3),
    )

    stub_qa = StubQAService(
        {
            quiz_chunk.id: ("So'z", 0.90),  # Must NEVER be picked because quiz_chunk is an unanswered quiz
            answer_chunk.id: ("tovush", 0.56),
        }
    )

    direct_answer, results = search_with_direct_answer(
        "nutqning eng kichik birligi nima",
        top_k=5,
        embedder=StubEmbedder(qvec),
        qa_service=stub_qa,
    )

    assert direct_answer is not None
    assert direct_answer.answer == "tovush"
    assert direct_answer.page_number == 16
    assert results[0].chunk_id == answer_chunk.id
    assert results[1].chunk_id == intro_chunk.id
