"""Offline multilingual Extractive Question-Answering service for pinpointing exact answers."""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass

from django.conf import settings
from django.utils.html import escape
from django.utils.safestring import SafeString, mark_safe

from services.chunking import split_into_sentences
from services.normalization import normalize_uzbek_text

logger = logging.getLogger(__name__)

TRIM_PUNCT_CHARS = " \t\n\r.,;:!?\"'«»“”()[]{}-–—"


@dataclass(frozen=True, slots=True)
class DirectAnswer:
    """Pinpointed short answer span extracted from a top-ranked document chunk."""

    answer: str
    sentence: str
    highlighted_sentence: SafeString
    filename: str
    page_number: int
    chunk_id: int
    score: float


def clean_answer_span(raw_answer: str) -> str:
    """Strip surrounding punctuation/quotes from an extracted QA answer span."""
    cleaned = raw_answer.strip(TRIM_PUNCT_CHARS).strip()
    # Collapse internal whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def find_supporting_sentence(context_text: str, answer_span: str) -> tuple[str, SafeString]:
    """Locate the sentence containing answer_span and return (plain_sentence, highlighted_html)."""
    sentences = split_into_sentences(context_text, max_sentence_words=200)
    chosen = context_text
    low_ans = answer_span.lower()

    for sent in sentences:
        if low_ans in sent.lower():
            chosen = sent
            break

    pattern = re.compile(re.escape(answer_span), flags=re.IGNORECASE)
    match = pattern.search(chosen)
    if not match:
        return chosen, mark_safe(escape(chosen))

    start, end = match.span()
    html = (
        f"{escape(chosen[:start])}"
        f"<strong><mark>{escape(chosen[start:end])}</mark></strong>"
        f"{escape(chosen[end:])}"
    )
    return chosen, mark_safe(html)


class QAService:
    """Thread-safe singleton wrapper around a HuggingFace extractive QA pipeline."""

    _instance: QAService | None = None
    _lock = threading.Lock()

    def __init__(self, model_name: str | None = None) -> None:
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer, pipeline

        self.model_name = model_name or settings.QA_MODEL
        offline_mode = os.getenv("HF_HUB_OFFLINE", "0").lower() in {"1", "true", "yes"}
        logger.info("Loading extractive QA model '%s' (offline=%s)...", self.model_name, offline_mode)

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=offline_mode,
        )
        model = AutoModelForQuestionAnswering.from_pretrained(
            self.model_name,
            local_files_only=offline_mode,
        )
        self._pipeline = pipeline(
            "question-answering",
            model=model,
            tokenizer=tokenizer,
            device=-1,
        )

    @classmethod
    def get_instance(cls) -> QAService:
        """Return the process-wide singleton QAService instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def extract_best_answer(
        self,
        query: str,
        candidates: list[tuple[int, str, str, int]],
        min_score: float | None = None,
    ) -> DirectAnswer | None:
        """Run batched extractive QA over (chunk_id, text, filename, page_number) candidates."""
        if not candidates:
            return None

        normalized_q = normalize_uzbek_text(query)
        if not normalized_q:
            return None
        if not normalized_q.endswith("?"):
            question_text = f"{normalized_q}?"
        else:
            question_text = normalized_q

        threshold = settings.QA_MIN_SCORE if min_score is None else min_score
        inputs = [
            {"question": question_text, "context": text}
            for _, text, _, _ in candidates
        ]

        raw_outputs = self._pipeline(
            inputs,
            batch_size=len(inputs),
            max_seq_len=256,
            doc_stride=64,
            max_answer_len=24,
            handle_impossible_answer=True,
        )
        if isinstance(raw_outputs, dict):
            outputs = [raw_outputs]
        else:
            outputs = list(raw_outputs)

        best: DirectAnswer | None = None
        for (chunk_id, text, filename, page_number), out in zip(candidates, outputs):
            score = float(out.get("score") or 0.0)
            ans = clean_answer_span(str(out.get("answer") or ""))
            if not ans or len(ans) < 2 or score < threshold:
                continue
            # Reject spans that merely echo the entire question or are pure option markers like "a)"
            if re.fullmatch(r"[a-dA-D]\s*[).]", ans):
                continue

            sentence, highlighted_sent = find_supporting_sentence(text, ans)
            if best is None or score > best.score:
                best = DirectAnswer(
                    answer=ans,
                    sentence=sentence,
                    highlighted_sentence=highlighted_sent,
                    filename=filename,
                    page_number=page_number,
                    chunk_id=chunk_id,
                    score=round(score, 4),
                )

        return best


def get_qa_service() -> QAService:
    """Convenience accessor for the singleton QAService."""
    return QAService.get_instance()


def warmup_qa_service() -> QAService | None:
    """Preload and warm up the extractive QA model at web server startup."""
    if not getattr(settings, "QA_ENABLED", True):
        return None
    service = QAService.get_instance()
    service.extract_best_answer(
        "Nutqning eng kichik birligi nima?",
        [(0, "Nutqning eng kichik birligi tovush hisoblanadi.", "warmup.pdf", 1)],
    )
    logger.info("Extractive QA model warmup completed for '%s'.", service.model_name)
    return service
