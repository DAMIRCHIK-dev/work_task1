"""Document ingestion pipeline executed by the background worker."""
from __future__ import annotations

import logging

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from documents.models import Document, DocumentChunk
from services.chunking import chunk_extracted_pages
from services.embedding import EmbeddingProvider, get_embedding_service
from services.pdf_extraction import (
    EmptyPDFTextError,
    PDFExtractionError,
    SCANNED_PDF_ERROR_MESSAGE,
    extract_pdf_pages,
)

logger = logging.getLogger(__name__)


def reset_stale_processing_documents() -> int:
    """Reset documents interrupted by an abrupt worker restart back to PENDING."""
    return Document.objects.filter(status=Document.Status.PROCESSING).update(
        status=Document.Status.PENDING
    )


def claim_next_pending_document() -> Document | None:
    """Atomically claim the oldest pending document using row-level locking."""
    with transaction.atomic():
        document = (
            Document.objects.select_for_update(skip_locked=True)
            .filter(status=Document.Status.PENDING)
            .order_by("created_at")
            .first()
        )
        if document is None:
            return None

        document.status = Document.Status.PROCESSING
        document.error_message = ""
        document.save(update_fields=["status", "error_message", "updated_at"])
        return document


def process_document(
    document: Document,
    embedder: EmbeddingProvider | None = None,
) -> bool:
    """Extract, normalize, chunk, and embed a single PDF document; return True on success."""
    service = embedder or get_embedding_service()

    try:
        extracted = extract_pdf_pages(document.file.path)
        chunks = chunk_extracted_pages(
            extracted.pages,
            min_words=settings.CHUNK_WORDS_MIN,
            max_words=settings.CHUNK_WORDS_MAX,
            sentence_overlap=settings.CHUNK_SENTENCE_OVERLAP,
        )
        if not chunks:
            raise EmptyPDFTextError(SCANNED_PDF_ERROR_MESSAGE)

        embeddings = service.embed_passages([chunk.text for chunk in chunks])

        with transaction.atomic():
            if not Document.objects.select_for_update().filter(pk=document.pk).exists():
                logger.info(
                    "Document id=%s was deleted while processing; discarding chunks.",
                    document.pk,
                )
                return False

            DocumentChunk.objects.filter(document_id=document.pk).delete()
            chunk_models = [
                DocumentChunk(
                    document_id=document.pk,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, embeddings, strict=True)
            ]
            DocumentChunk.objects.bulk_create(chunk_models, batch_size=256)

            Document.objects.filter(pk=document.pk).update(
                status=Document.Status.READY,
                page_count=extracted.page_count,
                error_message="",
                updated_at=timezone.now(),
            )

        logger.info(
            "Processed '%s' (id=%s): %s pages, %s chunks.",
            document.original_filename,
            document.pk,
            extracted.page_count,
            len(chunks),
        )
        return True

    except (EmptyPDFTextError, PDFExtractionError) as exc:
        logger.warning(
            "PDF extraction failed for '%s' (id=%s): %s",
            document.original_filename,
            document.pk,
            exc,
        )
        Document.objects.filter(pk=document.pk).update(
            status=Document.Status.FAILED,
            error_message=str(exc),
            updated_at=timezone.now(),
        )
        return False

    except Exception as exc:
        logger.exception(
            "Unexpected error while processing '%s' (id=%s)",
            document.original_filename,
            document.pk,
        )
        Document.objects.filter(pk=document.pk).update(
            status=Document.Status.FAILED,
            error_message=f"Faylni qayta ishlashda xatolik yuz berdi: {exc}",
            updated_at=timezone.now(),
        )
        return False
