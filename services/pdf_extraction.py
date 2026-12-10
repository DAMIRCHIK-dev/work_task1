"""Page-by-page PDF text extraction using PyMuPDF (fitz)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz

from services.normalization import normalize_uzbek_text

SCANNED_PDF_ERROR_MESSAGE = (
    "PDF ichida matn topilmadi (skaner qilingan bo'lishi mumkin)"
)


class PDFExtractionError(ValueError):
    """Base error raised when a PDF cannot be extracted into searchable text."""


class EmptyPDFTextError(PDFExtractionError):
    """Raised when a PDF contains no extractable text (e.g., scanned image PDF)."""


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Normalized text extracted from a single 1-indexed PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class ExtractedPDF:
    """Extraction result containing total page count and non-empty normalized pages."""

    page_count: int
    pages: list[ExtractedPage]


def extract_pdf_pages(pdf_path: str | Path) -> ExtractedPDF:
    """Extract and normalize text page-by-page so exact page numbers are preserved."""
    path = Path(pdf_path)
    if not path.exists():
        raise PDFExtractionError("PDF fayl diskda topilmadi.")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise PDFExtractionError(
            "PDF faylni o'qib bo'lmadi (fayl buzilgan yoki parollangan bo'lishi mumkin)."
        ) from exc

    with doc:
        total_pages = doc.page_count
        if total_pages == 0:
            raise EmptyPDFTextError(SCANNED_PDF_ERROR_MESSAGE)

        extracted_pages: list[ExtractedPage] = []
        for page_number, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned_text = normalize_uzbek_text(raw_text)
            if cleaned_text and any(ch.isalnum() for ch in cleaned_text):
                extracted_pages.append(
                    ExtractedPage(page_number=page_number, text=cleaned_text)
                )

    if not extracted_pages:
        raise EmptyPDFTextError(SCANNED_PDF_ERROR_MESSAGE)

    return ExtractedPDF(page_count=total_pages, pages=extracted_pages)
