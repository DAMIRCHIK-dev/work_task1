"""Tests for PyMuPDF page-by-page extraction, scanned PDF error, and PDF upload validation."""
from pathlib import Path

import fitz
import pytest
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import SimpleUploadedFile

from documents.forms import validate_pdf_upload
from services.pdf_extraction import (
    EmptyPDFTextError,
    SCANNED_PDF_ERROR_MESSAGE,
    extract_pdf_pages,
)


def _build_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a real in-memory PDF document with PyMuPDF containing full Unicode page strings."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        if text.strip():
            page.insert_htmlbox(fitz.Rect(50, 50, 540, 780), text.replace("\n", "<br>"))
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_pdf_pages_preserves_page_numbers_and_normalizes(tmp_path: Path) -> None:
    """PyMuPDF extraction keeps exact 1-based page numbers even when middle pages are blank."""
    pdf_path = tmp_path / "namuna.pdf"
    pdf_path.write_bytes(
        _build_pdf_bytes(
            [
                "Birinchi sahifa: O\u2018zbekiston mehnat kodeksi.",
                "",  # Blank page 2
                "Uchinchi sahifa: ish haqi hisob-\nlanadi.",
            ]
        )
    )

    extracted = extract_pdf_pages(pdf_path)
    assert extracted.page_count == 3
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[0].text == "Birinchi sahifa: O'zbekiston mehnat kodeksi."
    assert extracted.pages[1].page_number == 3
    assert extracted.pages[1].text == "Uchinchi sahifa: ish haqi hisoblanadi."


def test_extract_pdf_pages_raises_uzbek_message_for_scanned_empty_pdf(tmp_path: Path) -> None:
    """PDF with pages but zero extractable text raises EmptyPDFTextError with exact Uzbek message."""
    scanned_pdf = tmp_path / "skaner.pdf"
    scanned_pdf.write_bytes(_build_pdf_bytes(["", "   "]))

    with pytest.raises(EmptyPDFTextError) as exc_info:
        extract_pdf_pages(scanned_pdf)

    assert str(exc_info.value) == SCANNED_PDF_ERROR_MESSAGE


def test_validate_pdf_upload_accepts_valid_pdf_and_rejects_invalid(settings) -> None:
    """Upload validator enforces .pdf extension, %PDF- header, and max size limit."""
    settings.MAX_UPLOAD_SIZE_MB = 1
    settings.MAX_UPLOAD_SIZE_BYTES = 1024  # 1 KB for test

    valid_bytes = _build_pdf_bytes(["Salom"])
    settings.MAX_UPLOAD_SIZE_BYTES = len(valid_bytes) + 100

    valid_upload = SimpleUploadedFile("hujjat.pdf", valid_bytes, content_type="application/pdf")
    validate_pdf_upload(valid_upload)  # Does not raise

    wrong_ext = SimpleUploadedFile("hujjat.txt", valid_bytes, content_type="text/plain")
    with pytest.raises(ValidationError, match="Faqat PDF"):
        validate_pdf_upload(wrong_ext)

    fake_pdf = SimpleUploadedFile("soxta.pdf", b"bu pdf emas", content_type="application/pdf")
    with pytest.raises(ValidationError, match="haqiqiy PDF"):
        validate_pdf_upload(fake_pdf)

    settings.MAX_UPLOAD_SIZE_BYTES = 10
    oversized_pdf = SimpleUploadedFile("katta.pdf", valid_bytes, content_type="application/pdf")
    with pytest.raises(ValidationError, match="hajmi juda katta"):
        validate_pdf_upload(oversized_pdf)
