"""Upload validation for PDF files with friendly Uzbek error messages."""
from __future__ import annotations

from pathlib import Path

from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import UploadedFile

ALLOWED_PDF_MIME_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "binary/octet-stream",
    "application/octet-stream",
}


def validate_pdf_upload(uploaded_file: UploadedFile) -> None:
    """Validate extension, MIME type, non-empty size, max size, and %PDF magic header."""
    filename = Path(uploaded_file.name or "").name
    if not filename.lower().endswith(".pdf"):
        raise ValidationError(
            f"Faqat PDF formatidagi fayllarni yuklash mumkin ('{filename}' PDF fayl emas)."
        )

    content_type = getattr(uploaded_file, "content_type", "") or ""
    if content_type and content_type.lower() not in ALLOWED_PDF_MIME_TYPES:
        raise ValidationError(
            f"'{filename}' fayli turi noto'g'ri ({content_type}). Iltimos, haqiqiy PDF yuklang."
        )

    size = uploaded_file.size or 0
    if size <= 0:
        raise ValidationError(f"'{filename}' fayli bo'sh (0 bayt).")

    if size > settings.MAX_UPLOAD_SIZE_BYTES:
        actual_mb = size / (1024 * 1024)
        raise ValidationError(
            f"'{filename}' fayli hajmi juda katta ({actual_mb:.1f} MB). "
            f"Ruxsat etilgan maksimal hajm: {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    header = uploaded_file.read(5)
    uploaded_file.seek(0)
    if not header.startswith(b"%PDF-"):
        raise ValidationError(
            f"'{filename}' fayli buzilgan yoki haqiqiy PDF hujjat emas."
        )


def validate_uploaded_files(files: list[UploadedFile]) -> list[str]:
    """Validate a batch of uploaded files and return Uzbek error messages if any fail."""
    if not files:
        return ["Iltimos, yuklash uchun kamida bitta PDF fayl tanlang."]

    errors: list[str] = []
    for uploaded_file in files:
        try:
            validate_pdf_upload(uploaded_file)
        except ValidationError as exc:
            errors.extend(exc.messages)
    return errors
