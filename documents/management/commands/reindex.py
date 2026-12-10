"""Management command to re-chunk and re-embed uploaded PDF documents."""
from __future__ import annotations

import time
from typing import Any

from django.core.management.base import BaseCommand, CommandParser

from documents.models import Document
from services.embedding import get_embedding_service
from services.processor import process_document


class Command(BaseCommand):
    """Re-extract, re-chunk, and re-embed documents using current chunking/model settings."""

    help = "Barcha hujjatlarni qayta bo'laklash va qayta vektorlash (reindex)."

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument(
            "--include-failed",
            action="store_true",
            help="Xato (failed) bo'lgan hujjatlarni ham qayta urinish.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        include_failed = bool(options.get("include_failed"))
        statuses = [Document.Status.READY, Document.Status.PENDING, Document.Status.PROCESSING]
        if include_failed:
            statuses.append(Document.Status.FAILED)

        documents = list(Document.objects.filter(status__in=statuses).order_by("id"))
        if not documents:
            self.stdout.write(self.style.WARNING("Qayta indekslash uchun hujjat topilmadi."))
            return

        embedder = get_embedding_service()
        started = time.perf_counter()
        ok_count = 0

        for doc in documents:
            old_chunks = doc.chunks.count()
            success = process_document(doc, embedder=embedder)
            doc.refresh_from_db()
            new_chunks = doc.chunks.count()
            if success:
                ok_count += 1
                self.stdout.write(
                    self.style.SUCCESS(
                        f"[OK] {doc.original_filename} (id={doc.pk}): {old_chunks} -> {new_chunks} bo'lak"
                    )
                )
            else:
                self.stdout.write(
                    self.style.ERROR(
                        f"[XATO] {doc.original_filename} (id={doc.pk}): {doc.error_message}"
                    )
                )

        elapsed = time.perf_counter() - started
        self.stdout.write(
            self.style.SUCCESS(
                f"Yakunlandi: {ok_count}/{len(documents)} hujjat qayta indekslandi ({elapsed:.2f} s)."
            )
        )
