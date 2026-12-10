"""Database models for uploaded PDF documents and vectorized text chunks."""
from __future__ import annotations

from typing import Any

from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVector
from django.db import models
from pgvector.django import HnswIndex, VectorField


class Document(models.Model):
    """An uploaded Uzbek PDF document tracked through background processing."""

    class Status(models.TextChoices):
        PENDING = "pending", "Tayyorlanmoqda"
        PROCESSING = "processing", "Tayyorlanmoqda"
        READY = "ready", "Tayyor"
        FAILED = "failed", "Xato"

    file = models.FileField(upload_to="documents/%Y/%m/")
    original_filename = models.CharField(max_length=255)
    file_size = models.PositiveBigIntegerField(default=0)
    page_count = models.PositiveIntegerField(default=0)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
        db_index=True,
    )
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["status", "created_at"], name="doc_status_created_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.original_filename} ({self.status_badge_label})"

    @property
    def is_in_progress(self) -> bool:
        """Return True while the document is waiting for or undergoing worker processing."""
        return self.status in {self.Status.PENDING, self.Status.PROCESSING}

    @property
    def status_badge_label(self) -> str:
        """Return the exact Uzbek UI badge label required by specification."""
        if self.status == self.Status.READY:
            return "Tayyor"
        if self.status == self.Status.FAILED:
            return "Xato"
        return "Tayyorlanmoqda"

    @property
    def status_badge_class(self) -> str:
        """Return CSS modifier class for the status badge."""
        if self.status == self.Status.READY:
            return "badge-ready"
        if self.status == self.Status.FAILED:
            return "badge-failed"
        return "badge-processing"

    @property
    def formatted_size(self) -> str:
        """Return human-readable file size."""
        if self.file_size < 1024:
            return f"{self.file_size} B"
        if self.file_size < 1024 * 1024:
            return f"{self.file_size / 1024:.1f} KB"
        return f"{self.file_size / (1024 * 1024):.2f} MB"

    def delete(self, using: Any = None, keep_parents: bool = False) -> tuple[int, dict[str, int]]:
        """Delete the stored PDF file from disk along with the database record and chunks."""
        stored_file = self.file
        result = super().delete(using=using, keep_parents=keep_parents)
        if stored_file and stored_file.name:
            stored_file.storage.delete(stored_file.name)
        return result


class DocumentChunk(models.Model):
    """A page-scoped text chunk and its vector embedding for semantic search."""

    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name="chunks",
    )
    page_number = models.PositiveIntegerField()
    chunk_index = models.PositiveIntegerField()
    text = models.TextField()
    embedding = VectorField(dimensions=settings.EMBEDDING_DIM)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["document_id", "page_number", "chunk_index"]
        indexes = [
            models.Index(
                fields=["document", "page_number", "chunk_index"],
                name="chunk_doc_page_idx",
            ),
            *(
                []
                if getattr(settings, "USE_SQLITE_FOR_TESTS", False)
                else [
                    HnswIndex(
                        name="chunk_embedding_hnsw_idx",
                        fields=["embedding"],
                        m=16,
                        ef_construction=64,
                        opclasses=["vector_cosine_ops"],
                    ),
                    GinIndex(
                        SearchVector("text", config="simple"),
                        name="chunk_text_fts_gin_idx",
                    ),
                ]
            ),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["document", "page_number", "chunk_index"],
                name="unique_doc_page_chunk",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.document.original_filename} — {self.page_number}-bet (#{self.chunk_index})"
