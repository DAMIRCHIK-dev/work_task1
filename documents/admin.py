"""Django admin registration for Document and DocumentChunk."""
from django.contrib import admin

from documents.models import Document, DocumentChunk


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    """Admin configuration for uploaded PDF documents."""

    list_display = (
        "original_filename",
        "status",
        "page_count",
        "file_size",
        "created_at",
    )
    list_filter = ("status", "created_at")
    search_fields = ("original_filename", "error_message")
    readonly_fields = ("created_at", "updated_at")


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    """Admin configuration for extracted document chunks."""

    list_display = ("document", "page_number", "chunk_index", "created_at")
    list_filter = ("document",)
    search_fields = ("text", "document__original_filename")
    readonly_fields = ("created_at",)
