"""App configuration for documents."""
from django.apps import AppConfig


class DocumentsConfig(AppConfig):
    """Django AppConfig for the documents application."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "documents"
    verbose_name = "PDF Hujjatlar"
