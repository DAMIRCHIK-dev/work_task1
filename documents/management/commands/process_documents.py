"""Background worker command polling PostgreSQL for pending PDF documents."""
from __future__ import annotations

import logging
import signal
import threading
import time
from types import FrameType
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandParser
from django.db import close_old_connections

from services.embedding import warmup_embedding_service
from services.processor import (
    claim_next_pending_document,
    process_document,
    reset_stale_processing_documents,
)

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    """Continuously poll for pending documents, extract chunks, and store embeddings."""

    help = "Kutilayotgan (pending) PDF hujjatlarni fonda vektorlashtiruvchi worker."

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._running = True

    def add_arguments(self, parser: CommandParser) -> None:
        parser.add_argument(
            "--once",
            action="store_true",
            help="Navbatdagi barcha pending hujjatlarni qayta ishlab, so'ng to'xtash.",
        )

    def _handle_shutdown(self, signum: int, frame: FrameType | None) -> None:
        self.stdout.write(self.style.WARNING(f"Signal {signum} qabul qilindi, worker to'xtatilmoqda..."))
        self._running = False

    def handle(self, *args: Any, **options: Any) -> None:
        run_once = bool(options.get("once"))
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._handle_shutdown)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, self._handle_shutdown)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

        # Preload and warm up singleton embedding model once at worker process startup
        self.stdout.write("Embedding modeli yuklanmoqda va qizdirilmoqda...")
        embedder = warmup_embedding_service()
        self.stdout.write(
            self.style.SUCCESS(
                f"Embedding modeli tayyor: {embedder.model_name} ({embedder.expected_dim} o'lcham)"
            )
        )

        recovered = reset_stale_processing_documents()
        if recovered:
            self.stdout.write(
                self.style.WARNING(f"{recovered} ta uzilib qolgan hujjat qayta navbatga qo'yildi.")
            )

        while self._running:
            close_old_connections()
            document = claim_next_pending_document()
            if document is not None:
                self.stdout.write(f"Qayta ishlanmoqda: {document.original_filename} (id={document.pk})")
                process_document(document, embedder=embedder)
                continue

            if run_once:
                break

            time.sleep(settings.WORKER_POLL_INTERVAL)
