"""Background worker management command skeleton (completed in Step 4)."""
import time
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    """Poll database for pending PDF documents and process them."""

    help = "Kutilayotgan PDF hujjatlarni fonda qayta ishlash worker jarayoni."

    def handle(self, *args: Any, **options: Any) -> None:
        """Run worker polling loop."""
        self.stdout.write(self.style.SUCCESS("Worker ishga tushdi..."))
        while True:
            time.sleep(settings.WORKER_POLL_INTERVAL)
