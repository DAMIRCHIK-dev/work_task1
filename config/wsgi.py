"""WSGI config with startup embedding and extractive QA model warmup."""
import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

application = get_wsgi_application()

if os.getenv("WARMUP_EMBEDDING_ON_STARTUP", "1").lower() in {"1", "true", "yes"}:
    from services.embedding import warmup_embedding_service
    from services.qa import warmup_qa_service

    warmup_embedding_service()
    warmup_qa_service()
