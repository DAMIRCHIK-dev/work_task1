"""Process-wide singleton embedding service backed by SentenceTransformers."""
from __future__ import annotations

import logging
import os
import threading
from typing import Protocol

from django.conf import settings

from services.normalization import normalize_uzbek_text

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for embedding passages and search queries (allows lightweight test doubles)."""

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encode normalized document chunks into unit-length embedding vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Encode a normalized user search query into a unit-length embedding vector."""


def resolve_model_prefixes(
    model_name: str,
    passage_override: str = "",
    query_override: str = "",
) -> tuple[str, str]:
    """Return (passage_prefix, query_prefix); auto-enables e5 prefixes when model is e5."""
    is_e5_family = "e5" in model_name.lower()
    default_passage = "passage: " if is_e5_family else ""
    default_query = "query: " if is_e5_family else ""

    passage_prefix = passage_override if passage_override != "" else default_passage
    query_prefix = query_override if query_override != "" else default_query
    return passage_prefix, query_prefix


class EmbeddingService:
    """Thread-safe singleton wrapper around SentenceTransformer loaded once per process."""

    _instance: EmbeddingService | None = None
    _lock = threading.Lock()

    def __init__(
        self,
        model_name: str | None = None,
        expected_dim: int | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.expected_dim = expected_dim or settings.EMBEDDING_DIM
        self.passage_prefix, self.query_prefix = resolve_model_prefixes(
            self.model_name,
            passage_override=getattr(settings, "EMBEDDING_PASSAGE_PREFIX", ""),
            query_override=getattr(settings, "EMBEDDING_QUERY_PREFIX", ""),
        )

        offline_mode = os.getenv("HF_HUB_OFFLINE", "0").lower() in {"1", "true", "yes"}
        logger.info(
            "Loading embedding model '%s' (offline=%s)...",
            self.model_name,
            offline_mode,
        )
        self._model = SentenceTransformer(
            self.model_name,
            local_files_only=offline_mode,
        )
        self._model.max_seq_length = int(getattr(settings, "EMBEDDING_MAX_SEQ_LENGTH", 256))

        actual_dim = self._model.get_sentence_embedding_dimension()
        if actual_dim != self.expected_dim:
            raise RuntimeError(
                f"Model '{self.model_name}' produces {actual_dim}-dim vectors, "
                f"but EMBEDDING_DIM is configured as {self.expected_dim}."
            )

    @classmethod
    def get_instance(cls) -> EmbeddingService:
        """Return the process-wide singleton EmbeddingService instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Normalize texts, prepend passage prefix (for e5), and return L2-normalized vectors."""
        if not texts:
            return []

        prepared = [
            f"{self.passage_prefix}{normalize_uzbek_text(text)}"
            for text in texts
        ]
        vectors = self._model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Normalize query, prepend query prefix (for e5), and return L2-normalized vector."""
        cleaned = normalize_uzbek_text(query)
        prepared = f"{self.query_prefix}{cleaned}"
        vector = self._model.encode(
            [prepared],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


def get_embedding_service() -> EmbeddingService:
    """Convenience accessor for the process-wide singleton EmbeddingService."""
    return EmbeddingService.get_instance()


def warmup_embedding_service() -> EmbeddingService:
    """Load the singleton model and run one dummy inference pass at process startup."""
    service = EmbeddingService.get_instance()
    service.embed_query("mehnat kodeksi")
    logger.info("Embedding model warmup completed for '%s'.", service.model_name)
    return service

