"""Integration tests for pgvector search ordering, READY filtering, worker, and cascade delete."""
from __future__ import annotations

import math
from pathlib import Path

from unittest.mock import patch

import fitz
import pytest
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.urls import reverse

from documents.models import Document, DocumentChunk
from services.pdf_extraction import SCANNED_PDF_ERROR_MESSAGE
from services.processor import process_document
from services.search import search_documents


class DeterministicEmbedder:
    """Test double producing controlled unit-length vectors of EMBEDDING_DIM dimensions."""

    def __init__(self, query_vec: list[float], passage_vecs: list[list[float]] | None = None) -> None:
        self._query_vec = query_vec
        self._passage_vecs = passage_vecs or []

    def embed_query(self, query: str) -> list[float]:
        return self._query_vec

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if self._passage_vecs:
            return self._passage_vecs[: len(texts)]
        return [self._query_vec for _ in texts]


def _unit_vector_with_cosine(cosine: float, dim: int, orthogonal_slot: int = 1) -> list[float]:
    """Construct a unit vector whose dot-product (cosine) with e_0 equals `cosine`."""
    vec = [0.0] * dim
    vec[0] = cosine
    vec[orthogonal_slot] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return vec


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text.strip():
            page.insert_htmlbox(fitz.Rect(50, 50, 540, 780), text)
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.mark.django_db
def test_search_documents_orders_by_similarity_and_ignores_non_ready_docs() -> None:
    """Search returns Top-10 READY chunks sorted highest similarity first, skipping PENDING/FAILED."""
    dim = settings.EMBEDDING_DIM
    query_vec = _unit_vector_with_cosine(1.0, dim)

    ready_doc = Document.objects.create(
        file=SimpleUploadedFile("mehnat_kodeksi.pdf", b"%PDF-1.4"),
        original_filename="mehnat_kodeksi.pdf",
        status=Document.Status.READY,
        page_count=20,
    )
    pending_doc = Document.objects.create(
        file=SimpleUploadedFile("kutayotgan.pdf", b"%PDF-1.4"),
        original_filename="kutayotgan.pdf",
        status=Document.Status.PENDING,
    )
    failed_doc = Document.objects.create(
        file=SimpleUploadedFile("xato.pdf", b"%PDF-1.4"),
        original_filename="xato.pdf",
        status=Document.Status.FAILED,
    )

    # Non-ready chunks with perfect 1.0 similarity MUST be excluded from results
    DocumentChunk.objects.create(
        document=pending_doc,
        page_number=1,
        chunk_index=0,
        text="Kutayotgan hujjat matni",
        embedding=query_vec,
    )
    DocumentChunk.objects.create(
        document=failed_doc,
        page_number=1,
        chunk_index=0,
        text="Xato hujjat matni",
        embedding=query_vec,
    )

    # Create 12 ready chunks in shuffled similarity order to test ordering and Top-10 cap
    cosines = [0.74, 0.89, 0.81, 0.91, 0.72, 0.86, 0.77, 0.84, 0.70, 0.88, 0.79, 0.75]
    for idx, cos_val in enumerate(cosines, start=1):
        DocumentChunk.objects.create(
            document=ready_doc,
            page_number=idx,
            chunk_index=0,
            text=f"Modda matni sahifa {idx}",
            embedding=_unit_vector_with_cosine(cos_val, dim, orthogonal_slot=(idx % 10) + 1),
        )

    embedder = DeterministicEmbedder(query_vec=query_vec)
    results = search_documents(
        "ish haqi qanday hisoblanadi",
        top_k=10,
        embedder=embedder,
        hybrid_weight=0.0,
    )

    assert len(results) == 10
    assert all(r.filename == "mehnat_kodeksi.pdf" for r in results)

    expected_top_10 = sorted(cosines, reverse=True)[:10]
    actual_raw = [r.raw_similarity for r in results]
    for actual, expected in zip(actual_raw, expected_top_10, strict=True):
        assert actual == pytest.approx(expected, abs=1e-3)

    # Strictly sorted descending by similarity_percent as well
    percents = [r.similarity_percent for r in results]
    assert percents == sorted(percents, reverse=True)


@pytest.mark.django_db
def test_worker_processor_marks_ready_and_marks_scanned_pdf_failed(
    tmp_path: Path, settings
) -> None:
    """process_document marks valid PDFs READY with chunks, and scanned PDFs FAILED with Uzbek message."""
    settings.MEDIA_ROOT = tmp_path
    dim = settings.EMBEDDING_DIM
    embedder = DeterministicEmbedder(query_vec=_unit_vector_with_cosine(1.0, dim))

    valid_doc = Document.objects.create(
        file=SimpleUploadedFile("nizom.pdf", _make_pdf_bytes(["Ish haqi hisoblash tartibi."])),
        original_filename="nizom.pdf",
        status=Document.Status.PENDING,
    )
    assert process_document(valid_doc, embedder=embedder) is True
    valid_doc.refresh_from_db()
    assert valid_doc.status == Document.Status.READY
    assert valid_doc.status_badge_label == "Tayyor"
    assert valid_doc.page_count == 1
    assert valid_doc.chunks.count() == 1

    scanned_doc = Document.objects.create(
        file=SimpleUploadedFile("skaner.pdf", _make_pdf_bytes([""])),
        original_filename="skaner.pdf",
        status=Document.Status.PENDING,
    )
    assert process_document(scanned_doc, embedder=embedder) is False
    scanned_doc.refresh_from_db()
    assert scanned_doc.status == Document.Status.FAILED
    assert scanned_doc.status_badge_label == "Xato"
    assert scanned_doc.error_message == SCANNED_PDF_ERROR_MESSAGE
    assert scanned_doc.chunks.count() == 0


@pytest.mark.django_db
def test_delete_document_removes_record_chunks_and_file(
    client, tmp_path: Path, settings
) -> None:
    """Deleting a document via POST deletes its DB record, all chunks/embeddings, and PDF file."""
    settings.MEDIA_ROOT = tmp_path
    dim = settings.EMBEDDING_DIM

    doc = Document.objects.create(
        file=SimpleUploadedFile("ochiriladigan.pdf", _make_pdf_bytes(["Matn"])),
        original_filename="ochiriladigan.pdf",
        status=Document.Status.READY,
    )
    stored_path = Path(doc.file.path)
    assert stored_path.exists()

    DocumentChunk.objects.create(
        document=doc,
        page_number=1,
        chunk_index=0,
        text="Matn",
        embedding=_unit_vector_with_cosine(0.85, dim),
    )
    assert DocumentChunk.objects.count() == 1

    response = client.post(reverse("documents:document_delete", args=[doc.pk]))
    assert response.status_code == 302
    assert Document.objects.count() == 0
    assert DocumentChunk.objects.count() == 0
    assert not stored_path.exists()


@pytest.mark.django_db
def test_hybrid_search_boosts_keyword_matches_including_uzbek_apostrophes() -> None:
    """Hybrid search safely queries Uzbek apostrophe words and boosts matching chunks."""
    dim = settings.EMBEDDING_DIM
    query_vec = _unit_vector_with_cosine(1.0, dim)

    doc = Document.objects.create(
        file=SimpleUploadedFile("talim.pdf", b"%PDF-1.4"),
        original_filename="talim.pdf",
        status=Document.Status.READY,
        page_count=2,
    )

    # Chunk A has slightly higher raw cosine (0.81) but zero keyword overlap
    DocumentChunk.objects.create(
        document=doc,
        page_number=1,
        chunk_index=0,
        text="Umumiy qoidalar va iqtisodiy tartiblar bayoni.",
        embedding=_unit_vector_with_cosine(0.81, dim, orthogonal_slot=1),
    )
    # Chunk B has slightly lower raw cosine (0.80) but exact Uzbek keyword match ("ta'lim", "154")
    DocumentChunk.objects.create(
        document=doc,
        page_number=2,
        chunk_index=0,
        text="154-modda. O'zbekiston Respublikasida oliy ta'lim tizimi to'g'risida.",
        embedding=_unit_vector_with_cosine(0.80, dim, orthogonal_slot=2),
    )

    embedder = DeterministicEmbedder(query_vec=query_vec)
    results = search_documents(
        "154-modda ta\u2019lim tizimi",
        top_k=10,
        embedder=embedder,
        hybrid_weight=0.05,
    )

    assert len(results) == 2
    assert results[0].page_number == 2
    assert results[0].keyword_score > 0.0
    assert results[0].similarity_percent >= results[1].similarity_percent
    assert "<mark>154</mark>" in str(results[0].highlighted_snippet)


@pytest.mark.django_db
def test_http_views_render_uzbek_ui_and_handle_upload(
    client, tmp_path: Path, settings
) -> None:
    """Verify healthcheck, document upload/list page, and search results template rendering."""
    settings.MEDIA_ROOT = tmp_path
    dim = settings.EMBEDDING_DIM
    query_vec = _unit_vector_with_cosine(1.0, dim)

    health_resp = client.get(reverse("documents:health"))
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    # Upload a valid PDF via POST /documents/
    pdf_upload = SimpleUploadedFile(
        "soliq_kodeksi.pdf",
        _make_pdf_bytes(["Soliq stavkalari va hisoblash tartibi."]),
        content_type="application/pdf",
    )
    upload_resp = client.post(
        reverse("documents:document_list"),
        {"files": [pdf_upload]},
        follow=True,
    )
    assert upload_resp.status_code == 200
    assert "Tayyorlanmoqda" in upload_resp.content.decode("utf-8")

    doc = Document.objects.get(original_filename="soliq_kodeksi.pdf")
    process_document(doc, embedder=DeterministicEmbedder(query_vec=query_vec))

    list_resp = client.get(reverse("documents:document_list"))
    assert "Tayyor" in list_resp.content.decode("utf-8")

    with patch(
        "services.search.get_embedding_service",
        return_value=DeterministicEmbedder(query_vec=query_vec),
    ):
        search_resp = client.get(reverse("documents:search"), {"q": "soliq stavkalari"})
    assert search_resp.status_code == 200
    html = search_resp.content.decode("utf-8")
    assert "soliq_kodeksi.pdf" in html
    assert "1-bet" in html
    assert "<mark>Soliq</mark>" in html


@pytest.mark.django_db
def test_df_filter_ignores_ubiquitous_corpus_word_and_boosts_rare_word() -> None:
    """When a word ('xodim') appears in almost all chunks, only the rare word ('homilador') gets boosted."""
    dim = settings.EMBEDDING_DIM
    query_vec = _unit_vector_with_cosine(1.0, dim)

    doc = Document.objects.create(
        file=SimpleUploadedFile("kodeks.pdf", b"%PDF-1.4"),
        original_filename="kodeks.pdf",
        status=Document.Status.READY,
        page_count=3,
    )

    # 5 generic chunks containing ubiquitous word 'xodim' with higher raw vector score (0.805)
    for i in range(5):
        DocumentChunk.objects.create(
            document=doc,
            page_number=1,
            chunk_index=i,
            text=f"Xodim mehnat huquqlari va xodim majburiyatlari {i}-band.",
            embedding=_unit_vector_with_cosine(0.805, dim, orthogonal_slot=i + 1),
        )

    # 1 specific chunk on page 2 containing rare 'homilador' + 'antenatal' with raw vector 0.800
    DocumentChunk.objects.create(
        document=doc,
        page_number=2,
        chunk_index=0,
        text="Homilador ayollarga antenatal parvarishlash uchun qo'shimcha bo'sh kunlar beriladi.",
        embedding=_unit_vector_with_cosine(0.800, dim, orthogonal_slot=7),
    )
    # Neighbor chunk on page 2 to verify wider snippet expansion
    DocumentChunk.objects.create(
        document=doc,
        page_number=2,
        chunk_index=1,
        text="Ushbu kunlar davomida o'rtacha ish haqi to'liq saqlanadi.",
        embedding=_unit_vector_with_cosine(0.750, dim, orthogonal_slot=8),
    )

    embedder = DeterministicEmbedder(query_vec=query_vec)
    results = search_documents(
        "homilador xodimga qanday imtiyoz bor",
        top_k=5,
        embedder=embedder,
        hybrid_weight=0.055,
    )

    assert results[0].page_number == 2
    assert "antenatal" in results[0].text
    assert "o'rtacha ish haqi to'liq saqlanadi." in results[0].snippet
    # Generic 'xodim'-only chunks received zero keyword score
    assert results[1].keyword_score == 0.0


@pytest.mark.django_db
def test_reindex_command_rechunks_ready_documents(tmp_path: Path, settings) -> None:
    """`python manage.py reindex` re-extracts and re-embeds all ready documents."""
    settings.MEDIA_ROOT = tmp_path
    dim = settings.EMBEDDING_DIM
    embedder = DeterministicEmbedder(query_vec=_unit_vector_with_cosine(1.0, dim))

    doc = Document.objects.create(
        file=SimpleUploadedFile("reindex_test.pdf", _make_pdf_bytes(["Birinchi gap. Ikkinchi gap."])),
        original_filename="reindex_test.pdf",
        status=Document.Status.READY,
    )
    with patch("documents.management.commands.reindex.get_embedding_service", return_value=embedder):
        call_command("reindex")

    doc.refresh_from_db()
    assert doc.status == Document.Status.READY
    assert doc.chunks.count() == 1



