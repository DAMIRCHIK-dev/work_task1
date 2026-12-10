"""Thin HTTP views for healthcheck, PDF document management, and search."""
from __future__ import annotations

from pathlib import Path
import time

from django.conf import settings
from django.contrib import messages
from django.db.models import Count
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from documents.forms import validate_uploaded_files
from documents.models import Document
from services.qa import DirectAnswer
from services.search import SearchResult, search_with_direct_answer


@require_GET
def health_view(request: HttpRequest) -> JsonResponse:
    """Lightweight container healthcheck endpoint."""
    return JsonResponse({"status": "ok"})


@require_GET
def search_view(request: HttpRequest) -> HttpResponse:
    """Render centered search page and Top-10 semantically similar passages across READY PDFs."""
    raw_query = (request.GET.get("q") or "").strip()
    ready_count = Document.objects.filter(status=Document.Status.READY).count()
    processing_count = Document.objects.filter(
        status__in=[Document.Status.PENDING, Document.Status.PROCESSING]
    ).count()

    results: list[SearchResult] = []
    direct_answer: DirectAnswer | None = None
    elapsed_ms = 0
    has_searched = bool(raw_query)

    if has_searched and ready_count > 0:
        started = time.perf_counter()
        direct_answer, results = search_with_direct_answer(raw_query, top_k=10)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

    return render(
        request,
        "documents/search.html",
        {
            "query": raw_query,
            "has_searched": has_searched,
            "direct_answer": direct_answer,
            "results": results,
            "ready_count": ready_count,
            "processing_count": processing_count,
            "elapsed_ms": elapsed_ms,
        },
    )


@require_http_methods(["GET", "POST"])
def document_list_view(request: HttpRequest) -> HttpResponse:
    """Display uploaded PDF documents and enqueue newly uploaded PDFs without blocking."""
    if request.method == "POST":
        uploaded_files = request.FILES.getlist("files")
        errors = validate_uploaded_files(uploaded_files)
        if errors:
            for error in errors:
                messages.error(request, error)
            return redirect("documents:document_list")

        created_count = 0
        for uploaded_file in uploaded_files:
            safe_name = Path(uploaded_file.name or "hujjat.pdf").name
            Document.objects.create(
                file=uploaded_file,
                original_filename=safe_name,
                file_size=uploaded_file.size or 0,
                status=Document.Status.PENDING,
            )
            created_count += 1

        if created_count == 1:
            messages.success(
                request,
                "PDF hujjat muvaffaqiyatli yuklandi va qayta ishlash navbatiga qo'yildi.",
            )
        else:
            messages.success(
                request,
                f"{created_count} ta PDF hujjat muvaffaqiyatli yuklandi va qayta ishlash navbatiga qo'yildi.",
            )
        return redirect("documents:document_list")

    documents = list(
        Document.objects.annotate(chunk_count=Count("chunks")).order_by("-created_at")
    )
    has_processing = any(doc.is_in_progress for doc in documents)

    return render(
        request,
        "documents/document_list.html",
        {
            "documents": documents,
            "has_processing": has_processing,
            "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        },
    )


@require_GET
def document_status_api_view(request: HttpRequest) -> JsonResponse:
    """Return lightweight status snapshot so the UI can refresh when worker finishes."""
    docs = Document.objects.values("id", "status", "page_count", "error_message")
    in_progress_ids = [
        item["id"]
        for item in docs
        if item["status"] in {Document.Status.PENDING, Document.Status.PROCESSING}
    ]
    return JsonResponse(
        {
            "in_progress_count": len(in_progress_ids),
            "in_progress_ids": in_progress_ids,
        }
    )


@require_POST
def document_delete_view(request: HttpRequest, pk: int) -> HttpResponse:
    """Delete a PDF document, its physical file, and all associated chunks/embeddings."""
    document = get_object_or_404(Document, pk=pk)
    filename = document.original_filename
    document.delete()
    messages.success(
        request,
        f"'{filename}' hujjati va uning barcha bo'laklari o'chirildi.",
    )
    return redirect("documents:document_list")
