"""HTTP views for healthcheck, documents, and search."""
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import render


def health_view(request: HttpRequest) -> JsonResponse:
    """Lightweight container healthcheck endpoint."""
    return JsonResponse({"status": "ok"})


def home_placeholder_view(request: HttpRequest) -> HttpResponse:
    """Initial skeleton landing view."""
    return render(request, "base.html")
