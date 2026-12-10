"""URL routes for documents and semantic search."""
from django.urls import path

from documents import views

app_name = "documents"

urlpatterns = [
    path("health/", views.health_view, name="health"),
    path("", views.search_placeholder_view, name="search"),
    path("documents/", views.document_list_view, name="document_list"),
    path("documents/status/", views.document_status_api_view, name="document_status_api"),
    path("documents/<int:pk>/delete/", views.document_delete_view, name="document_delete"),
]
