"""URL routes for documents app."""
from django.urls import path

from documents import views

app_name = "documents"

urlpatterns = [
    path("health/", views.health_view, name="health"),
    path("", views.home_placeholder_view, name="search"),
]
