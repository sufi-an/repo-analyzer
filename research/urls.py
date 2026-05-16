"""URL routes for the research app."""
from django.urls import path

from . import views

urlpatterns = [
    path("sessions/", views.sessions, name="sessions"),
    path("sessions/<int:session_id>/", views.session_detail, name="session-detail"),
    path("repos/", views.repository_list, name="repository-list"),
    path("repos/<int:repository_id>/sessions/", views.repository_sessions, name="repository-sessions"),
]