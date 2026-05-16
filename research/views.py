"""DRF views for the research API."""
import logging

from django.db.models import Count
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from agent.core import run_research
from agent.repo_manager import RepoManagerError, get_or_clone

from .models import Repository, ResearchSession
from .serializers import (
    RepositorySerializer,
    ResearchSessionDetailSerializer,
    ResearchSessionListSerializer,
    StartSessionSerializer,
)

logger = logging.getLogger(__name__)


# =========================================================================== #
# POST /api/sessions/  — start a research session (sync)
# =========================================================================== #

@api_view(["GET", "POST"])
def sessions(request):
    """
    GET /api/sessions/   — list sessions
    POST /api/sessions/  — create and run a new research session (sync)
    """
    if request.method == "POST":
        return _start_session(request)
    return _list_sessions(request)


def _start_session(request):
    """Implementation of POST — extracted for readability."""
    serializer = StartSessionSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    data = serializer.validated_data

    try:
        resolved = get_or_clone(
            data["repo_url"],
            force_refresh=data.get("force_refresh", False),
        )
    except RepoManagerError as e:
        return Response(
            {"error": "repo_resolution_failed", "detail": str(e)},
            status=status.HTTP_400_BAD_REQUEST,
        )

    session = ResearchSession.objects.create(
        repository=resolved.repository,
        question=data["question"],
        status=ResearchSession.Status.PENDING,
    )

    try:
        run_research(session)
    except Exception as e:
        logger.exception("Unhandled error during agent run for session %s", session.id)
        session.refresh_from_db()
        if session.status not in (
            ResearchSession.Status.COMPLETED,
            ResearchSession.Status.FAILED,
        ):
            session.status = ResearchSession.Status.FAILED
            session.error_message = f"Unhandled error: {e}"
            session.save(update_fields=["status", "error_message"])

    session = (
        ResearchSession.objects
        .select_related("repository")
        .prefetch_related("findings", "tool_calls")
        .get(id=session.id)
    )
    return Response(
        ResearchSessionDetailSerializer(session).data,
        status=status.HTTP_201_CREATED,
    )


# =========================================================================== #
# GET /api/sessions/{id}/  — retrieve one session with full detail
# =========================================================================== #

@api_view(["GET"])
def session_detail(request, session_id: int):
    """Return one session with its findings and tool call trace."""
    session = get_object_or_404(
        ResearchSession.objects
        .select_related("repository")
        .prefetch_related("findings", "tool_calls"),
        id=session_id,
    )
    return Response(ResearchSessionDetailSerializer(session).data)


# =========================================================================== #
# GET /api/sessions/  — list all sessions
# =========================================================================== #

def _list_sessions(request):
    """Implementation of GET — extracted for readability."""
    qs = ResearchSession.objects.select_related("repository").order_by("-started_at")

    status_filter = request.query_params.get("status")
    if status_filter:
        qs = qs.filter(status=status_filter)

    total = qs.count()
    limit = _safe_int(request.query_params.get("limit"), default=20, max_val=100)
    offset = _safe_int(request.query_params.get("offset"), default=0, max_val=10_000)

    page = qs[offset : offset + limit]
    return Response({
        "count": total,
        "limit": limit,
        "offset": offset,
        "results": ResearchSessionListSerializer(page, many=True).data,
    })

# =========================================================================== #
# GET /api/repos/  — list all repositories researched
# =========================================================================== #

@api_view(["GET"])
def repository_list(request):
    """List repositories with session and finding counts."""
    repos = (
        Repository.objects
        .annotate(
            session_count=Count("sessions", distinct=True),
            finding_count=Count("findings", distinct=True),
        )
        .order_by("-last_analyzed_at", "-created_at")
    )
    return Response(RepositorySerializer(repos, many=True).data)


# =========================================================================== #
# GET /api/repos/{id}/sessions/  — past sessions for a repo
# =========================================================================== #

@api_view(["GET"])
def repository_sessions(request, repository_id: int):
    """List all sessions for a given repository, most recent first."""
    repo = get_object_or_404(Repository, id=repository_id)
    sessions = (
        ResearchSession.objects
        .select_related("repository")
        .filter(repository=repo)
        .order_by("-started_at")
    )
    return Response({
        "repository": RepositorySerializer(
            Repository.objects.filter(id=repo.id).annotate(
                session_count=Count("sessions", distinct=True),
                finding_count=Count("findings", distinct=True),
            ).first()
        ).data,
        "sessions": ResearchSessionListSerializer(sessions, many=True).data,
    })


# =========================================================================== #
# Helpers
# =========================================================================== #

def _safe_int(value, *, default: int, max_val: int) -> int:
    """Parse a query-param int with bounds. Falls back to default on bad input."""
    if value is None:
        return default
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, min(n, max_val))