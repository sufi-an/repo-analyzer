"""DRF serializers for the research API."""
from rest_framework import serializers

from .models import Finding, Repository, ResearchSession, ToolCall


# --------------------------------------------------------------------------- #
# Read serializers
# --------------------------------------------------------------------------- #

class RepositorySerializer(serializers.ModelSerializer):
    """Compact repository representation for list views."""
    session_count = serializers.IntegerField(read_only=True)
    finding_count = serializers.IntegerField(read_only=True)

    class Meta:
        model = Repository
        fields = [
            "id", "url", "name", "default_branch", "commit_sha",
            "created_at", "last_analyzed_at",
            "session_count", "finding_count",
        ]
        read_only_fields = fields


class FindingSerializer(serializers.ModelSerializer):
    """Finding as seen in session detail views."""

    class Meta:
        model = Finding
        fields = [
            "id", "file_path", "line_start", "line_end",
            "note", "created_at",
        ]
        read_only_fields = fields


class ToolCallSerializer(serializers.ModelSerializer):
    """Tool call entry in the agent's execution trace."""

    class Meta:
        model = ToolCall
        fields = [
            "id", "step_number", "tool_name", "tool_input",
            "tool_output", "is_error", "duration_ms", "created_at",
        ]
        read_only_fields = fields


class ResearchSessionListSerializer(serializers.ModelSerializer):
    """
    Compact session shape for list endpoints.

    Deliberately excludes findings and tool_calls — list views can return
    hundreds of rows and we don't want to ship a megabyte per request.
    """
    repository_url = serializers.CharField(source="repository.url", read_only=True)
    repository_name = serializers.CharField(source="repository.name", read_only=True)
    duration_seconds = serializers.FloatField(read_only=True)

    class Meta:
        model = ResearchSession
        fields = [
            "id", "repository", "repository_url", "repository_name",
            "question", "status",
            "tokens_input", "tokens_output", "tool_call_count", "step_count",
            "started_at", "completed_at", "duration_seconds",
        ]
        read_only_fields = fields


class ResearchSessionDetailSerializer(ResearchSessionListSerializer):
    """
    Full session view — includes findings, tool calls, and final answer.

    Used for GET /api/sessions/{id}/ where the client wants everything.
    """
    findings = FindingSerializer(many=True, read_only=True)
    tool_calls = ToolCallSerializer(many=True, read_only=True)

    class Meta(ResearchSessionListSerializer.Meta):
        fields = ResearchSessionListSerializer.Meta.fields + [
            "final_answer", "error_message",
            "findings", "tool_calls",
        ]


# --------------------------------------------------------------------------- #
# Write serializer: create a session
# --------------------------------------------------------------------------- #

class StartSessionSerializer(serializers.Serializer):
    """
    Input shape for POST /api/sessions/.

    Not a ModelSerializer — the inputs (repo_url, question) don't map 1:1
    to ResearchSession fields. The view validates these, creates a
    Repository + ResearchSession, runs the agent, and returns the result.
    """
    repo_url = serializers.URLField(max_length=500)
    question = serializers.CharField(max_length=2000, min_length=10)
    force_refresh = serializers.BooleanField(required=False, default=False)