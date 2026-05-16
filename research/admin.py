
from django.contrib import admin
from django.utils.html import format_html

from .models import Finding, Repository, ResearchSession, ToolCall


@admin.register(Repository)
class RepositoryAdmin(admin.ModelAdmin):
    list_display = ("name", "url", "commit_sha_short", "last_analyzed_at", "session_count")
    search_fields = ("name", "url")
    readonly_fields = ("created_at",)

    @admin.display(description="Commit")
    def commit_sha_short(self, obj: Repository) -> str:
        return obj.commit_sha[:8] if obj.commit_sha else "—"

    @admin.display(description="Sessions")
    def session_count(self, obj: Repository) -> int:
        return obj.sessions.count()


class ToolCallInline(admin.TabularInline):
    model = ToolCall
    extra = 0
    readonly_fields = ("step_number", "tool_name", "tool_input", "tool_output_preview", "is_error", "duration_ms")
    fields = readonly_fields
    can_delete = False

    @admin.display(description="Output preview")
    def tool_output_preview(self, obj: ToolCall) -> str:
        return (obj.tool_output[:200] + "…") if len(obj.tool_output) > 200 else obj.tool_output


class FindingInline(admin.TabularInline):
    model = Finding
    extra = 0
    fk_name = "session"
    fields = ("file_path", "line_start", "line_end", "note")
    readonly_fields = fields
    can_delete = False


@admin.register(ResearchSession)
class ResearchSessionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "repository",
        "question_preview",
        "status_badge",
        "step_count",
        "tool_call_count",
        "tokens_input",
        "tokens_output",
        "started_at",
    )
    list_filter = ("status", "repository")
    search_fields = ("question", "final_answer")
    readonly_fields = (
        "repository", "question", "final_answer", "status", "error_message",
        "tokens_input", "tokens_output", "tool_call_count", "step_count",
        "started_at", "completed_at",
    )
    inlines = [FindingInline, ToolCallInline]

    @admin.display(description="Question")
    def question_preview(self, obj: ResearchSession) -> str:
        return obj.question[:80] + ("…" if len(obj.question) > 80 else "")

    @admin.display(description="Status")
    def status_badge(self, obj: ResearchSession) -> str:
        colors = {
            "pending": "gray",
            "running": "blue",
            "completed": "green",
            "failed": "red",
        }
        color = colors.get(obj.status, "black")
        return format_html(
            '<span style="color: white; background: {}; padding: 2px 8px; border-radius: 4px;">{}</span>',
            color,
            obj.status,
        )


@admin.register(Finding)
class FindingAdmin(admin.ModelAdmin):
    list_display = ("id", "repository", "file_path", "line_range", "note_preview", "created_at")
    list_filter = ("repository",)
    search_fields = ("file_path", "note")
    readonly_fields = ("created_at",)

    @admin.display(description="Lines")
    def line_range(self, obj: Finding) -> str:
        if obj.line_start is None:
            return "—"
        if obj.line_end and obj.line_end != obj.line_start:
            return f"{obj.line_start}–{obj.line_end}"
        return str(obj.line_start)

    @admin.display(description="Note")
    def note_preview(self, obj: Finding) -> str:
        return obj.note[:100] + ("…" if len(obj.note) > 100 else "")


@admin.register(ToolCall)
class ToolCallAdmin(admin.ModelAdmin):
    list_display = ("id", "session", "step_number", "tool_name", "is_error", "duration_ms", "created_at")
    list_filter = ("tool_name", "is_error")
    search_fields = ("tool_input", "tool_output")
    readonly_fields = ("session", "step_number", "tool_name", "tool_input", "tool_output", "is_error", "duration_ms", "created_at")