

from django.db import models

# from research.models import Repository



class ResearchSession(models.Model):
    """One question asked against a repository, with its full agent run."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    repository = models.ForeignKey(
       'research.Repository',
        on_delete=models.CASCADE,
        related_name="sessions",
    )
    question = models.TextField()
    final_answer = models.TextField(blank=True, default="")
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    error_message = models.TextField(blank=True, default="")

    # Cost / usage tracking — useful for the "cost awareness" eval criterion
    tokens_input = models.IntegerField(default=0)
    tokens_output = models.IntegerField(default=0)
    tool_call_count = models.IntegerField(default=0)
    step_count = models.IntegerField(
        default=0,
        help_text="Number of LLM round-trips taken by the agent",
    )

    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]
        indexes = [
            models.Index(fields=["repository", "-started_at"]),
            models.Index(fields=["status"]),
        ]

    def __str__(self) -> str:
        return f"[{self.status}] {self.question[:60]}"

    @property
    def duration_seconds(self) -> float | None:
        if self.completed_at and self.started_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None


class ToolCall(models.Model):
    """
    Raw, append-only log of every tool the agent invoked.

    Distinct from Finding: this is the *execution trace* (good for debugging,
    auditing, cost analysis). Finding is the *semantic knowledge* the agent
    chose to record.
    """

    session = models.ForeignKey(
        ResearchSession,
        on_delete=models.CASCADE,
        related_name="tool_calls",
    )
    step_number = models.IntegerField(help_text="0-indexed step within the session")
    tool_name = models.CharField(max_length=100)
    tool_input = models.JSONField(default=dict)
    tool_output = models.TextField(
        blank=True,
        default="",
        help_text="Truncated output; full output is not persisted to keep DB lean",
    )
    is_error = models.BooleanField(default=False)
    duration_ms = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["session", "step_number"]
        indexes = [
            models.Index(fields=["session", "step_number"]),
            models.Index(fields=["tool_name"]),
        ]

    def __str__(self) -> str:
        return f"#{self.step_number} {self.tool_name}"
