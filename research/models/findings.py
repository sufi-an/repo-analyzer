


from django.db import models

from research.models.repository import Repository
from research.models.session import ResearchSession



class Finding(models.Model):
    """
    A semantic note the agent chose to record about a specific code location.

    Findings are the agent's curated knowledge — what survives beyond the
    raw tool trace. They are queryable across sessions on the same repo,
    which lets future sessions reuse prior research instead of starting over.
    """

    session = models.ForeignKey(
        ResearchSession,
        on_delete=models.CASCADE,
        related_name="findings",
    )
    # Denormalized FK to Repository: enables efficient cross-session lookup
    # ("what has been discovered about this repo, across all sessions?")
    # without joining through ResearchSession every time.
    repository = models.ForeignKey(
        Repository,
        on_delete=models.CASCADE,
        related_name="findings",
    )
    file_path = models.CharField(max_length=500)
    line_start = models.IntegerField(null=True, blank=True)
    line_end = models.IntegerField(null=True, blank=True)
    note = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["repository", "-created_at"]),
            models.Index(fields=["session"]),
            models.Index(fields=["file_path"]),
        ]

    def __str__(self) -> str:
        loc = self.file_path
        if self.line_start:
            loc += f":{self.line_start}"
            if self.line_end and self.line_end != self.line_start:
                loc += f"-{self.line_end}"
        return f"{loc} — {self.note[:60]}"