from django.db import models


class Repository(models.Model):
    """A GitHub repository that has been (or will be) researched."""

    url = models.URLField(unique=True, max_length=500)
    name = models.CharField(max_length=255, help_text="Derived from URL, e.g. 'tiangolo/fastapi'")
    local_path = models.CharField(
        max_length=500,
        blank=True,
        help_text="Absolute path to the cloned repo on disk",
    )
    default_branch = models.CharField(max_length=100, blank=True, default="")
    commit_sha = models.CharField(
        max_length=40,
        blank=True,
        default="",
        help_text="SHA of HEAD when last cloned/pulled; lets us know what version findings refer to",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    last_analyzed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name_plural = "Repositories"
        ordering = ["-last_analyzed_at", "-created_at"]

    def __str__(self) -> str:
        return self.name or self.url
