"""
Repo manager: clones GitHub repositories into a cache directory and keeps
the `Repository` model in sync with what's on disk.

This is the only module that shells out to git. Tools downstream just receive
a Repository instance and use `repository.local_path`.
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from django.conf import settings
from django.utils import timezone
from git import GitCommandError, Repo as GitRepo

from research.models import Repository

logger = logging.getLogger(__name__)

# Accept https://github.com/{owner}/{repo}[.git][/...]
# Reject anything else — no SSH URLs, no other hosts, no local paths via this entrypoint.
GITHUB_URL_RE = re.compile(
    r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)


class RepoManagerError(Exception):
    """Raised for any repo-resolution or clone failure."""


@dataclass
class ResolvedRepo:
    """Lightweight value type returned by `get_or_clone`."""
    repository: Repository
    was_cloned: bool       # True if we cloned/refreshed; False if cache hit
    local_path: Path


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def get_or_clone(url: str, force_refresh: bool = False) -> ResolvedRepo:
    """
    Resolve a GitHub URL to a cloned, ready-to-read repository.

    Behavior:
      - If repo exists in DB AND on disk AND force_refresh=False  → reuse
      - Otherwise → (re)clone fresh and update the DB row

    Raises RepoManagerError on bad URLs or clone failures.
    """
    normalized_url = _normalize_url(url)
    owner, name = _parse_owner_repo(normalized_url)
    full_name = f"{owner}/{name}"

    cache_path = _cache_path_for(normalized_url)

    # Find-or-create the DB row. We do this first so even a failed clone
    # leaves a record we can debug later.
    repo, created = Repository.objects.get_or_create(
        url=normalized_url,
        defaults={"name": full_name, "local_path": str(cache_path)},
    )

    cache_is_valid = cache_path.exists() and (cache_path / ".git").is_dir()

    if cache_is_valid and not force_refresh:
        logger.info("Cache hit for %s", normalized_url)
        return ResolvedRepo(repository=repo, was_cloned=False, local_path=cache_path)

    # Need to (re)clone.
    if cache_path.exists():
        logger.info("Removing stale cache at %s", cache_path)
        shutil.rmtree(cache_path, ignore_errors=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Cloning %s into %s", normalized_url, cache_path)
        git_repo = GitRepo.clone_from(
            normalized_url,
            str(cache_path),
            depth=1,                  # shallow clone — history isn't needed
            single_branch=True,       # only the default branch
            no_tags=True,
        )
    except GitCommandError as e:
        raise RepoManagerError(f"Failed to clone {normalized_url}: {e}") from e

    # Capture state for the DB row.
    try:
        commit_sha = git_repo.head.commit.hexsha
        default_branch = git_repo.active_branch.name
    except Exception:  # detached HEAD edge case
        commit_sha = ""
        default_branch = ""

    repo.name = full_name
    repo.local_path = str(cache_path)
    repo.commit_sha = commit_sha
    repo.default_branch = default_branch
    repo.last_analyzed_at = timezone.now()
    repo.save()

    return ResolvedRepo(repository=repo, was_cloned=True, local_path=cache_path)


def safe_join(repo_root: Path, relative_path: str) -> Path:
    """
    Resolve a user-supplied path inside a repo, guarding against traversal.

    Tools accept paths from the LLM, which is *not* a trusted source.
    `..` segments or absolute paths must not escape the repo root.

    Returns the resolved absolute path. Raises RepoManagerError on escape attempts.
    """
    # Normalize the input: strip leading slashes so "/foo" is treated as "foo".
    cleaned = relative_path.lstrip("/\\").strip()

    if cleaned in ("", "."):
        return repo_root.resolve()

    candidate = (repo_root / cleaned).resolve()
    root_resolved = repo_root.resolve()

    # Python 3.9+: Path.is_relative_to
    if not candidate.is_relative_to(root_resolved):
        raise RepoManagerError(
            f"Path '{relative_path}' escapes repository root"
        )
    return candidate


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #

def _normalize_url(url: str) -> str:
    """Strip trailing slashes, .git suffix, query strings, fragments."""
    if not url or not isinstance(url, str):
        raise RepoManagerError("URL must be a non-empty string")

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise RepoManagerError(f"Only http(s) URLs are supported, got: {url}")
    if parsed.netloc.lower() != "github.com":
        raise RepoManagerError(f"Only github.com URLs are supported, got: {url}")

    # Path: /owner/repo[.git][/]
    path = parsed.path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]

    return f"https://github.com{path}"


def _parse_owner_repo(normalized_url: str) -> tuple[str, str]:
    match = GITHUB_URL_RE.match(normalized_url)
    if not match:
        raise RepoManagerError(f"Cannot parse owner/repo from URL: {normalized_url}")
    return match.group(1), match.group(2)


def _cache_path_for(normalized_url: str) -> Path:
    """
    Map a URL to a deterministic cache directory.

    We use a hash prefix to avoid collisions and keep the path filesystem-safe
    (some repo names have characters that are awkward in directory names).
    """
    cache_root = Path(settings.REPO_CACHE_DIR)
    digest = hashlib.sha1(normalized_url.encode("utf-8")).hexdigest()[:12]
    owner, name = _parse_owner_repo(normalized_url)
    # Human-readable + collision-proof: "tiangolo__fastapi__a1b2c3d4e5f6"
    dirname = f"{owner}__{name}__{digest}"
    return cache_root / dirname