"""Tests for repo manager — focuses on URL handling and path safety."""
import pytest
from pathlib import Path

from agent.repo_manager import _normalize_url, safe_join, RepoManagerError


class TestNormalizeURL:
    def test_strips_trailing_slash(self):
        assert _normalize_url("https://github.com/foo/bar/") == "https://github.com/foo/bar"

    def test_strips_dot_git(self):
        assert _normalize_url("https://github.com/foo/bar.git") == "https://github.com/foo/bar"

    def test_lowercases_host(self):
        assert _normalize_url("https://GITHUB.com/foo/bar") == "https://github.com/foo/bar"

    def test_rejects_non_github(self):
        with pytest.raises(RepoManagerError):
            _normalize_url("https://gitlab.com/foo/bar")

    def test_rejects_ssh(self):
        with pytest.raises(RepoManagerError):
            _normalize_url("git@github.com:foo/bar.git")


class TestSafeJoin:
    def test_simple_path(self, tmp_path):
        (tmp_path / "src").mkdir()
        result = safe_join(tmp_path, "src")
        assert result == (tmp_path / "src").resolve()

    def test_rejects_parent_escape(self, tmp_path):
        with pytest.raises(RepoManagerError):
            safe_join(tmp_path, "../etc/passwd")

    def test_rejects_absolute_escape(self, tmp_path):
        # "/etc/passwd" with leading slash stripped becomes "etc/passwd"
        # which stays inside tmp_path. The traversal protection is against
        # `..`, not against arbitrary absolute paths (those become relative).
        result = safe_join(tmp_path, "/etc/passwd")
        assert result.is_relative_to(tmp_path.resolve())

    def test_dot_path_returns_root(self, tmp_path):
        assert safe_join(tmp_path, ".") == tmp_path.resolve()