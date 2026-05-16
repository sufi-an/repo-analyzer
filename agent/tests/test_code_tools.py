# tests/test_code_tools.py
"""Tests for code exploration tools — uses a tiny fixture repo on disk."""
import pytest
from pathlib import Path
from unittest.mock import Mock

from agent.tools.code import (
    list_files, read_file, search_code, get_file_outline,
)


@pytest.fixture
def fake_repo(tmp_path):
    """Build a tiny fake repository directory."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text(
        "import os\n"
        "from pathlib import Path\n\n"
        "class App:\n"
        "    def run(self):\n"
        "        return 42\n\n"
        "def helper(x, y):\n"
        "    return x + y\n"
    )
    (tmp_path / "README.md").write_text("# Test Repo\n")
    (tmp_path / ".git").mkdir()  # should be skipped by SKIP_DIRS
    (tmp_path / ".git" / "config").write_text("dummy")

    repo = Mock()
    repo.local_path = str(tmp_path)
    return repo


class TestListFiles:
    def test_lists_root(self, fake_repo):
        out = list_files(fake_repo, ".")
        assert "src/" in out
        assert "README.md" in out
        assert ".git" not in out  # skipped

    def test_rejects_traversal(self, fake_repo):
        out = list_files(fake_repo, "../../etc")
        assert out.startswith("Error:")

    def test_rejects_file_path(self, fake_repo):
        out = list_files(fake_repo, "README.md")
        assert "is a file" in out


class TestReadFile:
    def test_reads_with_line_numbers(self, fake_repo):
        out = read_file(fake_repo, "src/main.py")
        assert "1  import os" in out
        assert "class App:" in out

    def test_line_range(self, fake_repo):
        out = read_file(fake_repo, "src/main.py", start_line=4, end_line=6)
        assert "class App:" in out
        assert "import os" not in out

    def test_missing_file(self, fake_repo):
        out = read_file(fake_repo, "nope.py")
        assert out.startswith("Error:")


class TestSearchCode:
    def test_finds_class(self, fake_repo):
        out = search_code(fake_repo, "class App")
        assert "src/main.py" in out
        assert "class App:" in out

    def test_no_matches(self, fake_repo):
        out = search_code(fake_repo, "nonexistent_symbol_xyz")
        assert "No matches" in out

    def test_file_pattern(self, fake_repo):
        out = search_code(fake_repo, "App", file_pattern="*.md")
        assert "No matches" in out  # only in .py


class TestGetFileOutline:
    def test_python_outline(self, fake_repo):
        out = get_file_outline(fake_repo, "src/main.py")
        assert "class App" in out
        assert "def run" in out
        assert "def helper(x, y)" in out
        assert "import os" in out

    def test_unsupported_extension(self, fake_repo):
        out = get_file_outline(fake_repo, "README.md")
        assert "not supported" in out