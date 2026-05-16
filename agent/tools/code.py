"""
Code exploration tools — the agent's read-only window into a cloned repo.

Every tool:
  - Accepts a Repository instance + simple primitive args
  - Returns a string (success or "Error: ..." prefix)
  - Caps output size and signals truncation explicitly
  - Routes path inputs through safe_join() to prevent traversal
"""
from __future__ import annotations

import ast
import logging
import re
import subprocess
from pathlib import Path
from django.conf import settings
from research.models import Repository
from agent.repo_manager import safe_join, RepoManagerError

logger = logging.getLogger(__name__)

# --- Output bounds ----------------------------------------------------------
# These numbers are deliberate trade-offs between context-window efficiency
# and giving the agent enough to work with. Tuned for Gemini 2.0 Flash's
# 1M-token context but kept tight to control cost and reasoning quality.

MAX_FILE_BYTES = settings.TOOL_MAX_FILE_BYTES
MAX_READ_LINES = settings.TOOL_MAX_READ_LINES
MAX_SEARCH_RESULTS = settings.TOOL_MAX_SEARCH_RESULTS
MAX_LIST_ENTRIES = settings.TOOL_MAX_LIST_ENTRIES
MAX_OUTLINE_BYTES = settings.TOOL_MAX_OUTLINE_BYTES
RIPGREP_TIMEOUT = settings.TOOL_RIPGREP_TIMEOUT

# Directories we skip in list_files — noise that wastes context
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv", "env",
    ".tox", ".pytest_cache", ".mypy_cache", "dist", "build", ".next",
    "target", ".idea", ".vscode", "coverage", ".coverage",
}


# =========================================================================== #
# list_files
# =========================================================================== #

def list_files(repository: Repository, path: str = ".", depth: int = 1) -> str:
    """
    List files and directories at the given path within the repo.

    Args:
        repository: the Repository whose local_path we read from
        path:       relative path inside the repo; "." for repo root
        depth:      1 = direct children only, 2 = one level deeper. Capped at 3.

    Returns formatted listing with directories first, then files.
    """
    try:
        root = Path(repository.local_path)
        target = safe_join(root, path)
    except RepoManagerError as e:
        return f"Error: {e}"

    if not target.exists():
        return f"Error: path '{path}' does not exist"
    if not target.is_dir():
        return f"Error: '{path}' is a file, not a directory. Use read_file instead."

    depth = max(1, min(depth, 3))  # clamp to sensible range
    entries: list[str] = []
    truncated = False

    for entry_path in _walk_limited(target, depth, MAX_LIST_ENTRIES):
        if entry_path is None:
            truncated = True
            break

        rel = entry_path.relative_to(target).as_posix()
        if entry_path.is_dir():
            entries.append(f"{rel}/")
        else:
            size = _safe_file_size(entry_path)
            entries.append(f"{rel}  ({_human_bytes(size)})")

    if not entries:
        return f"(empty directory: {path})"

    header = f"Listing: {path} (depth={depth})"
    body = "\n".join(entries)
    footer = (
        f"\n... [truncated at {MAX_LIST_ENTRIES} entries; "
        f"use a deeper path to narrow down]" if truncated else ""
    )
    return f"{header}\n{body}{footer}"


def _walk_limited(root: Path, depth: int, limit: int):
    """Yield Path objects up to depth, skipping SKIP_DIRS. Yields None when limit hit."""
    count = 0
    # We do a manual BFS so we can enforce depth & skip dirs cleanly.
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        current, current_depth = queue.pop(0)
        try:
            children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except (PermissionError, OSError):
            continue
        for child in children:
            if child.name in SKIP_DIRS or child.name.startswith("."):
                # Hide dotfiles by default — they're rarely what the agent wants
                # and would blow context (e.g. .github/workflows is dense)
                if child.name not in (".github",):  # one exception that's often useful
                    continue
            if count >= limit:
                yield None
                return
            yield child
            count += 1
            if child.is_dir() and current_depth + 1 < depth:
                queue.append((child, current_depth + 1))


# =========================================================================== #
# read_file
# =========================================================================== #

def read_file(
    repository: Repository,
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """
    Read a file's contents, optionally narrowed to a line range.

    Output is line-numbered to help the agent reference code precisely
    in findings and the final answer.
    """
    try:
        root = Path(repository.local_path)
        target = safe_join(root, path)
    except RepoManagerError as e:
        return f"Error: {e}"

    if not target.exists():
        return f"Error: file '{path}' does not exist"
    if target.is_dir():
        return f"Error: '{path}' is a directory. Use list_files instead."

    size = _safe_file_size(target)
    if size > MAX_FILE_BYTES and start_line is None:
        return (
            f"Error: file is {_human_bytes(size)} (over {_human_bytes(MAX_FILE_BYTES)}). "
            f"Use start_line and end_line to read a specific range, "
            f"or call get_file_outline first."
        )

    try:
        with target.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError as e:
        return f"Error: could not read file: {e}"

    total = len(lines)
    s = max(1, start_line or 1)
    e = end_line or total
    e = min(e, total)

    if s > total:
        return f"Error: start_line {s} is beyond file length ({total} lines)"

    # Enforce read cap
    if e - s + 1 > MAX_READ_LINES:
        e = s + MAX_READ_LINES - 1
        truncation_note = (
            f"\n... [truncated at line {e}; "
            f"file has {total} lines, call again with start_line={e+1} for more]"
        )
    else:
        truncation_note = ""

    width = len(str(e))
    numbered = [
        f"{i:>{width}}  {lines[i-1].rstrip()}"
        for i in range(s, e + 1)
    ]

    header = f"File: {path} (lines {s}-{e} of {total})"
    return f"{header}\n" + "\n".join(numbered) + truncation_note


# =========================================================================== #
# search_code
# =========================================================================== #

def search_code(
    repository: Repository,
    query: str,
    file_pattern: str | None = None,
) -> str:
    """
    Search for a string or regex across the repo using ripgrep.

    Args:
        query:        the search term (treated as fixed string by default).
        file_pattern: optional glob like "*.py" or "**/test_*.py".

    Returns one match per line in `path:line:content` format.
    """
    if not query or not query.strip():
        return "Error: query must be non-empty"

    root = Path(repository.local_path)
    if not root.is_dir():
        return f"Error: repository path {root} not found on disk"

    # Build ripgrep command. -F = fixed string (safer default — many useful
    # queries like "def __init__" contain regex metacharacters).
    cmd = [
        "rg",
        "--fixed-strings",
        "--line-number",
        "--no-heading",
        "--with-filename",
        "--max-count", "5",         # max matches per file — keeps output diverse
        "--max-columns", "200",     # truncate very long matching lines
        "--max-filesize", "1M",     # skip giant files (lockfiles, minified js)
        "--color", "never",
    ]
    for skip in SKIP_DIRS:
        cmd.extend(["--glob", f"!{skip}"])

    if file_pattern:
        cmd.extend(["--glob", file_pattern])

    cmd.extend(["--", query, str(root)])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=RIPGREP_TIMEOUT,
            check=False,
        )
    except FileNotFoundError:
        return "Error: ripgrep ('rg') is not installed in the container"
    except subprocess.TimeoutExpired:
        return f"Error: search for '{query}' timed out after 15s"

    # ripgrep exit codes: 0 = matches found, 1 = no matches, 2 = error
    if result.returncode == 1:
        return f"No matches found for '{query}'" + (f" in {file_pattern}" if file_pattern else "")
    if result.returncode == 2:
        return f"Error: ripgrep failed: {result.stderr.strip()}"

    lines = result.stdout.strip().split("\n")
    truncated = False
    if len(lines) > MAX_SEARCH_RESULTS:
        lines = lines[:MAX_SEARCH_RESULTS]
        truncated = True

    # ripgrep output: "/abs/path/to/file.py:42:matching content"
    # We want it relative to the repo root.
    abs_root = str(root) + "/"
    formatted = [line.replace(abs_root, "", 1) for line in lines]

    header = f"Search '{query}'" + (f" in {file_pattern}" if file_pattern else "") + f" — {len(formatted)} match(es):"
    footer = (
        f"\n... [truncated at {MAX_SEARCH_RESULTS}; narrow with file_pattern]"
        if truncated else ""
    )
    return f"{header}\n" + "\n".join(formatted) + footer


# =========================================================================== #
# get_file_outline
# =========================================================================== #

def get_file_outline(repository: Repository, path: str) -> str:
    """
    Return high-level structure of a file: imports, classes, functions.

    For Python: AST-based, accurate.
    For other languages: regex-based heuristics — best-effort.

    This lets the agent skim a large file without reading every line,
    then drill in with `read_file` on the ranges that matter.
    """
    try:
        root = Path(repository.local_path)
        target = safe_join(root, path)
    except RepoManagerError as e:
        return f"Error: {e}"

    if not target.exists():
        return f"Error: file '{path}' does not exist"
    if target.is_dir():
        return f"Error: '{path}' is a directory"

    size = _safe_file_size(target)
    if size > MAX_OUTLINE_BYTES:
        return f"Error: file is {_human_bytes(size)}; too large to outline"

    try:
        source = target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return f"Error: could not read file: {e}"

    suffix = target.suffix.lower()
    if suffix == ".py":
        return _outline_python(source, path)
    elif suffix in (".js", ".jsx", ".ts", ".tsx"):
        return _outline_js_ts(source, path)
    elif suffix in (".go",):
        return _outline_go(source, path)
    else:
        return (
            f"Outline not supported for {suffix} files. "
            f"Use read_file or search_code instead."
        )


def _outline_python(source: str, path: str) -> str:
    """AST-based outline for Python files."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return f"Error: could not parse Python file: {e}"

    lines: list[str] = [f"Outline: {path}", ""]

    # Imports first — they tell the agent what this file depends on
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(f"  import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = ", ".join(
                alias.name + (f" as {alias.asname}" if alias.asname else "")
                for alias in node.names
            )
            imports.append(f"  from {module} import {names} (L{node.lineno})")

    if imports:
        lines.append("Imports:")
        lines.extend(imports[:20])  # cap imports too
        if len(imports) > 20:
            lines.append(f"  ... [{len(imports) - 20} more imports]")
        lines.append("")

    # Top-level classes and functions
    lines.append("Definitions:")
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(_ast_name(b) for b in node.bases) if node.bases else ""
            sig = f"class {node.name}" + (f"({bases})" if bases else "")
            lines.append(f"  L{node.lineno}: {sig}")
            # Include methods
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    lines.append(f"    L{child.lineno}: {prefix} {child.name}({_format_args(child.args)})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            lines.append(f"  L{node.lineno}: {prefix} {node.name}({_format_args(node.args)})")

    result = "\n".join(lines)

    # If the outline is huge, compress: drop method args, just show names + line numbers
    if len(result) > 4000:
        # Rebuild with compact format
        compact_lines = [f"Outline: {path} (compact mode — large file)", ""]
        if imports:
            compact_lines.append(f"Imports: {len(imports)} total (call read_file on line 1+ to see)")
            compact_lines.append("")
        compact_lines.append("Definitions:")
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                compact_lines.append(f"  L{node.lineno}: class {node.name}")
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        compact_lines.append(f"    L{child.lineno}: {child.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                compact_lines.append(f"  L{node.lineno}: {node.name}()")
        return "\n".join(compact_lines)

    return result


def _ast_name(node: ast.AST) -> str:
    """Best-effort string for a base class expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_ast_name(node.value)}.{node.attr}"
    return "?"


def _format_args(args: ast.arguments) -> str:
    """Return a concise representation of function arguments."""
    parts = [a.arg for a in args.args]
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _outline_js_ts(source: str, path: str) -> str:
    """Regex-based outline for JS/TS — best-effort."""
    lines = [f"Outline: {path} (regex-based, may be imprecise)", ""]

    # Imports
    imports = re.findall(r"^(?:import|export)\s+.+?;?$", source, re.MULTILINE)
    if imports:
        lines.append("Imports/Exports:")
        for imp in imports[:20]:
            lines.append(f"  {imp.strip()}")
        if len(imports) > 20:
            lines.append(f"  ... [{len(imports) - 20} more]")
        lines.append("")

    # Definitions: function, class, const x =, export default
    patterns = [
        (r"^(export\s+)?(async\s+)?function\s+(\w+)\s*\([^)]*\)", "function"),
        (r"^(export\s+)?class\s+(\w+)(?:\s+extends\s+\w+)?", "class"),
        (r"^(export\s+)?const\s+(\w+)\s*=\s*(?:async\s+)?\(", "const fn"),
    ]
    defs: list[tuple[int, str]] = []
    for i, line in enumerate(source.split("\n"), start=1):
        for pattern, kind in patterns:
            if re.match(pattern, line.strip()):
                defs.append((i, f"{kind}: {line.strip()[:100]}"))
                break

    if defs:
        lines.append("Definitions:")
        for lineno, sig in defs[:50]:
            lines.append(f"  L{lineno}: {sig}")

    return "\n".join(lines)


def _outline_go(source: str, path: str) -> str:
    """Regex-based outline for Go."""
    lines = [f"Outline: {path} (regex-based)", ""]
    defs = []
    for i, line in enumerate(source.split("\n"), start=1):
        stripped = line.strip()
        if re.match(r"^(func|type)\s+", stripped):
            defs.append(f"  L{i}: {stripped[:120]}")
    if defs:
        lines.append("Definitions:")
        lines.extend(defs[:50])
    return "\n".join(lines)


# =========================================================================== #
# Helpers
# =========================================================================== #

def _safe_file_size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"