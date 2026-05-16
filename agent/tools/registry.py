"""
Tool registry: declares all agent tools (schemas + dispatch).

The registry is the single source of truth for what tools exist, what
arguments they accept, and how to invoke them. Both the LLM client (which
needs schemas) and the agent loop (which needs dispatch) read from here.

Keeping schemas next to dispatch ensures they can't drift apart.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from research.models import Repository, ResearchSession

from agent.tools import code as code_tools
from agent.tools import database as db_tools

logger = logging.getLogger(__name__)


# =========================================================================== #
# Tool declarations
# =========================================================================== #

@dataclass(frozen=True)
class ToolSpec:
    """A tool's name, JSON schema, and Python implementation."""
    name: str
    description: str
    parameters: dict       # JSON Schema for the params object
    handler: Callable      # The function to call; signature varies per tool
    injects_repository: bool = False
    injects_session: bool = False


# --- Code tools -------------------------------------------------------------

LIST_FILES = ToolSpec(
    name="list_files",
    description=(
        "List files and directories at a path within the repository. "
        "Use this FIRST to understand the project structure. "
        "Depth 1 shows immediate children; depth 2-3 shows nested levels (use sparingly)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path inside the repo. Use '.' for the repo root.",
            },
            "depth": {
                "type": "integer",
                "description": "How many levels deep to list (1-3). Default 1.",
            },
        },
        "required": ["path"],
    },
    handler=code_tools.list_files,
    injects_repository=True,
)

READ_FILE = ToolSpec(
    name="read_file",
    description=(
        "Read a file's contents with line numbers. "
        "For large files, ALWAYS specify start_line and end_line to read a range. "
        "Call get_file_outline first if you don't know which range to read."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file from the repo root.",
            },
            "start_line": {
                "type": "integer",
                "description": "Line number to start reading from (1-indexed). Optional.",
            },
            "end_line": {
                "type": "integer",
                "description": "Line number to stop reading at (inclusive). Optional.",
            },
        },
        "required": ["path"],
    },
    handler=code_tools.read_file,
    injects_repository=True,
)

SEARCH_CODE = ToolSpec(
    name="search_code",
    description=(
        "Search for a literal string across the repository using ripgrep. "
        "Returns matches as 'file:line:content'. "
        "Use this to find where symbols, classes, functions, or keywords are defined or used. "
        "This is usually FASTER than reading files randomly. "
        "Use file_pattern to narrow by glob (e.g. '*.py', '**/test_*.py')."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The literal string to search for (not a regex).",
            },
            "file_pattern": {
                "type": "string",
                "description": "Optional glob pattern to filter files (e.g. '*.py').",
            },
        },
        "required": ["query"],
    },
    handler=code_tools.search_code,
    injects_repository=True,
)

GET_FILE_OUTLINE = ToolSpec(
    name="get_file_outline",
    description=(
        "Return a summary of a file's structure: imports, classes, functions, with line numbers. "
        "Use this before read_file on large files to identify which sections to read. "
        "Accurate for Python files; approximate for JS/TS/Go; not supported for other languages."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file from the repo root.",
            },
        },
        "required": ["path"],
    },
    handler=code_tools.get_file_outline,
    injects_repository=True,
)


# --- Database tools ---------------------------------------------------------

SAVE_FINDING = ToolSpec(
    name="save_finding",
    description=(
        "Record a finding — a concrete discovery about a specific code location. "
        "Use this when you've VERIFIED something useful: a function's location, a pattern's implementation, "
        "the answer to part of the user's question. "
        "Findings persist across sessions and help future research on this repo. "
        "DO NOT use for hypotheses, generic observations, or the final answer (use finish for that)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Relative path to the file where the finding applies.",
            },
            "note": {
                "type": "string",
                "description": "Concise description of what you found (1-3 sentences).",
            },
            "line_start": {
                "type": "integer",
                "description": "First relevant line number. Optional but strongly preferred.",
            },
            "line_end": {
                "type": "integer",
                "description": "Last relevant line number. Optional.",
            },
        },
        "required": ["file_path", "note"],
    },
    handler=db_tools.save_finding,
    injects_session=True,
)

GET_PREVIOUS_FINDINGS = ToolSpec(
    name="get_previous_findings",
    description=(
        "Retrieve findings from PRIOR sessions on this repository. "
        "Call this EARLY in your research — prior findings may already answer part of the question "
        "and save you from re-exploring code others have already mapped. "
        "Does not return findings from your current session."
    ),
    parameters={
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of findings to return. Optional.",
            },
        },
    },
    handler=db_tools.get_previous_findings,
    injects_session=True,
)

LIST_PAST_SESSIONS = ToolSpec(
    name="list_past_sessions",
    description=(
        "List completed research sessions on this repository with their questions and answers. "
        "Useful for checking if your question (or a similar one) has been answered before."
    ),
    parameters={
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of past sessions to return. Optional.",
            },
        },
    },
    handler=db_tools.list_past_sessions,
    injects_session=True,
)

FINISH = ToolSpec(
    name="finish",
    description=(
        "Call this when you have a complete answer to the user's question. "
        "Your answer should: "
        "(1) directly address the question, "
        "(2) cite specific files with line numbers, "
        "(3) explain the mechanism, not just the location. "
        "PREREQUISITE: you should have saved 3-5 findings via save_finding "
        "before calling this. If you have fewer findings than file:line "
        "references in your answer, you have not verified enough — go explore more. "
        "After calling finish, the session ends."
    ),
    parameters={
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The complete final answer, with file/line references inline.",
            },
        },
        "required": ["answer"],
    },
    handler=db_tools.finish,
    injects_session=True,
)


# --- Registry ---------------------------------------------------------------

ALL_TOOLS: list[ToolSpec] = [
    LIST_FILES,
    READ_FILE,
    SEARCH_CODE,
    GET_FILE_OUTLINE,
    GET_PREVIOUS_FINDINGS,   # listed before save_finding so it appears
    LIST_PAST_SESSIONS,      # earlier in the schema — small nudge to call
    SAVE_FINDING,            # the read-side tools first
    FINISH,
]

TOOLS_BY_NAME: dict[str, ToolSpec] = {t.name: t for t in ALL_TOOLS}

FINISH_TOOL_NAME = FINISH.name


# =========================================================================== #
# Dispatch
# =========================================================================== #

@dataclass
class ToolResult:
    """Outcome of a tool call, ready to be persisted and fed back to the LLM."""
    tool_name: str
    output: str
    is_error: bool


def dispatch_tool(
    tool_name: str,
    tool_args: dict[str, Any],
    *,
    repository: Repository,
    session: ResearchSession,
) -> ToolResult:
    """
    Invoke a tool by name with LLM-supplied arguments.

    The agent loop calls this. It injects `repository` and `session` based on
    each tool's `injects_*` flags — the LLM never sees these parameters in
    its schema, so it cannot manipulate which repo or session a call targets.

    Errors are returned as ToolResult(is_error=True), never raised. The agent
    sees the error message in its trace and adapts.
    """
    spec = TOOLS_BY_NAME.get(tool_name)
    if spec is None:
        return ToolResult(
            tool_name=tool_name,
            output=f"Error: unknown tool '{tool_name}'. Valid tools: {', '.join(TOOLS_BY_NAME)}",
            is_error=True,
        )

    # Defensive copy — never mutate LLM-provided dict.
    kwargs = dict(tool_args or {})
    for k, v in list(kwargs.items()):
        if isinstance(v, float) and v.is_integer():
            kwargs[k] = int(v)
    # Strip any attempt by the LLM to inject context params.
    # (Belt and braces — they're not in the schema, but if a malformed
    # response includes them, ignore.)
    kwargs.pop("repository", None)
    kwargs.pop("session", None)

    # Inject context.
    if spec.injects_repository:
        kwargs["repository"] = repository
    if spec.injects_session:
        kwargs["session"] = session

    try:
        output = spec.handler(**kwargs)
    except TypeError as e:
        # Wrong arguments from the LLM (e.g. missing 'path').
        return ToolResult(
            tool_name=tool_name,
            output=f"Error: invalid arguments for {tool_name}: {e}",
            is_error=True,
        )
    except Exception as e:
        logger.exception("Tool %s raised", tool_name)
        return ToolResult(
            tool_name=tool_name,
            output=f"Error: tool {tool_name} failed: {e}",
            is_error=True,
        )

    # Tools return strings; "Error:"-prefixed strings count as errors but
    # don't raise. We detect them so the trace can flag them, but the LLM
    # still sees the same string.
    is_error = isinstance(output, str) and output.lstrip().startswith("Error:")
    output_str = output if isinstance(output, str) else str(output)

    return ToolResult(tool_name=tool_name, output=output_str, is_error=is_error)