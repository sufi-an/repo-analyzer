"""
Database tools — the agent's interface to persisted research state.

These tools differ from code tools in two ways:
  1. They are session-scoped: every call receives a ResearchSession so the
     tool knows which run is acting and which repo to scope reads to.
  2. They make the agent's DB usage *meaningful* — get_previous_findings
     lets a new session build on prior research instead of starting from
     scratch, which is the architectural payoff of the schema design.
"""
from __future__ import annotations

import logging
from django.conf import settings
from django.db import transaction

from research.models import Finding, ResearchSession

logger = logging.getLogger(__name__)

# Configurable limits — same pattern as code tools (settings → env vars).
# Defaults are set in settings.py; see .env.example.
MAX_FINDINGS_RETURNED = settings.DB_MAX_FINDINGS_RETURNED
MAX_PAST_SESSIONS_RETURNED = settings.DB_MAX_PAST_SESSIONS_RETURNED
MAX_NOTE_LENGTH = settings.DB_MAX_NOTE_LENGTH


# =========================================================================== #
# save_finding
# =========================================================================== #

def save_finding(
    session: ResearchSession,
    file_path: str,
    note: str,
    line_start: int | None = None,
    line_end: int | None = None,
) -> str:
    """
    Persist a finding the agent considers worth recording.

    A finding is *semantic knowledge* — a note about a specific code location
    that future sessions on this repo can reuse. Distinct from the raw tool
    trace (ToolCall), which is mechanical.

    The agent should call this when it discovers something concrete:
        - "Retry logic with exponential backoff lives in celery/app/task.py:480"
        - "Dependency injection is resolved by Dependant.solve() in fastapi/dependencies/utils.py"

    The agent should NOT call this for:
        - Listing tool outputs ("I read main.py and found imports")
        - Hypotheses not yet verified
        - The final answer (that goes in finish())
    """
    # --- Validate inputs --------------------------------------------------
    if not file_path or not isinstance(file_path, str):
        return "Error: file_path must be a non-empty string"
    if not note or not isinstance(note, str):
        return "Error: note must be a non-empty string"

    note = note.strip()
    if len(note) > MAX_NOTE_LENGTH:
        return (
            f"Error: note exceeds {MAX_NOTE_LENGTH} characters "
            f"({len(note)} provided). Keep findings concise."
        )

    # Normalize line range
    if line_start is not None:
        if not isinstance(line_start, int) or line_start < 1:
            return "Error: line_start must be a positive integer"
    if line_end is not None:
        if not isinstance(line_end, int) or line_end < 1:
            return "Error: line_end must be a positive integer"
        if line_start is not None and line_end < line_start:
            return "Error: line_end must be >= line_start"

    # --- Persist ----------------------------------------------------------
    # Denormalized repository FK comes from the session — never from LLM input.
    # This enforces consistency: a finding's repository ALWAYS matches its
    # session's repository, regardless of what the LLM tries to claim.
    try:
        with transaction.atomic():
            finding = Finding.objects.create(
                session=session,
                repository=session.repository,
                file_path=file_path.strip(),
                line_start=line_start,
                line_end=line_end,
                note=note,
            )
    except Exception as e:
        logger.exception("Failed to save finding")
        return f"Error: could not save finding: {e}"

    loc = file_path
    if line_start:
        loc += f":{line_start}"
        if line_end and line_end != line_start:
            loc += f"-{line_end}"
    return f"Finding #{finding.id} saved: {loc}"


# =========================================================================== #
# get_previous_findings
# =========================================================================== #

def get_previous_findings(session: ResearchSession, limit: int | None = None) -> str:
    """
    Return findings recorded in *prior* sessions on the same repository.

    This is the read-side of the cross-session knowledge loop. When a new
    session starts, it can see what previous sessions discovered — turning
    repeated questions on the same repo into incremental refinement instead
    of full re-exploration.

    Note: deliberately excludes the current session's own findings. Those
    are already in the agent's working context; surfacing them again is noise.
    """
    if limit is None:
        limit = MAX_FINDINGS_RETURNED
    limit = max(1, min(limit, MAX_FINDINGS_RETURNED))

    # Use the denormalized repository FK on Finding — direct filter, no join.
    # This is exactly why the schema was modeled this way (see DECISIONS.md).
    findings = (
        Finding.objects
        .filter(repository=session.repository)
        .exclude(session=session)
        .select_related("session")
        .order_by("-created_at")[:limit]
    )

    if not findings:
        return (
            f"No prior findings on {session.repository.name}. "
            f"This appears to be the first or only research session on this repo."
        )

    lines = [
        f"Prior findings on {session.repository.name} "
        f"({len(findings)} most recent, across {len({f.session_id for f in findings})} session(s)):",
        "",
    ]
    for f in findings:
        loc = f.file_path
        if f.line_start:
            loc += f":{f.line_start}"
            if f.line_end and f.line_end != f.line_start:
                loc += f"-{f.line_end}"
        # Truncate note in listing — agent can always re-read full finding
        # if needed (though we don't expose that as a tool; the note here is
        # the only view).
        note_preview = f.note if len(f.note) <= 300 else f.note[:300] + "…"
        lines.append(f"[Finding #{f.id}] {loc}")
        lines.append(f"  Session: \"{f.session.question[:80]}\"")
        lines.append(f"  Note: {note_preview}")
        lines.append("")

    return "\n".join(lines).rstrip()


# =========================================================================== #
# list_past_sessions
# =========================================================================== #

def list_past_sessions(session: ResearchSession, limit: int | None = None) -> str:
    """
    Return summaries of completed prior sessions on the same repository.

    Useful for the agent to see "has this question been asked before, or
    something close to it?" The agent decides whether to lean on the prior
    answer or do its own exploration.
    """
    if limit is None:
        limit = MAX_PAST_SESSIONS_RETURNED
    limit = max(1, min(limit, MAX_PAST_SESSIONS_RETURNED))

    past = (
        ResearchSession.objects
        .filter(
            repository=session.repository,
            status=ResearchSession.Status.COMPLETED,
        )
        .exclude(id=session.id)
        .order_by("-started_at")[:limit]
    )

    if not past:
        return f"No prior completed sessions on {session.repository.name}."

    lines = [f"Past sessions on {session.repository.name} ({len(past)} shown):", ""]
    for s in past:
        answer_preview = (
            s.final_answer[:400] + "…" if len(s.final_answer) > 400 else s.final_answer
        )
        lines.append(f"[Session #{s.id}] {s.started_at:%Y-%m-%d %H:%M}")
        lines.append(f"  Question: {s.question}")
        lines.append(f"  Answer:   {answer_preview}")
        lines.append("")

    return "\n".join(lines).rstrip()


# =========================================================================== #
# finish
# =========================================================================== #

def finish(session: ResearchSession, answer: str) -> str:
    """
    Signal that the agent has completed its research and provide the final answer.

    The agent loop watches for this tool call and terminates after handling it.
    The answer is persisted to ResearchSession.final_answer here; the loop
    handles the session.status transition and completed_at timestamp.

    Returning a string from this tool is mostly for symmetry with other tools
    and to provide an explicit acknowledgment in the trace.
    """
    if not answer or not isinstance(answer, str):
        return "Error: answer must be a non-empty string"

    answer = answer.strip()
    if len(answer) < 20:
        # Soft validation — the agent shouldn't be terminating with one-liners.
        # Returning an error rather than accepting it nudges the agent to expand.
        return (
            "Error: answer is too short to be useful (< 20 chars). "
            "Provide a complete answer with references to specific files and lines."
        )
    
    # Soft check: terminating without any findings AND without enough exploration
    # likely means hallucinated answer
    findings_count = session.findings.count()
    tool_call_count = session.tool_calls.count()

    if findings_count == 0 and tool_call_count < 3:
        return (
            "Error: finish called too early. You have only made "
            f"{tool_call_count} tool call(s) and recorded 0 findings. "
            "Explore the repository further — use list_files, search_code, "
            "or get_file_outline to verify your answer before finishing."
        )
    # Persist the answer here. The agent loop will transition status to
    # COMPLETED and set completed_at after seeing this tool was called.
    session.final_answer = answer
    session.save(update_fields=["final_answer"])

    return f"Final answer recorded ({len(answer)} chars). Session will close."