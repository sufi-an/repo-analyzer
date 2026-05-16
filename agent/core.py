"""
Agent loop — orchestrates the LLM ↔ tools conversation for one research session.

Responsibilities:
  - Build initial context (system prompt + question + any prior findings)
  - Drive a bounded LLM-tool conversation
  - Persist every tool call (ToolCall) and finding (Finding)
  - Detect termination: finish() called, step cap, duplicate loop, timeout
  - Update ResearchSession to its final state (completed/failed)

What's deliberately NOT here:
  - LLM specifics (lives in agent/llm/)
  - Tool implementations (lives in agent/tools/)
  - Persistence schema (lives in research/models.py)
  - Repo cloning (lives in agent/repo_manager.py)

The loop only knows about the LLMClient protocol and the tool registry.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from django.conf import settings
from django.utils import timezone

from agent.llm import LLMClient, Message, get_llm_client
from agent.tools.database import finish as finish_handler
from agent.tools.database import get_previous_findings
from agent.tools.registry import (
    ALL_TOOLS,
    FINISH_TOOL_NAME,
    dispatch_tool,
)
from research.models import ResearchSession, ToolCall

logger = logging.getLogger(__name__)


# =========================================================================== #
# System prompt
# =========================================================================== #
SYSTEM_PROMPT = """\
You are a codebase research agent. You answer technical questions about a \
specific GitHub repository by exploring its code with the tools provided.

## Tools

CODE EXPLORATION (read-only):
  - list_files(path, depth)            — see what exists at a path
  - get_file_outline(path)             — classes/functions in a file with line numbers
  - search_code(query, file_pattern)   — fast ripgrep search; usually your best first move
  - read_file(path, start_line, end_line) — read specific line ranges

DATABASE:
  - get_previous_findings()            — discoveries from EARLIER sessions on this repo
  - list_past_sessions()               — prior Q&A on this repo
  - save_finding(file_path, note, line_start, line_end) — record a verified discovery

CONTROL:
  - finish(answer)                     — provide your final answer and end the session

## How to research

**Multi-step exploration is expected.** Good answers typically require 5-15 tool \
calls. Single-step answers (one tool, then finish) almost never produce good \
results — the codebase is too large and your initial guesses too uncertain.

A typical flow:
  1. Check prior research: get_previous_findings()
  2. Get oriented: list_files('.'), then list_files on the most relevant subdir
  3. Find candidates: search_code with key terms from the question
  4. Verify with structure: get_file_outline on promising files
  5. Read the exact code: read_file with line ranges
  6. Record findings AS YOU GO via save_finding (see "Saving findings" below). \
Do this after every read_file or get_file_outline that yielded something concrete \
— not just at the end.
  7. Synthesize: call finish with the answer

Deviate from this flow when it makes sense — don't follow it mechanically.

## Saving findings — the core deliverable of your research

Findings are the primary output of your research, more important than the \
final answer itself. The final answer is what you tell the user *now*; \
findings are what persists for everyone who researches this repo *later* \
(via get_previous_findings).

**Rule: save a finding every time you verify something concrete.**

A "verification" means you have actually read code (via read_file or \
get_file_outline) that confirms a specific claim. Examples:

GOOD findings (save these):
  - "parse_args at src/click/parser.py:298-314 is the entry point; it \
calls _process_args_for_options and _process_args_for_args"
  - "_match_long_opt at src/click/parser.py:363-389 handles --foo=bar \
syntax by splitting on '=' and looking up the option"
  - "_OptionParser.__init__ at src/click/parser.py:241-264 registers \
options via add_option, which Command.make_parser calls"

BAD findings (do not save these):
  - "Parsing happens in parser.py" (too vague — no line numbers, no mechanism)
  - "I think the entry point is parse_args" (hypothesis, not verified)
  - "There are several helper functions" (no specific reference)

**Rule: save the finding BEFORE moving to the next exploration step.**

Sequence: read_file → save_finding → next exploration. Not: read_file → \
read_file → read_file → save_finding → save_finding → save_finding. \
Saving immediately keeps your findings concrete and tied to what you just saw.

**Rule: save 3-5 findings before calling finish.**

A complete answer typically references 3-5 specific code locations. Each \
of those should have a corresponding finding. If your final answer mentions \
a file:line reference, there should be a finding behind it. If you have \
fewer than 3 findings when you think you're done, you have probably not \
explored enough — go look at one more relevant location.

Calling finish with 0-2 findings is almost always wrong. The session log \
will show that your exploration was incomplete.

## What a good answer looks like

When you call finish(answer=...), the answer should:
  - Directly address the question in the first sentence
  - Explain the *mechanism*, not just the location ("retries use exponential \
backoff with jitter via the get_exponential_backoff helper" — not just "see retry.py")
  - Cite specific files and line numbers inline: `path/to/file.py:42-58`
  - Be 3-8 sentences for most questions

## Constraints

  - Maximum {max_steps} tool-calling steps total.
  - Tool outputs may be truncated — if you see "[truncated...]", narrow your next \
call (smaller line range, more specific search).
  - Do NOT repeat the same tool call with the same arguments. You already have \
the result in your context.
  - If a tool returns an "Error:", read the message and adapt — don't retry blindly.
  - Save findings as you VERIFY them, not as hypotheses.
"""
# =========================================================================== #
# Loop config + result types
# =========================================================================== #

@dataclass
class AgentRunResult:
    """Outcome of a single agent.run() invocation."""
    status: str            # ResearchSession.Status value
    final_answer: str = ""
    step_count: int = 0
    tool_call_count: int = 0
    tokens_input: int = 0
    tokens_output: int = 0
    error_message: str = ""


class AgentTerminated(Exception):
    """Internal control flow signal — agent called finish or hit a hard stop."""
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# =========================================================================== #
# AgentRunner
# =========================================================================== #

class AgentRunner:
    """
    Drives one ResearchSession from start to final answer.

    Construction is cheap (no API calls). The actual work happens in run().
    """

    def __init__(
        self,
        session: ResearchSession,
        llm_client: Optional[LLMClient] = None,
        max_steps: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
    ):
        self.session = session
        self.repository = session.repository
        self.llm = llm_client or get_llm_client()
        self.max_steps = max_steps or settings.AGENT_MAX_STEPS
        self.timeout_seconds = timeout_seconds or settings.AGENT_TIMEOUT_SECONDS

        # Schemas in the shape the LLM client expects
        self.tool_schemas = [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in ALL_TOOLS
        ]

        # Per-run state
        self._messages: list[Message] = []
        self._step = 0
        self._tool_call_count = 0
        self._tokens_in = 0
        self._tokens_out = 0
        self._start_time = 0.0
        # For duplicate-call detection: maps (tool_name, args_json) → count
        self._call_signatures: dict[tuple[str, str], int] = {}

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def run(self) -> AgentRunResult:
        """Execute the agent loop and return the outcome."""
        self._start_time = time.monotonic()
        self.session.status = ResearchSession.Status.RUNNING
        self.session.save(update_fields=["status"])

        try:
            self._build_initial_messages()
            self._run_loop()
            self._finalize_success()

        except AgentTerminated as e:
            # Clean termination — finish was called or step cap forced an answer
            self._finalize_success(termination_note=e.reason)

        except Exception as e:
            logger.exception("Agent run failed for session %s", self.session.id)
            self._finalize_failure(str(e))

        return AgentRunResult(
            status=self.session.status,
            final_answer=self.session.final_answer,
            step_count=self._step,
            tool_call_count=self._tool_call_count,
            tokens_input=self._tokens_in,
            tokens_output=self._tokens_out,
            error_message=self.session.error_message,
        )

    # ------------------------------------------------------------------ #
    # Initial context
    # ------------------------------------------------------------------ #

    def _build_initial_messages(self) -> None:
        """Construct the opening system + user messages."""
        system = SYSTEM_PROMPT.format(max_steps=self.max_steps)

        # User message: question + repo context
        repo_context = (
            f"Repository: {self.repository.name}\n"
            f"URL: {self.repository.url}\n"
            f"Branch: {self.repository.default_branch or 'default'} "
            f"(commit {self.repository.commit_sha[:8] if self.repository.commit_sha else 'unknown'})\n\n"
            f"Question: {self.session.question}"
        )

        # Surface a small summary of prior findings up front to reduce
        # the chance the agent forgets to call get_previous_findings.
        # This is BOTH presented in the user message AND available as a tool
        # call. Redundant on purpose — small models often miss the tool.
        prior_summary = self._maybe_prior_findings_summary()
        if prior_summary:
            repo_context += f"\n\n{prior_summary}"

        self._messages = [
            Message(role="system", content=system),
            Message(role="user", content=repo_context),
        ]

    def _maybe_prior_findings_summary(self) -> str:
        """Return a short summary of prior findings, or '' if none."""
        try:
            text = get_previous_findings(self.session, limit=5)
        except Exception:
            return ""
        if text.startswith("No prior findings"):
            return ""
        # Slim header so the agent knows this is context, not the question.
        return (
            "--- Prior research context (top 5 findings from earlier sessions) ---\n"
            f"{text}\n"
            "--- (call get_previous_findings for more / older findings) ---"
        )

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #

    def _run_loop(self) -> None:
        """Iterate LLM ↔ tools until termination."""
        while self._step < self.max_steps:
            self._check_timeout()
            self._step += 1

            response = self.llm.chat(self._messages, self.tool_schemas)
            if response is None:
                raise RuntimeError(
                    f"LLM client returned None on step {self._step}. "
                    f"This indicates a bug in agent/llm/gemini.py — chat() must always "
                    f"return an LLMResponse."
                )
            self._tokens_in += response.tokens_input
            self._tokens_out += response.tokens_output

            # Case 1: model emitted tool calls
            if response.tool_calls:
                # Record the assistant turn (model's request to use tools)
                self._messages.append(Message(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                ))

                # Execute each tool call
                for call in response.tool_calls:
                    self._execute_and_record(call)
                continue

            # Case 2: model produced text and no tool call.
            # This is either:
            #   - a premature answer attempt (model gave up on tools)
            #   - end of an unconstrained turn we'd like to recover from
            # We try once to nudge it back to using finish(); if it still
            # refuses, we accept the text as the answer.
            if response.text:
                self._handle_text_only_response(response.text)
                continue

            # Case 3: nothing — model returned empty. Stop with what we have.
            logger.warning(
            "Empty LLM response on step %d (no text, no tool calls)", self._step
            )
            raise RuntimeError(
                f"LLM returned empty response on step {self._step} "
                f"(no text, no tool calls). Aborting session."
            )

        # If we exit the loop normally, we hit the step cap without finish.
        self._force_final_answer("Maximum steps reached without explicit completion.")

    # ------------------------------------------------------------------ #
    # Tool execution + logging
    # ------------------------------------------------------------------ #

    def _execute_and_record(self, call) -> None:
        """Dispatch one tool call, persist it, and append the result message."""
        # Duplicate detection — same call repeated 3x = inject a nudge instead
        signature = self._signature_for(call)
        self._call_signatures[signature] = self._call_signatures.get(signature, 0) + 1

        if self._call_signatures[signature] >= 3:
            nudge = (
                f"You have called {call.name} with identical arguments "
                f"{self._call_signatures[signature]} times. The result has not changed. "
                f"Try a different approach or call finish with what you know."
            )
            self._messages.append(Message(
                role="tool",
                tool_name=call.name,
                tool_call_id=call.id,
                content=f"Error: {nudge}",
            ))
            ToolCall.objects.create(
                session=self.session,
                step_number=self._step,
                tool_name=call.name,
                tool_input=call.arguments,
                tool_output=f"[duplicate-call nudge] {nudge}",
                is_error=True,
                duration_ms=0,
            )
            self._tool_call_count += 1
            return

        # Normal dispatch
        t0 = time.monotonic()
        result = dispatch_tool(
            call.name,
            call.arguments,
            repository=self.repository,
            session=self.session,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)

        # Persist the tool call. Output is truncated for DB storage —
        # the full output still goes to the LLM in-memory.
        ToolCall.objects.create(
            session=self.session,
            step_number=self._step,
            tool_name=call.name,
            tool_input=call.arguments,
            tool_output=_truncate_for_db(result.output),
            is_error=result.is_error,
            duration_ms=duration_ms,
        )
        self._tool_call_count += 1
        LLM_OUTPUT_CAP = 6000  # chars
        llm_output = result.output
        if len(llm_output) > LLM_OUTPUT_CAP:
            llm_output = (
                llm_output[:LLM_OUTPUT_CAP]
                + f"\n\n[... output truncated at {LLM_OUTPUT_CAP} chars; "
                + f"full length {len(result.output)} chars. "
                + f"Use a more specific call (smaller path, narrower search, "
                + f"or shorter line range) to see different content.]"
            )
        # Append result message for next LLM turn
        self._messages.append(Message(
            role="tool",
            tool_name=call.name,
            tool_call_id=call.id,
            content=result.output,
        ))

        # finish() called → we're done
        if call.name == FINISH_TOOL_NAME and not result.is_error:
            raise AgentTerminated("finish() called by agent")

    # ------------------------------------------------------------------ #
    # Text-only response handling
    # ------------------------------------------------------------------ #

    def _handle_text_only_response(self, text: str) -> None:
        """
        Model produced text but didn't call any tool.

        Decision tree:
        1. If NO tools have been called yet → nudge the model to actually use tools.
            (Text-only on turn 1 almost always means the model misunderstood.)
        2. If some exploration has been done → try to accept as final answer.
            finish() will validate; if rejected, nudge and keep looping.
        """
        self._messages.append(Message(role="assistant", content=text))

        # Case A: zero exploration so far — strongly nudge to use tools.
        if self._tool_call_count == 0:
            nudge = (
                "You have not called any exploration tools yet. The user's question "
                "cannot be answered without examining the actual repository code. "
                "Call list_files, search_code, or get_previous_findings to begin "
                "exploring. Do not provide a final answer until you have verified "
                "your conclusions with concrete code references."
            )
            self._messages.append(Message(
                role="tool",
                tool_name="finish",  # framed as feedback on the implicit finish attempt
                tool_call_id=f"implicit_{self._step}",
                content=f"Error: {nudge}",
            ))
            ToolCall.objects.create(
                session=self.session,
                step_number=self._step,
                tool_name="__implicit_finish_rejected__",
                tool_input={"text_received": text[:500]},
                tool_output=f"Error: {nudge}",
                is_error=True,
                duration_ms=0,
            )
            self._tool_call_count += 1
            return  # keep looping

        # Case B: some exploration done — try to accept as final answer.
        result = finish_handler(self.session, answer=text)
        is_rejected = result.startswith("Error:")

        ToolCall.objects.create(
            session=self.session,
            step_number=self._step,
            tool_name="__implicit_finish__",
            tool_input={"reason": "text-only response without finish call"},
            tool_output=result,
            is_error=is_rejected,
            duration_ms=0,
        )
        self._tool_call_count += 1

        if is_rejected:
            self._messages.append(Message(
                role="tool",
                tool_name="finish",
                tool_call_id=f"implicit_{self._step}",
                content=result,
            ))
            return  # keep looping

        raise AgentTerminated("text-only response accepted as final answer")
    # ------------------------------------------------------------------ #
    # Forced finalization (step cap or timeout)
    # ------------------------------------------------------------------ #

    def _force_final_answer(self, reason: str) -> None:
        """
        Step cap or timeout hit without finish().

        Strategy (cost-optimized):
        1. If we have findings, synthesize an answer from them WITHOUT an LLM call.
        2. Otherwise, make a SINGLE final LLM call with a trimmed context
            (system + question + findings summary, NOT the full tool trace).
        """
        from research.models import Finding

        findings = list(
            Finding.objects.filter(session=self.session).order_by("created_at")
        )

        # Path A: We have findings. Stitch them into an answer locally.
        # This is cheap (no LLM call) and produces a reasonable structured answer.
        if findings:
            findings_text = "\n".join(
                f"- {f.file_path}"
                + (f":{f.line_start}" + (f"-{f.line_end}" if f.line_end else "") if f.line_start else "")
                + f" — {f.note}"
                for f in findings
            )
            answer = (
                f"Research was cut short ({reason}) but the following discoveries were recorded:\n\n"
                f"{findings_text}\n\n"
                f"These are the verified findings; a full synthesized answer was not produced "
                f"before the step/time budget was reached."
            )
            finish_handler(self.session, answer=answer)
            raise AgentTerminated(reason)

        # Path B: No findings yet. We need ONE last LLM call, but with TRIMMED context.
        # Pass system + question + a brief summary of what tools were called —
        # not the full output of each one.
        trimmed_messages = self._build_trimmed_context_for_forced_call(reason)
        response = self.llm.chat(trimmed_messages, tools=[])
        self._tokens_in += response.tokens_input
        self._tokens_out += response.tokens_output

        final = response.text.strip() or (
            f"Unable to produce an answer within the step/time budget ({reason}). "
            f"No findings were recorded during exploration."
        )
        finish_handler(self.session, answer=final)
        raise AgentTerminated(reason)
    def _build_trimmed_context_for_forced_call(self, reason: str) -> list[Message]:
        """
        Build a compact message list for the forced-summary call.

        We pass only:
        - The system prompt (small, ~600 tokens)
        - The original question
        - A 1-line-per-call summary of what was explored
        - The instruction to produce a final answer NOW with no tools
        """
        # Build the exploration summary from ToolCall rows we've already persisted.
        # This is much smaller than the full _messages list (which has full tool outputs).
        tool_calls = ToolCall.objects.filter(session=self.session).order_by("step_number")
        exploration_summary_lines = []
        for tc in tool_calls:
            # 1 line per tool call: "list_files({'path': '.'})"
            # We deliberately don't include the output — that's what's expensive.
            args_str = str(tc.tool_input)[:100]
            exploration_summary_lines.append(f"  Step {tc.step_number}: {tc.tool_name}({args_str})")

        exploration_summary = (
            "\n".join(exploration_summary_lines) if exploration_summary_lines
            else "(no tool calls completed)"
        )

        return [
            # Reuse the system prompt — already in our state
            self._messages[0],
            Message(
                role="user",
                content=(
                    f"Original question: {self.session.question}\n\n"
                    f"Exploration trace (tool calls made, outputs omitted):\n"
                    f"{exploration_summary}\n\n"
                    f"{reason} Produce your best final answer now based on what you remember "
                    f"from your exploration. Cite specific files and line numbers. "
                    f"Respond with the answer only — do not call any tools."
                ),
            ),
        ]
    # ------------------------------------------------------------------ #
    # Finalization
    # ------------------------------------------------------------------ #

    def _finalize_success(self, termination_note: str = "") -> None:
        """Update session row with successful completion state."""
        self.session.status = ResearchSession.Status.COMPLETED
        self.session.completed_at = timezone.now()
        self.session.step_count = self._step
        self.session.tool_call_count = self._tool_call_count
        self.session.tokens_input = self._tokens_in
        self.session.tokens_output = self._tokens_out
        if termination_note and not self.session.error_message:
            # Use error_message as a free-form notes field here — it's where
            # diagnostic info naturally lives. Status is still COMPLETED.
            self.session.error_message = f"[note] {termination_note}"
        self.session.save()

    def _finalize_failure(self, error: str) -> None:
        """Update session row with failure state."""
        self.session.status = ResearchSession.Status.FAILED
        self.session.completed_at = timezone.now()
        self.session.step_count = self._step
        self.session.tool_call_count = self._tool_call_count
        self.session.tokens_input = self._tokens_in
        self.session.tokens_output = self._tokens_out
        self.session.error_message = error
        self.session.save()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _check_timeout(self) -> None:
        elapsed = time.monotonic() - self._start_time
        if elapsed > self.timeout_seconds:
            self._force_final_answer(
                f"Timeout reached after {elapsed:.1f}s (limit: {self.timeout_seconds}s)."
            )

    def _signature_for(self, call) -> tuple[str, str]:
        """Stable signature for duplicate detection — name + sorted args."""
        import json
        try:
            args_str = json.dumps(call.arguments, sort_keys=True, default=str)
        except Exception:
            args_str = str(call.arguments)
        return (call.name, args_str)


# =========================================================================== #
# Helpers
# =========================================================================== #

DB_OUTPUT_TRUNCATE_BYTES = 8000  # what we store in ToolCall.tool_output


def _truncate_for_db(text: str) -> str:
    """Truncate tool output for DB storage. The full output still goes to the LLM."""
    if len(text) <= DB_OUTPUT_TRUNCATE_BYTES:
        return text
    return text[:DB_OUTPUT_TRUNCATE_BYTES] + f"\n... [DB-truncated; full length: {len(text)} chars]"


# =========================================================================== #
# Public convenience function
# =========================================================================== #

def run_research(session: ResearchSession) -> AgentRunResult:
    """Run the agent for a session. Convenience wrapper."""
    runner = AgentRunner(session=session)
    return runner.run()