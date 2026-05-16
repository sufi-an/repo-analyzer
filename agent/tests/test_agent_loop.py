# tests/test_agent_loop.py
"""Tests for the agent loop — uses a scripted mock LLM."""
from unittest.mock import Mock

import pytest

from agent.core import AgentRunner
from agent.llm.base import LLMResponse, ToolCall
from research.models import Finding, Repository, ResearchSession, ToolCall as ToolCallModel


@pytest.fixture
def repo(db, tmp_path):
    """A repository row with a real (empty) directory on disk."""
    return Repository.objects.create(
        url="https://github.com/x/y",
        name="x/y",
        local_path=str(tmp_path),
    )


@pytest.fixture
def session(db, repo):
    return ResearchSession.objects.create(
        repository=repo, question="test question",
        status=ResearchSession.Status.PENDING,
    )


def make_mock_llm(*responses):
    """Build a mock LLM that returns the given responses in sequence."""
    mock = Mock()
    mock.chat.side_effect = list(responses)
    return mock


class TestAgentLoop:
    def test_finishes_normally(self, db, session):
        """Agent calls finish on first turn → completes cleanly."""
        llm = make_mock_llm(
            LLMResponse(
                tool_calls=[ToolCall(
                    id="c1",
                    name="finish",
                    arguments={"answer": "The answer is in foo.py:10. Long enough text here."},
                )],
                tokens_input=100, tokens_output=20,
            ),
        )
        result = AgentRunner(session, llm_client=llm).run()
        assert result.status == "completed"
        assert "foo.py" in result.final_answer
        assert result.tool_call_count == 1
        session.refresh_from_db()
        assert session.tokens_input == 100

    def test_text_only_response_accepted(self, db, session):
        """Model responds with text and no tools → text becomes the answer."""
        llm = make_mock_llm(
            LLMResponse(
                text="The retry logic is in src/retry.py, lines 40-80. It uses exponential backoff.",
                tokens_input=200, tokens_output=30,
            ),
        )
        result = AgentRunner(session, llm_client=llm).run()
        assert result.status == "completed"
        assert "retry" in result.final_answer

    def test_step_cap_forces_finish(self, db, session):
        """Loop hits MAX_STEPS without finish → forces final answer."""
        # Two responses that just keep calling list_files, then one forced summary
        looping_response = LLMResponse(
            tool_calls=[ToolCall(id="c1", name="list_files", arguments={"path": "."})],
            tokens_input=50, tokens_output=10,
        )
        forced_summary = LLMResponse(
            text="Based on exploration, the answer is in src/main.py:42.",
            tokens_input=100, tokens_output=20,
        )
        # We need MAX_STEPS+1 responses (last one is the forced-summary call)
        llm = make_mock_llm(*[looping_response] * 3, forced_summary)

        result = AgentRunner(
            session, llm_client=llm, max_steps=3
        ).run()
        assert result.status == "completed"
        assert result.step_count == 3
        assert "src/main.py" in result.final_answer

    def test_duplicate_call_detection(self, db, session):
        """Same tool call 3x → nudge injected."""
        same_call = LLMResponse(
            tool_calls=[ToolCall(id="c1", name="list_files", arguments={"path": "."})],
            tokens_input=50, tokens_output=10,
        )
        # 3 identical calls, then forced final
        forced = LLMResponse(text="Final answer with sufficient length here.", tokens_input=50, tokens_output=10)
        llm = make_mock_llm(same_call, same_call, same_call, forced)

        result = AgentRunner(session, llm_client=llm, max_steps=10).run()
        # The 3rd call should have been logged as an error (duplicate nudge)
        duplicate_logs = ToolCallModel.objects.filter(
            session=session, is_error=True
        )
        assert duplicate_logs.exists()
        assert "duplicate-call" in duplicate_logs.first().tool_output

    def test_failure_recorded(self, db, session):
        """LLM raises → session marked FAILED with error."""
        llm = Mock()
        llm.chat.side_effect = RuntimeError("API quota exceeded")

        result = AgentRunner(session, llm_client=llm).run()
        assert result.status == "failed"
        assert "quota" in result.error_message.lower()
        session.refresh_from_db()
        assert session.completed_at is not None  # still finalized

    def test_save_finding_persists(self, db, session):
        """save_finding tool call creates a Finding row."""
        llm = make_mock_llm(
            LLMResponse(
                tool_calls=[ToolCall(
                    id="c1", name="save_finding",
                    arguments={"file_path": "main.py", "note": "interesting", "line_start": 10},
                )],
                tokens_input=50, tokens_output=10,
            ),
            LLMResponse(
                tool_calls=[ToolCall(
                    id="c2", name="finish",
                    arguments={"answer": "Long enough answer here, citing main.py:10."},
                )],
                tokens_input=50, tokens_output=10,
            ),
        )
        AgentRunner(session, llm_client=llm).run()
        assert Finding.objects.filter(session=session).count() == 1
        f = Finding.objects.get(session=session)
        assert f.file_path == "main.py"
        assert f.line_start == 10
    
    def test_multi_step_run_works(self, db, session):
        """Agent can chain multiple tool calls before finishing."""
        llm = make_mock_llm(
            # Step 1: list root
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="list_files", arguments={"path": "."})],
                tokens_input=100, tokens_output=20,
            ),
            # Step 2: search for a symbol
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="search_code", arguments={"query": "dispatch"})],
                tokens_input=120, tokens_output=15,
            ),
            # Step 3: read a specific file
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="read_file", arguments={"path": "src/main.py", "start_line": 1, "end_line": 50})],
                tokens_input=140, tokens_output=15,
            ),
            # Step 4: save a finding
            LLMResponse(
                tool_calls=[ToolCall(id="c4", name="save_finding", arguments={
                    "file_path": "src/main.py", "line_start": 10,
                    "note": "dispatch_request handles routing here",
                })],
                tokens_input=160, tokens_output=20,
            ),
            # Step 5: finish
            LLMResponse(
                tool_calls=[ToolCall(id="c5", name="finish", arguments={
                    "answer": "Dispatch is implemented in src/main.py:10, handled by dispatch_request which routes based on URL pattern matching."
                })],
                tokens_input=180, tokens_output=30,
            ),
        )
        result = AgentRunner(session, llm_client=llm).run()
        assert result.status == "completed"
        assert result.step_count == 5
        assert result.tool_call_count == 5
        assert Finding.objects.filter(session=session).count() == 1