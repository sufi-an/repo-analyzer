# tests/test_llm_and_registry.py
"""Tests for the LLM protocol and tool registry."""
from unittest.mock import Mock

import pytest

from agent.llm.base import LLMResponse, Message, ToolCall
from agent.tools.registry import (
    ALL_TOOLS, TOOLS_BY_NAME, dispatch_tool, FINISH_TOOL_NAME,
)
from research.models import Repository, ResearchSession


class TestRegistry:
    def test_all_tools_have_unique_names(self):
        names = [t.name for t in ALL_TOOLS]
        assert len(names) == len(set(names))

    def test_finish_tool_exists(self):
        assert FINISH_TOOL_NAME in TOOLS_BY_NAME

    def test_schemas_have_required_fields(self):
        for tool in ALL_TOOLS:
            assert tool.name
            assert tool.description
            assert tool.parameters["type"] == "object"
            assert "properties" in tool.parameters


@pytest.fixture
def repo(db):
    return Repository.objects.create(
        url="https://github.com/x/y", name="x/y", local_path="/tmp/x"
    )


@pytest.fixture
def session(db, repo):
    return ResearchSession.objects.create(
        repository=repo, question="test", status=ResearchSession.Status.RUNNING
    )


class TestDispatch:
    def test_unknown_tool(self, db, repo, session):
        result = dispatch_tool("nonexistent", {}, repository=repo, session=session)
        assert result.is_error
        assert "unknown tool" in result.output.lower()

    def test_injects_session_for_finish(self, db, repo, session):
        result = dispatch_tool(
            "finish",
            {"answer": "A reasonably long final answer for testing purposes."},
            repository=repo,
            session=session,
        )
        # finish() persists the answer; verify side effect
        session.refresh_from_db()
        assert session.final_answer.startswith("A reasonably long")
        assert not result.is_error

    def test_strips_injection_attempt(self, db, repo, session):
        # If the LLM tried to pass a different session_id, it should be ignored
        result = dispatch_tool(
            "finish",
            {"answer": "Valid answer here, long enough to pass validation.",
             "session": "evil"},  # should be stripped
            repository=repo,
            session=session,
        )
        # Should still succeed — `session` was stripped, real one injected
        assert not result.is_error

    def test_handler_exception_becomes_error_result(self, db, repo, session, monkeypatch):
        # Force a tool handler to raise
        from agent.tools import code as code_tools
        monkeypatch.setattr(code_tools, "list_files", Mock(side_effect=RuntimeError("boom")))

        # Re-import the spec (or just use TOOLS_BY_NAME — its handler is bound)
        # Patch the registry's handler reference too:
        from agent.tools import registry as reg
        original_handler = reg.LIST_FILES.handler
        object.__setattr__(reg.LIST_FILES, "handler", Mock(side_effect=RuntimeError("boom")))

        try:
            result = dispatch_tool("list_files", {"path": "."}, repository=repo, session=session)
            assert result.is_error
            assert "boom" in result.output
        finally:
            object.__setattr__(reg.LIST_FILES, "handler", original_handler)
    
    