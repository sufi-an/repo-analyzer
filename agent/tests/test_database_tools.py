# tests/test_database_tools.py
"""Tests for database tools — exercise read/write paths against a test DB."""
import pytest
from django.utils import timezone

from research.models import Finding, Repository, ResearchSession
from agent.tools.database import (
    save_finding, get_previous_findings, list_past_sessions, finish,
)


@pytest.fixture
def repo(db):
    return Repository.objects.create(
        url="https://github.com/test/example",
        name="test/example",
        local_path="/tmp/fake",
    )


@pytest.fixture
def session(db, repo):
    return ResearchSession.objects.create(
        repository=repo,
        question="How does X work?",
        status=ResearchSession.Status.RUNNING,
    )


class TestSaveFinding:
    def test_persists_finding(self, db, session):
        result = save_finding(
            session, file_path="src/main.py",
            note="X is implemented here",
            line_start=10, line_end=20,
        )
        assert "saved" in result.lower()
        assert Finding.objects.filter(session=session).count() == 1
        f = Finding.objects.get(session=session)
        assert f.repository_id == session.repository_id  # denormalization works
        assert f.line_start == 10

    def test_rejects_empty_note(self, db, session):
        result = save_finding(session, file_path="a.py", note="")
        assert result.startswith("Error:")

    def test_rejects_inverted_range(self, db, session):
        result = save_finding(
            session, file_path="a.py", note="ok",
            line_start=20, line_end=10,
        )
        assert result.startswith("Error:")


class TestGetPreviousFindings:
    def test_empty_when_no_prior(self, db, session):
        result = get_previous_findings(session)
        assert "No prior findings" in result

    def test_excludes_current_session(self, db, session, repo):
        # Save a finding in this session
        save_finding(session, file_path="x.py", note="from current session")
        # Now run get_previous_findings — should not see it
        result = get_previous_findings(session)
        assert "from current session" not in result

    def test_returns_findings_from_other_sessions(self, db, session, repo):
        other = ResearchSession.objects.create(
            repository=repo, question="other Q",
            status=ResearchSession.Status.COMPLETED,
        )
        Finding.objects.create(
            session=other, repository=repo,
            file_path="y.py", note="from other session",
        )
        result = get_previous_findings(session)
        assert "from other session" in result
        assert "y.py" in result


class TestListPastSessions:
    def test_returns_completed_only(self, db, session, repo):
        # Create a completed and a failed prior session
        completed = ResearchSession.objects.create(
            repository=repo, question="Completed Q",
            final_answer="Completed A",
            status=ResearchSession.Status.COMPLETED,
        )
        ResearchSession.objects.create(
            repository=repo, question="Failed Q",
            status=ResearchSession.Status.FAILED,
        )
        result = list_past_sessions(session)
        assert "Completed Q" in result
        assert "Failed Q" not in result


class TestFinish:
    def test_persists_answer(self, db, session):
        answer = "X is implemented in src/main.py:10 using the Y pattern."
        result = finish(session, answer=answer)
        assert "recorded" in result.lower()
        session.refresh_from_db()
        assert session.final_answer == answer

    def test_rejects_short_answer(self, db, session):
        result = finish(session, answer="It works")
        assert result.startswith("Error:")
        session.refresh_from_db()
        assert session.final_answer == ""  # not persisted