"""Tests for AgentResult."""

import pytest
from pydantic import ValidationError

from app.agents.schemas import AgentResult


class TestAgentResult:
    """Tests for AgentResult."""

    def test_success_result(self) -> None:
        """Test creating a successful result."""
        result = AgentResult.success(
            agent_name="test_agent",
            content="Task completed successfully",
        )

        assert result.agent_name == "test_agent"
        assert result.status == "success"
        assert result.content == "Task completed successfully"
        assert result.error is None
        assert result.is_success is True
        assert result.is_failed is False

    def test_failed_result(self) -> None:
        """Test creating a failed result."""
        result = AgentResult.fail(
            agent_name="test_agent",
            error="Something went wrong",
        )

        assert result.agent_name == "test_agent"
        assert result.status == "failed"
        assert result.error == "Something went wrong"
        assert result.is_success is False
        assert result.is_failed is True

    def test_partial_result(self) -> None:
        """Test creating a partial result."""
        result = AgentResult.partial(
            agent_name="test_agent",
            content="Partial content",
            error="Not fully complete",
        )

        assert result.status == "partial"
        assert result.content == "Partial content"
        assert result.error == "Not fully complete"

    def test_invalid_status(self) -> None:
        """Test that invalid status raises validation error."""
        with pytest.raises(ValidationError):
            AgentResult(
                agent_name="test_agent",
                status="invalid_status",  # type: ignore
                content="test",
            )

    def test_success_without_content_raises(self) -> None:
        """Test that success without content raises validation error."""
        with pytest.raises(ValidationError, match="must have valid content"):
            AgentResult(
                agent_name="test_agent",
                status="success",
                content="",
            )

    def test_success_with_whitespace_content_raises(self) -> None:
        """Test that success with whitespace-only content raises validation error."""
        with pytest.raises(ValidationError, match="must have valid content"):
            AgentResult(
                agent_name="test_agent",
                status="success",
                content="   ",
            )

    def test_failed_without_error_raises(self) -> None:
        """Test that failed without error raises validation error."""
        with pytest.raises(ValidationError, match="should provide error message"):
            AgentResult(
                agent_name="test_agent",
                status="failed",
            )

    def test_empty_agent_name_raises(self) -> None:
        """Test that empty agent name raises validation error."""
        with pytest.raises(ValidationError):
            AgentResult(
                agent_name="",
                status="success",
                content="test",
            )

    def test_stack_trace_sanitized(self) -> None:
        """Test that stack traces are sanitized."""
        result = AgentResult(
            agent_name="test_agent",
            status="failed",
            error="Traceback (most recent call last):\n  File 'test.py'",
        )

        assert "Traceback" not in result.error
        assert "internal error" in result.error.lower()

    def test_exception_keyword_sanitized(self) -> None:
        """Test that exception keywords are sanitized."""
        result = AgentResult(
            agent_name="test_agent",
            status="failed",
            error="Exception: Division by zero",
        )

        assert "Exception" not in result.error
        assert "internal error" in result.error.lower()

    def test_normal_error_not_sanitized(self) -> None:
        """Test that normal error messages are not sanitized."""
        result = AgentResult(
            agent_name="test_agent",
            status="failed",
            error="Connection timeout",
        )

        assert result.error == "Connection timeout"
