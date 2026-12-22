"""Tests for Stage 2 schemas: TaskStep, TaskPlan, ExecutionRecord, AgentState."""

import pytest
from pydantic import ValidationError

from app.orchestrator.schemas import (
    TaskStep,
    TaskPlan,
    ExecutionRecord,
    AgentState,
)


class TestTaskStep:
    """Tests for TaskStep."""

    def test_create_task_step(self) -> None:
        """Test creating a valid task step."""
        step = TaskStep(
            step_id="step_1",
            agent_name="researcher",
            description="Research Python async",
        )

        assert step.step_id == "step_1"
        assert step.agent_name == "researcher"
        assert step.status == "pending"
        assert step.dependencies == []

    def test_step_with_dependencies(self) -> None:
        """Test step with dependencies."""
        step = TaskStep(
            step_id="step_2",
            agent_name="writer",
            description="Write report",
            dependencies=["step_1"],
        )

        assert "step_1" in step.dependencies

    def test_step_properties(self) -> None:
        """Test step status properties."""
        step = TaskStep(
            step_id="s1",
            agent_name="test",
            description="test",
        )

        assert step.is_pending is True
        assert step.is_completed is False

        step.status = "completed"
        assert step.is_completed is True

        step.status = "failed"
        assert step.is_failed is True

    def test_empty_step_id_raises(self) -> None:
        """Test that empty step_id raises error."""
        with pytest.raises(ValidationError):
            TaskStep(step_id="", agent_name="test", description="test")

    def test_empty_agent_name_raises(self) -> None:
        """Test that empty agent_name raises error."""
        with pytest.raises(ValidationError):
            TaskStep(step_id="s1", agent_name="", description="test")


class TestTaskPlan:
    """Tests for TaskPlan."""

    def test_create_simple_plan(self) -> None:
        """Test creating a simple plan with one step."""
        plan = TaskPlan(
            original_task="Research Python",
            steps=[
                TaskStep(step_id="s1", agent_name="researcher", description="Research"),
            ],
        )

        assert plan.original_task == "Research Python"
        assert len(plan.steps) == 1
        assert plan.plan_id is not None

    def test_get_step(self) -> None:
        """Test getting a step by ID."""
        plan = TaskPlan(
            original_task="test",
            steps=[
                TaskStep(step_id="s1", agent_name="a", description="d"),
                TaskStep(step_id="s2", agent_name="b", description="d"),
            ],
        )

        step = plan.get_step("s1")
        assert step is not None
        assert step.agent_name == "a"

        assert plan.get_step("s3") is None

    def test_get_pending_steps(self) -> None:
        """Test getting pending steps with satisfied dependencies."""
        plan = TaskPlan(
            original_task="test",
            steps=[
                TaskStep(step_id="s1", agent_name="a", description="d"),
                TaskStep(step_id="s2", agent_name="b", description="d", dependencies=["s1"]),
            ],
        )

        # Initially only s1 is ready
        pending = plan.get_pending_steps()
        assert len(pending) == 1
        assert pending[0].step_id == "s1"

        # Complete s1
        plan.steps[0].status = "completed"
        pending = plan.get_pending_steps()
        assert len(pending) == 1
        assert pending[0].step_id == "s2"

    def test_all_completed(self) -> None:
        """Test checking if all steps completed."""
        plan = TaskPlan(
            original_task="test",
            steps=[
                TaskStep(step_id="s1", agent_name="a", description="d"),
            ],
        )

        assert plan.all_completed() is False

        plan.steps[0].status = "completed"
        assert plan.all_completed() is True

    def test_duplicate_step_id_raises(self) -> None:
        """Test that duplicate step IDs raise error."""
        with pytest.raises(ValidationError, match="Duplicate step_id"):
            TaskPlan(
                original_task="test",
                steps=[
                    TaskStep(step_id="s1", agent_name="a", description="d1"),
                    TaskStep(step_id="s1", agent_name="b", description="d2"),
                ],
            )

    def test_self_dependency_raises(self) -> None:
        """Test that self-dependency raises error."""
        with pytest.raises(ValidationError, match="cannot depend on itself"):
            TaskPlan(
                original_task="test",
                steps=[
                    TaskStep(step_id="s1", agent_name="a", description="d", dependencies=["s1"]),
                ],
            )

    def test_nonexistent_dependency_raises(self) -> None:
        """Test that dependency on nonexistent step raises error."""
        with pytest.raises(ValidationError, match="non-existent step"):
            TaskPlan(
                original_task="test",
                steps=[
                    TaskStep(step_id="s1", agent_name="a", description="d", dependencies=["s0"]),
                ],
            )

    def test_circular_dependency_raises(self) -> None:
        """Test that circular dependency raises error."""
        with pytest.raises(ValidationError, match="Circular dependency"):
            TaskPlan(
                original_task="test",
                steps=[
                    TaskStep(step_id="s1", agent_name="a", description="d", dependencies=["s2"]),
                    TaskStep(step_id="s2", agent_name="b", description="d", dependencies=["s1"]),
                ],
            )


class TestExecutionRecord:
    """Tests for ExecutionRecord."""

    def test_success_record(self) -> None:
        """Test creating a success record."""
        record = ExecutionRecord(
            step_id="s1",
            agent_name="researcher",
            status="success",
            input_summary="Research Python",
            output_result="Python is a language",
        )

        assert record.status == "success"
        assert record.error is None

    def test_failed_record(self) -> None:
        """Test creating a failed record."""
        record = ExecutionRecord(
            step_id="s1",
            agent_name="researcher",
            status="failed",
            error="Connection timeout",
        )

        assert record.status == "failed"
        assert record.error == "Connection timeout"

    def test_failed_without_error_raises(self) -> None:
        """Test that failed record without error raises error."""
        with pytest.raises(ValidationError, match="must have error message"):
            ExecutionRecord(
                step_id="s1",
                agent_name="researcher",
                status="failed",
            )

    def test_invalid_status_raises(self) -> None:
        """Test that invalid status raises error."""
        with pytest.raises(ValidationError):
            ExecutionRecord(
                step_id="s1",
                agent_name="researcher",
                status="invalid",  # type: ignore
            )


class TestAgentState:
    """Tests for AgentState."""

    def test_create_state(self) -> None:
        """Test creating agent state."""
        state = AgentState(original_task="Research Python async")

        assert state.original_task == "Research Python async"
        assert state.plan is None
        assert state.execution_records == []
        assert state.final_answer is None

    def test_add_execution_record(self) -> None:
        """Test adding execution record."""
        state = AgentState(original_task="test")
        record = ExecutionRecord(
            step_id="s1",
            agent_name="researcher",
            status="success",
            output_result="result",
        )

        state.add_execution_record(record)

        assert len(state.execution_records) == 1
        assert state.get_record("s1") == record

    def test_has_failures(self) -> None:
        """Test checking for failures."""
        state = AgentState(original_task="test")

        assert state.has_failures() is False

        state.add_execution_record(
            ExecutionRecord(step_id="s1", agent_name="a", status="success")
        )
        assert state.has_failures() is False

        state.add_execution_record(
            ExecutionRecord(step_id="s2", agent_name="b", status="failed", error="error")
        )
        assert state.has_failures() is True

    def test_get_failed_steps(self) -> None:
        """Test getting failed steps."""
        state = AgentState(original_task="test")
        state.add_execution_record(
            ExecutionRecord(step_id="s1", agent_name="a", status="success")
        )
        state.add_execution_record(
            ExecutionRecord(step_id="s2", agent_name="b", status="failed", error="e")
        )

        failed = state.get_failed_steps()
        assert len(failed) == 1
        assert failed[0].step_id == "s2"

    def test_all_steps_completed(self) -> None:
        """Test checking if all steps completed."""
        state = AgentState(original_task="test")

        # No plan yet
        assert state.all_steps_completed() is False

        # Add plan
        state.plan = TaskPlan(
            original_task="test",
            steps=[
                TaskStep(step_id="s1", agent_name="a", description="d"),
            ],
        )

        assert state.all_steps_completed() is False

        # Complete the step
        state.plan.steps[0].status = "completed"
        assert state.all_steps_completed() is True

    def test_empty_original_task_raises(self) -> None:
        """Test that empty original task raises error."""
        with pytest.raises(ValidationError):
            AgentState(original_task="")
