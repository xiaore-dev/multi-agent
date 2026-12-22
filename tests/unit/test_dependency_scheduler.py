"""Tests for dependency scheduling."""

import pytest
from pydantic import ValidationError

from app.orchestrator.schemas import TaskStep, TaskPlan


class TestTaskStep:
    """Tests for TaskStep."""

    def test_step_creation(self) -> None:
        """Test creating a task step."""
        step = TaskStep(
            step_id="step_1",
            agent_name="researcher",
            description="Research topic",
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
        assert step.dependencies == ["step_1"]

    def test_step_status_properties(self) -> None:
        """Test step status properties."""
        step = TaskStep(
            step_id="step_1",
            agent_name="agent",
            description="Task",
        )
        
        assert step.is_pending is True
        assert step.is_completed is False
        assert step.is_failed is False
        
        step.status = "completed"
        assert step.is_completed is True
        assert step.is_pending is False
        
        step.status = "failed"
        assert step.is_failed is True


class TestTaskPlanDependencyScheduling:
    """Tests for TaskPlan dependency scheduling."""

    def test_get_ready_steps_empty_plan(self) -> None:
        """Test getting ready steps from empty plan."""
        plan = TaskPlan(original_task="Test")
        assert plan.get_ready_steps() == []

    def test_get_ready_steps_single_step(self) -> None:
        """Test getting ready steps with single step."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="agent",
                    description="Task",
                ),
            ],
        )
        
        ready = plan.get_ready_steps()
        assert len(ready) == 1
        assert ready[0].step_id == "step_1"

    def test_get_ready_steps_with_dependencies(self) -> None:
        """Test that dependent steps are not ready until dependency completes."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="researcher",
                    description="Research",
                ),
                TaskStep(
                    step_id="step_2",
                    agent_name="writer",
                    description="Write",
                    dependencies=["step_1"],
                ),
            ],
        )
        
        # Only step_1 should be ready
        ready = plan.get_ready_steps()
        assert len(ready) == 1
        assert ready[0].step_id == "step_1"
        
        # Mark step_1 as completed
        plan.mark_step_completed("step_1", "Research done")
        
        # Now step_2 should be ready
        ready = plan.get_ready_steps()
        assert len(ready) == 1
        assert ready[0].step_id == "step_2"

    def test_get_ready_steps_multiple_independent(self) -> None:
        """Test that multiple independent steps are all ready."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="researcher1",
                    description="Research 1",
                ),
                TaskStep(
                    step_id="step_2",
                    agent_name="researcher2",
                    description="Research 2",
                ),
                TaskStep(
                    step_id="step_3",
                    agent_name="writer",
                    description="Write",
                    dependencies=["step_1", "step_2"],
                ),
            ],
        )
        
        # Both step_1 and step_2 should be ready
        ready = plan.get_ready_steps()
        assert len(ready) == 2
        ready_ids = {s.step_id for s in ready}
        assert "step_1" in ready_ids
        assert "step_2" in ready_ids
        assert "step_3" not in ready_ids

    def test_get_blocked_steps(self) -> None:
        """Test getting steps blocked by failed dependencies."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="researcher",
                    description="Research",
                ),
                TaskStep(
                    step_id="step_2",
                    agent_name="writer",
                    description="Write",
                    dependencies=["step_1"],
                ),
            ],
        )
        
        # No blocked steps initially
        assert plan.get_blocked_steps() == []
        
        # Mark step_1 as failed
        plan.mark_step_failed("step_1", "Research failed")
        
        # step_2 should now be blocked
        blocked = plan.get_blocked_steps()
        assert len(blocked) == 1
        assert blocked[0].step_id == "step_2"

    def test_get_dependency_outputs(self) -> None:
        """Test getting outputs from dependencies."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="researcher",
                    description="Research",
                ),
                TaskStep(
                    step_id="step_2",
                    agent_name="writer",
                    description="Write",
                    dependencies=["step_1"],
                ),
            ],
        )
        
        # No outputs before completion
        assert plan.get_dependency_outputs("step_2") == {}
        
        # Complete step_1
        plan.mark_step_completed("step_1", "Research results")
        
        # Now we should get the output
        outputs = plan.get_dependency_outputs("step_2")
        assert outputs == {"step_1": "Research results"}

    def test_mark_step_completed(self) -> None:
        """Test marking step as completed."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="agent",
                    description="Task",
                ),
            ],
        )
        
        result = plan.mark_step_completed("step_1", "Output")
        assert result is True
        
        step = plan.get_step("step_1")
        assert step.status == "completed"
        assert step.output_data == "Output"

    def test_mark_step_failed(self) -> None:
        """Test marking step as failed."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="agent",
                    description="Task",
                ),
            ],
        )
        
        result = plan.mark_step_failed("step_1", "Error occurred")
        assert result is True
        
        step = plan.get_step("step_1")
        assert step.status == "failed"
        assert step.error == "Error occurred"

    def test_is_step_ready(self) -> None:
        """Test checking if specific step is ready."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(
                    step_id="step_1",
                    agent_name="researcher",
                    description="Research",
                ),
                TaskStep(
                    step_id="step_2",
                    agent_name="writer",
                    description="Write",
                    dependencies=["step_1"],
                ),
            ],
        )
        
        assert plan.is_step_ready("step_1") is True
        assert plan.is_step_ready("step_2") is False
        
        plan.mark_step_completed("step_1", "Done")
        
        assert plan.is_step_ready("step_2") is True

    def test_dag_multi_level_dependencies(self) -> None:
        """Test complex DAG with multiple levels."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                # Level 0: Independent tasks
                TaskStep(step_id="a", agent_name="agent", description="A"),
                TaskStep(step_id="b", agent_name="agent", description="B"),
                # Level 1: Depends on level 0
                TaskStep(
                    step_id="c",
                    agent_name="agent",
                    description="C",
                    dependencies=["a"],
                ),
                TaskStep(
                    step_id="d",
                    agent_name="agent",
                    description="D",
                    dependencies=["b"],
                ),
                # Level 2: Depends on level 1
                TaskStep(
                    step_id="e",
                    agent_name="agent",
                    description="E",
                    dependencies=["c", "d"],
                ),
            ],
        )
        
        # Level 0: a, b ready
        ready = plan.get_ready_steps()
        assert {s.step_id for s in ready} == {"a", "b"}
        
        # Complete a
        plan.mark_step_completed("a", "A done")
        
        # Now c is ready, b still ready
        ready = plan.get_ready_steps()
        assert {s.step_id for s in ready} == {"b", "c"}
        
        # Complete b
        plan.mark_step_completed("b", "B done")
        
        # Now d is also ready
        ready = plan.get_ready_steps()
        assert {s.step_id for s in ready} == {"c", "d"}
        
        # Complete c and d
        plan.mark_step_completed("c", "C done")
        plan.mark_step_completed("d", "D done")
        
        # Now e is ready
        ready = plan.get_ready_steps()
        assert {s.step_id for s in ready} == {"e"}

    def test_branch_failure_doesnt_affect_other_branch(self) -> None:
        """Test that failure in one branch doesn't block independent branch."""
        plan = TaskPlan(
            original_task="Test",
            steps=[
                TaskStep(step_id="a", agent_name="agent", description="A"),
                TaskStep(step_id="b", agent_name="agent", description="B"),
                TaskStep(
                    step_id="c",
                    agent_name="agent",
                    description="C",
                    dependencies=["a"],
                ),
                TaskStep(
                    step_id="d",
                    agent_name="agent",
                    description="D",
                    dependencies=["b"],
                ),
            ],
        )
        
        # a, b ready
        ready = plan.get_ready_steps()
        assert {s.step_id for s in ready} == {"a", "b"}
        
        # Fail a, complete b
        plan.mark_step_failed("a", "A failed")
        plan.mark_step_completed("b", "B done")
        
        # c should be blocked, d should be ready
        blocked = plan.get_blocked_steps()
        assert {s.step_id for s in blocked} == {"c"}
        
        ready = plan.get_ready_steps()
        assert {s.step_id for s in ready} == {"d"}


class TestCircularDependencyDetection:
    """Tests for circular dependency detection."""

    def test_direct_circular_dependency(self) -> None:
        """Test that direct circular dependency is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            TaskPlan(
                original_task="Test",
                steps=[
                    TaskStep(
                        step_id="a",
                        agent_name="agent",
                        description="A",
                        dependencies=["b"],
                    ),
                    TaskStep(
                        step_id="b",
                        agent_name="agent",
                        description="B",
                        dependencies=["a"],
                    ),
                ],
            )
        assert "Circular dependency" in str(exc_info.value)

    def test_indirect_circular_dependency(self) -> None:
        """Test that indirect circular dependency is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            TaskPlan(
                original_task="Test",
                steps=[
                    TaskStep(
                        step_id="a",
                        agent_name="agent",
                        description="A",
                        dependencies=["c"],
                    ),
                    TaskStep(
                        step_id="b",
                        agent_name="agent",
                        description="B",
                        dependencies=["a"],
                    ),
                    TaskStep(
                        step_id="c",
                        agent_name="agent",
                        description="C",
                        dependencies=["b"],
                    ),
                ],
            )
        assert "Circular dependency" in str(exc_info.value)

    def test_self_dependency(self) -> None:
        """Test that self-dependency is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            TaskPlan(
                original_task="Test",
                steps=[
                    TaskStep(
                        step_id="a",
                        agent_name="agent",
                        description="A",
                        dependencies=["a"],
                    ),
                ],
            )
        assert "cannot depend on itself" in str(exc_info.value)

    def test_missing_dependency(self) -> None:
        """Test that missing dependency is rejected."""
        with pytest.raises(ValidationError) as exc_info:
            TaskPlan(
                original_task="Test",
                steps=[
                    TaskStep(
                        step_id="a",
                        agent_name="agent",
                        description="A",
                        dependencies=["nonexistent"],
                    ),
                ],
            )
        assert "non-existent step" in str(exc_info.value)
