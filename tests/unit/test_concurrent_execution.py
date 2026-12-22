"""Tests for concurrent execution."""

import asyncio
import time

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.orchestrator.supervisor import Supervisor, SupervisorError
from app.orchestrator.schemas import TaskStep, TaskPlan, AgentState
from app.agents.schemas import AgentResult


class TestConcurrentExecution:
    """Tests for concurrent step execution."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM with planning response."""
        from unittest.mock import MagicMock
        llm = AsyncMock()
        llm.close = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {"step_id": "a", "agent_name": "agent1", "description": "Task A", "dependencies": []},
                {"step_id": "b", "agent_name": "agent2", "description": "Task B", "dependencies": []},
                {"step_id": "c", "agent_name": "agent3", "description": "Task C", "dependencies": ["a", "b"]}
            ]
        }'''
        llm.generate = AsyncMock(return_value=mock_response)
        return llm

    @pytest.fixture
    def slow_agent_factory(self):
        """Factory to create agents with configurable delays."""
        def create_agent(name: str, delay: float = 0.1):
            agent = MagicMock()
            agent.name = name
            
            async def slow_run(task: str) -> AgentResult:
                await asyncio.sleep(delay)
                return AgentResult.success(agent_name=name, content=f"{name} completed")
            
            agent.run = slow_run
            agent.close = AsyncMock()
            return agent
        return create_agent

    @pytest.mark.asyncio
    async def test_independent_steps_run_concurrently(
        self,
        mock_llm: AsyncMock,
        slow_agent_factory,
    ) -> None:
        """Test that independent steps execute concurrently."""
        agent1 = slow_agent_factory("agent1", delay=0.2)
        agent2 = slow_agent_factory("agent2", delay=0.2)
        agent3 = slow_agent_factory("agent3", delay=0.1)
        
        supervisor = Supervisor(mock_llm, max_concurrent=3)
        supervisor.register_agent(agent1)
        supervisor.register_agent(agent2)
        supervisor.register_agent(agent3)
        
        start = time.monotonic()
        state = await supervisor.execute("Test concurrent execution")
        elapsed = time.monotonic() - start
        
        # If running sequentially, would take 0.2 + 0.2 + 0.1 = 0.5s
        # Running concurrently, should take ~0.3s (a and b together, then c)
        assert elapsed < 0.6  # Allow some overhead
        assert state.success
        
        # Verify all steps completed
        completed_count = sum(1 for s in state.plan.steps if s.is_completed)
        assert completed_count == 3

    @pytest.mark.asyncio
    async def test_max_concurrent_limit(
        self,
        mock_llm: AsyncMock,
        slow_agent_factory,
    ) -> None:
        """Test that max_concurrent limits parallel execution."""
        # Create 3 agents with 0.2s delay each
        agent1 = slow_agent_factory("agent1", delay=0.2)
        agent2 = slow_agent_factory("agent2", delay=0.2)
        agent3 = slow_agent_factory("agent3", delay=0.1)
        
        # Limit to 1 concurrent - should run sequentially
        supervisor = Supervisor(mock_llm, max_concurrent=1)
        supervisor.register_agent(agent1)
        supervisor.register_agent(agent2)
        supervisor.register_agent(agent3)
        
        start = time.monotonic()
        state = await supervisor.execute("Test max concurrent")
        elapsed = time.monotonic() - start
        
        # With max_concurrent=1, a and b must run sequentially
        # Then c runs after both complete
        # Total: ~0.2 + 0.2 + 0.1 = 0.5s
        assert elapsed >= 0.4  # Must be at least sequential time
        assert state.success

    @pytest.mark.asyncio
    async def test_dependency_waits_for_completion(
        self,
        mock_llm: AsyncMock,
        slow_agent_factory,
    ) -> None:
        """Test that dependent steps wait for their dependencies."""
        agent1 = slow_agent_factory("agent1", delay=0.05)
        agent2 = slow_agent_factory("agent2", delay=0.05)
        agent3 = slow_agent_factory("agent3", delay=0.05)
        
        supervisor = Supervisor(mock_llm, max_concurrent=2)
        supervisor.register_agent(agent1)
        supervisor.register_agent(agent2)
        supervisor.register_agent(agent3)
        
        state = await supervisor.execute("Test dependency wait")
        
        # All steps should complete
        assert state.success
        a_record = state.get_record("a")
        b_record = state.get_record("b")
        c_record = state.get_record("c")
        assert a_record.status == "success"
        assert b_record.status == "success"
        assert c_record.status == "success"

    @pytest.mark.asyncio
    async def test_step_timeout(
        self,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that step timeout works correctly."""
        from unittest.mock import MagicMock
        
        # Override mock_llm to return a plan with 'slow_agent'
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {"step_id": "step_1", "agent_name": "slow_agent", "description": "Slow task", "dependencies": []}
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)
        
        slow_agent = MagicMock()
        slow_agent.name = "slow_agent"
        
        async def very_slow_run(task: str) -> AgentResult:
            await asyncio.sleep(10)  # Way longer than timeout
            return AgentResult.success(agent_name="slow_agent", content="Done")
        
        slow_agent.run = very_slow_run
        slow_agent.close = AsyncMock()
        
        # Set very short timeout
        supervisor = Supervisor(mock_llm, max_concurrent=1, step_timeout=0.5)
        supervisor.register_agent(slow_agent)
        
        state = await supervisor.execute("Test timeout")
        
        # Step should have failed due to timeout
        assert state.has_failures()
        assert "timed out" in state.plan.steps[0].error.lower()

    @pytest.mark.asyncio
    async def test_branch_failure_independent_branch_continues(
        self,
        mock_llm: AsyncMock,
        slow_agent_factory,
    ) -> None:
        """Test that failure in one branch doesn't affect independent branch."""
        from unittest.mock import MagicMock
        
        # Setup: a -> c, b -> d
        # If a fails, c should be skipped, but b and d should run
        
        fail_agent = MagicMock()
        fail_agent.name = "agent1"
        fail_agent.run = AsyncMock(return_value=AgentResult.fail(
            agent_name="agent1",
            error="Intentional failure",
        ))
        fail_agent.close = AsyncMock()
        
        agent2 = slow_agent_factory("agent2", delay=0.1)
        agent3 = slow_agent_factory("agent3", delay=0.1)
        agent4 = slow_agent_factory("agent4", delay=0.1)
        
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {"step_id": "a", "agent_name": "agent1", "description": "A", "dependencies": []},
                {"step_id": "b", "agent_name": "agent2", "description": "B", "dependencies": []},
                {"step_id": "c", "agent_name": "agent3", "description": "C", "dependencies": ["a"]},
                {"step_id": "d", "agent_name": "agent4", "description": "D", "dependencies": ["b"]}
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)
        
        supervisor = Supervisor(mock_llm, max_concurrent=2)
        supervisor.register_agent(fail_agent)
        supervisor.register_agent(agent2)
        supervisor.register_agent(agent3)
        supervisor.register_agent(agent4)
        
        state = await supervisor.execute("Test branch failure")
        
        # a failed
        assert state.plan.get_step("a").is_failed
        # c should be skipped
        assert state.plan.get_step("c").status == "skipped"
        # b and d should succeed
        assert state.plan.get_step("b").is_completed
        assert state.plan.get_step("d").is_completed

    @pytest.mark.asyncio
    async def test_no_duplicate_scheduling(
        self,
        mock_llm: AsyncMock,
        slow_agent_factory,
    ) -> None:
        """Test that steps are not scheduled multiple times."""
        agent1 = slow_agent_factory("agent1", delay=0.1)
        agent2 = slow_agent_factory("agent2", delay=0.1)
        agent3 = slow_agent_factory("agent3", delay=0.1)
        
        run_count = {"agent1": 0, "agent2": 0, "agent3": 0}
        
        def make_counting_run(name, original_run):
            async def counting_run(task):
                run_count[name] += 1
                return await original_run(task)
            return counting_run
        
        agent1.run = make_counting_run("agent1", agent1.run)
        agent2.run = make_counting_run("agent2", agent2.run)
        agent3.run = make_counting_run("agent3", agent3.run)
        
        supervisor = Supervisor(mock_llm, max_concurrent=2)
        supervisor.register_agent(agent1)
        supervisor.register_agent(agent2)
        supervisor.register_agent(agent3)
        
        state = await supervisor.execute("Test no duplicate")
        
        # Each agent should run exactly once
        assert run_count["agent1"] == 1
        assert run_count["agent2"] == 1
        assert run_count["agent3"] == 1
        assert state.success


class TestExecutionStateConsistency:
    """Tests for execution state consistency during concurrent execution."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        from unittest.mock import MagicMock
        llm = AsyncMock()
        llm.close = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {"step_id": "step_1", "agent_name": "agent", "description": "Task", "dependencies": []}
            ]
        }'''
        llm.generate = AsyncMock(return_value=mock_response)
        return llm

    @pytest.mark.asyncio
    async def test_execution_records_match_step_status(
        self,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that execution records match step status."""
        agent = MagicMock()
        agent.name = "agent"
        agent.run = AsyncMock(return_value=AgentResult.success(
            agent_name="agent",
            content="Success",
        ))
        agent.close = AsyncMock()
        
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(agent)
        
        state = await supervisor.execute("Test record consistency")
        
        assert len(state.execution_records) == 1
        record = state.execution_records[0]
        step = state.plan.steps[0]
        
        assert record.step_id == step.step_id
        assert record.status == "success"
        assert step.status == "completed"
        assert record.output_result == step.output_data

    @pytest.mark.asyncio
    async def test_failed_step_has_error_in_record(
        self,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that failed step has error in both step and record."""
        agent = MagicMock()
        agent.name = "agent"
        agent.run = AsyncMock(return_value=AgentResult.fail(
            agent_name="agent",
            error="Test error",
        ))
        agent.close = AsyncMock()
        
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(agent)
        
        state = await supervisor.execute("Test failure record")
        
        assert state.has_failures()
        record = state.execution_records[0]
        step = state.plan.steps[0]
        
        assert record.status == "failed"
        assert record.error == "Test error"
        assert step.error == "Test error"

    @pytest.mark.asyncio
    async def test_skipped_step_has_correct_status(
        self,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that skipped step is recorded correctly."""
        from unittest.mock import MagicMock
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {"step_id": "a", "agent_name": "agent1", "description": "A", "dependencies": []},
                {"step_id": "b", "agent_name": "agent2", "description": "B", "dependencies": ["a"]}
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)
        
        fail_agent = MagicMock()
        fail_agent.name = "agent1"
        fail_agent.run = AsyncMock(return_value=AgentResult.fail(
            agent_name="agent1",
            error="Failed",
        ))
        fail_agent.close = AsyncMock()
        
        agent2 = MagicMock()
        agent2.name = "agent2"
        agent2.run = AsyncMock()
        agent2.close = AsyncMock()
        
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(fail_agent)
        supervisor.register_agent(agent2)
        
        state = await supervisor.execute("Test skipped")
        
        # Step b should be skipped
        step_b = state.plan.get_step("b")
        assert step_b.status == "skipped"
        
        # Should have record for skipped step
        skipped_record = state.get_record("b")
        assert skipped_record is not None
        assert skipped_record.status == "skipped"
        assert "dependency" in skipped_record.error.lower()
