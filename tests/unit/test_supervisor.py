"""Tests for Supervisor."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.orchestrator.supervisor import Supervisor, SupervisorError
from app.agents.schemas import AgentResult


class TestSupervisor:
    """Tests for Supervisor."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        llm = AsyncMock()
        llm.close = AsyncMock()
        return llm

    @pytest.fixture
    def mock_researcher(self) -> MagicMock:
        """Create mock researcher agent."""
        agent = MagicMock()
        agent.name = "researcher"
        agent.run = AsyncMock(return_value=AgentResult.success(
            agent_name="researcher",
            content="Python is a programming language.",
        ))
        agent.close = AsyncMock()
        return agent

    @pytest.fixture
    def mock_writer(self) -> MagicMock:
        """Create mock writer agent."""
        agent = MagicMock()
        agent.name = "writer"
        agent.run = AsyncMock(return_value=AgentResult.success(
            agent_name="writer",
            content="# Report\n\nPython is great.",
        ))
        agent.close = AsyncMock()
        return agent

    @pytest.fixture
    def supervisor(
        self,
        mock_llm: AsyncMock,
        mock_researcher: MagicMock,
        mock_writer: MagicMock,
    ) -> Supervisor:
        """Create Supervisor with registered agents."""
        supervisor = Supervisor(llm=mock_llm)
        supervisor.register_agent(mock_researcher, "Research agent")
        supervisor.register_agent(mock_writer, "Writer agent")
        return supervisor

    def test_supervisor_creation(self, mock_llm: AsyncMock) -> None:
        """Test creating supervisor."""
        supervisor = Supervisor(llm=mock_llm)
        assert supervisor.registry is not None
        assert len(supervisor.registry) == 0

    def test_register_agent(
        self,
        mock_llm: AsyncMock,
        mock_researcher: MagicMock,
    ) -> None:
        """Test registering an agent."""
        supervisor = Supervisor(llm=mock_llm)
        supervisor.register_agent(mock_researcher, "Research")

        assert len(supervisor.registry) == 1
        assert "researcher" in supervisor.registry

    @pytest.mark.asyncio
    async def test_execute_single_agent(
        self,
        mock_llm: AsyncMock,
        mock_researcher: MagicMock,
    ) -> None:
        """Test execution with single agent (no writer)."""
        # Mock plan response
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Research Python",
                    "dependencies": []
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        supervisor = Supervisor(llm=mock_llm)
        supervisor.register_agent(mock_researcher)

        state = await supervisor.execute("What is Python?")

        assert state.original_task == "What is Python?"
        assert state.plan is not None
        assert len(state.plan.steps) == 1
        assert state.plan.steps[0].is_completed
        assert len(state.execution_records) == 1
        assert state.execution_records[0].status == "success"

    @pytest.mark.asyncio
    async def test_execute_multi_step(
        self,
        supervisor: Supervisor,
        mock_llm: AsyncMock,
    ) -> None:
        """Test execution with multiple steps."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Research Python",
                    "dependencies": []
                },
                {
                    "step_id": "step_2",
                    "agent_name": "writer",
                    "description": "Write report",
                    "dependencies": ["step_1"]
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        state = await supervisor.execute("Research Python and write a report")

        assert state.plan is not None
        assert len(state.plan.steps) == 2
        assert state.plan.all_completed()
        assert len(state.execution_records) == 2  # researcher, writer (writer output becomes final_answer)
        assert state.final_answer is not None

    @pytest.mark.asyncio
    async def test_execute_agent_failure(
        self,
        mock_llm: AsyncMock,
        mock_researcher: MagicMock,
    ) -> None:
        """Test handling agent failure."""
        # Make researcher fail
        mock_researcher.run = AsyncMock(return_value=AgentResult.fail(
            agent_name="researcher",
            error="Connection failed",
        ))

        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Research",
                    "dependencies": []
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        supervisor = Supervisor(llm=mock_llm)
        supervisor.register_agent(mock_researcher)

        state = await supervisor.execute("Test task")

        assert state.has_failures()
        assert state.plan.steps[0].is_failed

    @pytest.mark.asyncio
    async def test_execute_dependency_failure(
        self,
        supervisor: Supervisor,
        mock_llm: AsyncMock,
        mock_researcher: MagicMock,
    ) -> None:
        """Test handling dependency failure."""
        # Make researcher fail
        mock_researcher.run = AsyncMock(return_value=AgentResult.fail(
            agent_name="researcher",
            error="Research failed",
        ))

        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Research",
                    "dependencies": []
                },
                {
                    "step_id": "step_2",
                    "agent_name": "writer",
                    "description": "Write",
                    "dependencies": ["step_1"]
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        state = await supervisor.execute("Test task")

        # First step failed
        assert state.plan.steps[0].is_failed
        # Second step should be skipped (dependency failed)
        assert state.plan.steps[1].status == "skipped"

    @pytest.mark.asyncio
    async def test_execute_planning_failure(
        self,
        supervisor: Supervisor,
        mock_llm: AsyncMock,
    ) -> None:
        """Test handling planning failure."""
        mock_llm.generate = AsyncMock(side_effect=Exception("LLM error"))

        with pytest.raises(SupervisorError, match="Planning failed"):
            await supervisor.execute("Test task")

    @pytest.mark.asyncio
    async def test_context_manager(
        self,
        mock_llm: AsyncMock,
        mock_researcher: MagicMock,
    ) -> None:
        """Test async context manager."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Test",
                    "dependencies": []
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        async with Supervisor(llm=mock_llm) as supervisor:
            supervisor.register_agent(mock_researcher)
            state = await supervisor.execute("Test")
            assert state.plan is not None

        mock_llm.close.assert_called_once()
