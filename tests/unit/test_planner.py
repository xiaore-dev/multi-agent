"""Tests for Planner."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.orchestrator.planner import Planner, PlannerError
from app.orchestrator.schemas import TaskPlan


class TestPlanner:
    """Tests for Planner."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        llm = AsyncMock()
        return llm

    @pytest.fixture
    def mock_registry(self) -> MagicMock:
        """Create mock registry with agents."""
        registry = MagicMock()
        registry.list_agent_names.return_value = ["researcher", "writer"]
        return registry

    @pytest.fixture
    def planner(
        self,
        mock_llm: AsyncMock,
        mock_registry: MagicMock,
    ) -> Planner:
        """Create Planner for testing."""
        return Planner(llm=mock_llm, registry=mock_registry)

    @pytest.mark.asyncio
    async def test_plan_simple_task(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test planning a simple task with one step."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Research the topic",
                    "dependencies": []
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        plan = await planner.plan("What is Python?")

        assert isinstance(plan, TaskPlan)
        assert plan.original_task == "What is Python?"
        assert len(plan.steps) == 1
        assert plan.steps[0].agent_name == "researcher"

    @pytest.mark.asyncio
    async def test_plan_multi_step_task(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test planning a multi-step task with dependencies."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "Research Python async",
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

        plan = await planner.plan("Research Python async and write a report")

        assert len(plan.steps) == 2
        assert plan.steps[1].dependencies == ["step_1"]

    @pytest.mark.asyncio
    async def test_plan_empty_task_raises(self, planner: Planner) -> None:
        """Test that empty task raises error."""
        with pytest.raises(PlannerError, match="cannot be empty"):
            await planner.plan("")

    @pytest.mark.asyncio
    async def test_plan_no_agents_registered(
        self,
        mock_llm: AsyncMock,
        mock_registry: MagicMock,
    ) -> None:
        """Test that no agents raises error."""
        mock_registry.list_agent_names.return_value = []
        planner = Planner(llm=mock_llm, registry=mock_registry)

        with pytest.raises(PlannerError, match="No agents registered"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_unknown_agent_raises(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that unknown agent in plan raises error."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "unknown_agent",
                    "description": "Do something",
                    "dependencies": []
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with pytest.raises(PlannerError, match="unknown agent"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_invalid_json_raises(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that invalid JSON raises error."""
        mock_response = MagicMock()
        mock_response.content = "Not JSON"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with pytest.raises(PlannerError, match="Invalid JSON"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_missing_steps_raises(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that missing steps array raises error."""
        mock_response = MagicMock()
        mock_response.content = '{"plan": []}'
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with pytest.raises(PlannerError, match="must contain 'steps'"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_missing_step_id_raises(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that missing step_id raises error."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "agent_name": "researcher",
                    "description": "Test"
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with pytest.raises(PlannerError, match="missing 'step_id'"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_missing_agent_name_raises(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that missing agent_name raises error."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "description": "Test"
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with pytest.raises(PlannerError, match="missing 'agent_name'"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_circular_dependency_raises(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that circular dependency raises error."""
        mock_response = MagicMock()
        mock_response.content = '''{
            "steps": [
                {
                    "step_id": "step_1",
                    "agent_name": "researcher",
                    "description": "A",
                    "dependencies": ["step_2"]
                },
                {
                    "step_id": "step_2",
                    "agent_name": "writer",
                    "description": "B",
                    "dependencies": ["step_1"]
                }
            ]
        }'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with pytest.raises(PlannerError, match="Invalid plan"):
            await planner.plan("Test task")

    @pytest.mark.asyncio
    async def test_plan_handles_markdown_code_block(
        self,
        planner: Planner,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that markdown code blocks are handled."""
        mock_response = MagicMock()
        mock_response.content = '''```json
{
    "steps": [
        {
            "step_id": "step_1",
            "agent_name": "researcher",
            "description": "Research",
            "dependencies": []
        }
    ]
}
```'''
        mock_llm.generate = AsyncMock(return_value=mock_response)

        plan = await planner.plan("Test task")

        assert len(plan.steps) == 1
