"""Tests for orchestrator module."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.orchestrator import (
    AgentNotFoundError,
    AgentInfo,
    AgentRegistry,
    OrchestratorResponse,
    RoutingDecision,
    Supervisor,
    Task,
    TaskPriority,
    TaskStatus,
    TaskRouter,
)


class TestTask:
    """Tests for Task."""

    def test_task_creation(self) -> None:
        """Test creating a task."""
        task = Task.create(description="Test task")

        assert task.id is not None
        assert task.description == "Test task"
        assert task.status == TaskStatus.PENDING
        assert task.priority == TaskPriority.NORMAL

    def test_task_with_priority(self) -> None:
        """Test creating task with priority."""
        task = Task.create(
            description="Urgent task",
            priority=TaskPriority.URGENT,
        )

        assert task.priority == TaskPriority.URGENT

    def test_task_properties(self) -> None:
        """Test task properties."""
        task = Task.create("Test")

        assert task.is_complete is False
        assert task.is_failed is False
        assert task.has_subtasks is False

        task.status = TaskStatus.COMPLETED
        assert task.is_complete is True

        task.status = TaskStatus.FAILED
        assert task.is_failed is True

    def test_task_with_subtasks(self) -> None:
        """Test task with subtasks."""
        task = Task.create("Main task")
        subtask = Task.create("Subtask")
        task.subtasks.append(subtask)

        assert task.has_subtasks is True


class TestAgentInfo:
    """Tests for AgentInfo."""

    def test_agent_info_creation(self) -> None:
        """Test creating agent info."""
        info = AgentInfo(
            name="test_agent",
            description="Test agent",
            capabilities=["chat", "math"],
        )

        assert info.name == "test_agent"
        assert "chat" in info.capabilities

    def test_can_handle(self) -> None:
        """Test capability check."""
        info = AgentInfo(
            name="test",
            description="",
            capabilities=["chat", "math"],
        )

        assert info.can_handle("chat") is True
        assert info.can_handle("code") is False


class TestRoutingDecision:
    """Tests for RoutingDecision."""

    def test_routing_decision(self) -> None:
        """Test routing decision."""
        decision = RoutingDecision(
            agent_name="agent1",
            reason="Best match",
            confidence=0.9,
        )

        assert decision.agent_name == "agent1"
        assert decision.is_confident is True

    def test_low_confidence(self) -> None:
        """Test low confidence decision."""
        decision = RoutingDecision(
            agent_name="agent1",
            reason="Fallback",
            confidence=0.5,
        )

        assert decision.is_confident is False


class TestAgentRegistry:
    """Tests for AgentRegistry."""

    @pytest.fixture
    def mock_agent(self) -> MagicMock:
        """Create mock agent."""
        agent = MagicMock()
        agent.name = "test_agent"
        agent.tools = MagicMock()
        agent.tools.list_tools = MagicMock(return_value=[])
        return agent

    def test_register_and_get(self, mock_agent: MagicMock) -> None:
        """Test registering and getting agents."""
        registry = AgentRegistry()
        registry.register(mock_agent, "Test agent", ["chat"])

        assert registry.get("test_agent") == mock_agent
        assert "test_agent" in registry

    def test_get_info(self, mock_agent: MagicMock) -> None:
        """Test getting agent info."""
        registry = AgentRegistry()
        registry.register(mock_agent, "Test agent", ["chat"])

        info = registry.get_info("test_agent")
        assert info is not None
        assert info.name == "test_agent"
        assert "chat" in info.capabilities

    def test_unregister(self, mock_agent: MagicMock) -> None:
        """Test unregistering agent."""
        registry = AgentRegistry()
        registry.register(mock_agent)

        result = registry.unregister("test_agent")
        assert result is True
        with pytest.raises(AgentNotFoundError):
            registry.get("test_agent")

    def test_find_by_capability(self, mock_agent: MagicMock) -> None:
        """Test finding agents by capability."""
        registry = AgentRegistry()
        registry.register(mock_agent, "Test", ["chat", "math"])

        agents = registry.find_by_capability("chat")
        assert len(agents) == 1
        assert agents[0].name == "test_agent"

    def test_list_agents(self, mock_agent: MagicMock) -> None:
        """Test listing agents."""
        registry = AgentRegistry()
        registry.register(mock_agent)

        agents = registry.list_agents()
        assert len(agents) == 1


class TestTaskRouter:
    """Tests for TaskRouter."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        return AsyncMock()

    @pytest.fixture
    def mock_agent(self) -> MagicMock:
        """Create mock agent."""
        agent = MagicMock()
        agent.name = "test_agent"
        agent.tools = MagicMock()
        agent.tools.list_tools = MagicMock(return_value=[])
        return agent

    @pytest.mark.asyncio
    async def test_route_single_agent(
        self,
        mock_llm: AsyncMock,
        mock_agent: MagicMock,
    ) -> None:
        """Test routing with single agent."""
        registry = AgentRegistry()
        registry.register(mock_agent, "Test agent")

        router = TaskRouter(mock_llm, registry)
        task = Task.create("Test task")

        decision = await router.route(task)

        assert decision.agent_name == "test_agent"
        assert decision.confidence == 1.0

    @pytest.mark.asyncio
    async def test_route_no_agents(self, mock_llm: AsyncMock) -> None:
        """Test routing with no agents."""
        registry = AgentRegistry()
        router = TaskRouter(mock_llm, registry)
        task = Task.create("Test task")

        decision = await router.route(task)

        assert decision.agent_name == ""
        assert decision.confidence == 0.0

    def test_route_by_capability(
        self,
        mock_llm: AsyncMock,
        mock_agent: MagicMock,
    ) -> None:
        """Test routing by explicit capability."""
        registry = AgentRegistry()
        registry.register(mock_agent, "Test", ["math"])

        router = TaskRouter(mock_llm, registry)
        task = Task.create("Calculate 2+2")

        decision = router.route_by_capability(task, "math")

        assert decision is not None
        assert decision.agent_name == "test_agent"


class TestSupervisor:
    """Tests for Supervisor."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        from unittest.mock import MagicMock
        llm = AsyncMock()
        llm.close = AsyncMock()
        # Create mock response with JSON plan
        mock_response = MagicMock()
        mock_response.content = '''{"steps": [{"step_id": "step_1", "agent_name": "test_agent", "description": "Execute task", "dependencies": []}]}'''
        llm.generate = AsyncMock(return_value=mock_response)
        return llm

    @pytest.fixture
    def mock_agent(self) -> MagicMock:
        """Create mock agent."""
        from app.agents.schemas import AgentResult

        agent = MagicMock()
        agent.name = "test_agent"
        agent.run = AsyncMock(return_value=AgentResult.success(
            agent_name="test_agent",
            content="Task completed",
        ))
        agent.close = AsyncMock()
        return agent

    def test_supervisor_creation(self, mock_llm: AsyncMock) -> None:
        """Test creating supervisor."""
        supervisor = Supervisor(mock_llm)

        assert supervisor.registry is not None
        assert len(supervisor.registry) == 0

    def test_register_agent(
        self,
        mock_llm: AsyncMock,
        mock_agent: MagicMock,
    ) -> None:
        """Test registering agent with supervisor."""
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(mock_agent, "Test agent", ["chat"])

        assert len(supervisor.registry) == 1
        assert "test_agent" in supervisor.registry

    @pytest.mark.asyncio
    async def test_execute(
        self,
        mock_llm: AsyncMock,
        mock_agent: MagicMock,
    ) -> None:
        """Test executing task."""
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(mock_agent)

        task = Task.create("Test task")
        state = await supervisor.execute(task)

        assert state.success is True
        assert state.content == "Task completed"
        assert state.agent_used == "test_agent"

    @pytest.mark.asyncio
    async def test_execute_no_agents(self, mock_llm: AsyncMock) -> None:
        """Test executing with no agents."""
        from app.orchestrator.supervisor import SupervisorError
        supervisor = Supervisor(mock_llm)

        task = Task.create("Test task")
        with pytest.raises(SupervisorError) as exc_info:
            await supervisor.execute(task)
        
        assert "No agents registered" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_llm: AsyncMock) -> None:
        """Test async context manager."""
        async with Supervisor(mock_llm) as supervisor:
            assert supervisor is not None

        mock_llm.close.assert_called_once()

    @pytest.mark.skip(reason="execute_parallel is a future feature, Stage 2 uses sequential execution")
    @pytest.mark.asyncio
    async def test_parallel_execution(
        self,
        mock_llm: AsyncMock,
        mock_agent: MagicMock,
    ) -> None:
        """Test parallel task execution."""
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(mock_agent)

        tasks = [
            Task.create("Task 1"),
            Task.create("Task 2"),
        ]

        responses = await supervisor.execute_parallel(tasks)

        assert len(responses) == 2
        assert all(r.success for r in responses)
