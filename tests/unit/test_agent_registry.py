"""Tests for AgentRegistry."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.orchestrator.agent_registry import (
    AgentRegistry,
    AgentNotFoundError,
    AgentAlreadyRegisteredError,
)


class TestAgentRegistry:
    """Tests for AgentRegistry."""

    @pytest.fixture
    def registry(self) -> AgentRegistry:
        """Create empty registry."""
        return AgentRegistry()

    @pytest.fixture
    def mock_simple_agent(self) -> MagicMock:
        """Create mock SimpleBaseAgent."""
        agent = MagicMock()
        agent.name = "researcher"
        # SimpleBaseAgent doesn't have tools
        return agent

    @pytest.fixture
    def mock_agent_with_tools(self) -> MagicMock:
        """Create mock agent with tools."""
        agent = MagicMock()
        agent.name = "tool_agent"
        agent.tools = MagicMock()
        agent.tools.list_tools = MagicMock(return_value=[])
        return agent

    def test_empty_registry(self, registry: AgentRegistry) -> None:
        """Test empty registry."""
        assert len(registry) == 0
        assert registry.list_agents() == []
        assert registry.list_agent_names() == []

    def test_register_agent(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test registering an agent."""
        registry.register(mock_simple_agent, description="Research agent")

        assert len(registry) == 1
        assert "researcher" in registry
        assert registry.has_agent("researcher")

    def test_get_agent(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test getting a registered agent."""
        registry.register(mock_simple_agent)

        agent = registry.get("researcher")
        assert agent is mock_simple_agent

    def test_get_nonexistent_agent_raises(self, registry: AgentRegistry) -> None:
        """Test getting non-existent agent raises clear error."""
        with pytest.raises(AgentNotFoundError) as exc_info:
            registry.get("nonexistent")

        error_msg = str(exc_info.value)
        assert "nonexistent" in error_msg
        assert "not found" in error_msg
        assert "Available agents" in error_msg

    def test_get_shows_available_agents(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test error message shows available agents."""
        registry.register(mock_simple_agent)

        with pytest.raises(AgentNotFoundError) as exc_info:
            registry.get("wrong_name")

        error_msg = str(exc_info.value)
        assert "researcher" in error_msg

    def test_duplicate_registration_raises(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test that duplicate registration raises error."""
        registry.register(mock_simple_agent)

        with pytest.raises(AgentAlreadyRegisteredError) as exc_info:
            registry.register(mock_simple_agent)

        error_msg = str(exc_info.value)
        assert "already registered" in error_msg
        assert "researcher" in error_msg

    def test_unregister(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test unregistering an agent."""
        registry.register(mock_simple_agent)

        result = registry.unregister("researcher")
        assert result is True
        assert len(registry) == 0
        assert "researcher" not in registry

    def test_unregister_nonexistent(self, registry: AgentRegistry) -> None:
        """Test unregistering non-existent agent returns False."""
        result = registry.unregister("nonexistent")
        assert result is False

    def test_list_agents(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test listing agents."""
        registry.register(mock_simple_agent, description="Research", capabilities=["research"])

        agents = registry.list_agents()
        assert len(agents) == 1
        assert agents[0].name == "researcher"
        assert agents[0].description == "Research"
        assert "research" in agents[0].capabilities

    def test_list_agent_names(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test listing agent names."""
        registry.register(mock_simple_agent)

        names = registry.list_agent_names()
        assert names == ["researcher"]

    def test_agent_with_tools(
        self,
        registry: AgentRegistry,
        mock_agent_with_tools: MagicMock,
    ) -> None:
        """Test registering agent with tools."""
        # Mock tool
        tool = MagicMock()
        tool.name = "search"
        mock_agent_with_tools.tools.list_tools.return_value = [tool]

        registry.register(mock_agent_with_tools)

        info = registry.get_info("tool_agent")
        assert info is not None
        assert "search" in info.tools

    def test_multiple_agents(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test registering multiple agents."""
        agent2 = MagicMock()
        agent2.name = "writer"

        registry.register(mock_simple_agent)
        registry.register(agent2)

        assert len(registry) == 2
        assert registry.list_agent_names() == ["researcher", "writer"]

    def test_find_by_capability(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test finding agents by capability."""
        registry.register(mock_simple_agent, capabilities=["research", "analysis"])

        agents = registry.find_by_capability("research")
        assert len(agents) == 1
        assert agents[0].name == "researcher"

        agents = registry.find_by_capability("writing")
        assert len(agents) == 0

    def test_has_agent(
        self,
        registry: AgentRegistry,
        mock_simple_agent: MagicMock,
    ) -> None:
        """Test has_agent method."""
        assert registry.has_agent("researcher") is False

        registry.register(mock_simple_agent)
        assert registry.has_agent("researcher") is True
        assert registry.has_agent("other") is False
