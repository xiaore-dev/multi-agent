"""Tests for SimpleBaseAgent."""

import pytest
from abc import ABC
from unittest.mock import AsyncMock, MagicMock

from app.agents.base import SimpleBaseAgent
from app.agents.schemas import AgentResult


class ConcreteAgent(SimpleBaseAgent):
    """Concrete implementation for testing."""
    
    async def run(self, task: str) -> AgentResult:
        """Simple implementation for testing."""
        if not task:
            return AgentResult.fail(self.name, "Empty task")
        return AgentResult.success(self.name, f"Processed: {task}")


class TestSimpleBaseAgent:
    """Tests for SimpleBaseAgent."""
    
    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        return AsyncMock()
    
    @pytest.fixture
    def agent(self, mock_llm: AsyncMock) -> ConcreteAgent:
        """Create concrete agent for testing."""
        return ConcreteAgent(name="test_agent", llm=mock_llm)
    
    def test_is_abstract(self) -> None:
        """Test that SimpleBaseAgent is abstract."""
        assert issubclass(SimpleBaseAgent, ABC)
    
    def test_cannot_instantiate_directly(self) -> None:
        """Test that SimpleBaseAgent cannot be instantiated directly."""
        mock_llm = AsyncMock()
        with pytest.raises(TypeError):
            SimpleBaseAgent(name="test", llm=mock_llm)  # type: ignore
    
    def test_agent_creation(self, agent: ConcreteAgent) -> None:
        """Test creating an agent."""
        assert agent.name == "test_agent"
        assert agent._llm is not None
    
    @pytest.mark.asyncio
    async def test_run_returns_agent_result(self, agent: ConcreteAgent) -> None:
        """Test that run returns AgentResult."""
        result = await agent.run("Test task")
        
        assert isinstance(result, AgentResult)
        assert result.agent_name == "test_agent"
        assert result.is_success
    
    @pytest.mark.asyncio
    async def test_run_with_empty_task(self, agent: ConcreteAgent) -> None:
        """Test run with empty task."""
        result = await agent.run("")
        
        assert result.is_failed
        assert result.error == "Empty task"
    
    @pytest.mark.asyncio
    async def test_close(self, agent: ConcreteAgent, mock_llm: AsyncMock) -> None:
        """Test close releases LLM resources."""
        mock_llm.close = AsyncMock()
        
        await agent.close()
        
        mock_llm.close.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_context_manager(self, mock_llm: AsyncMock) -> None:
        """Test async context manager."""
        mock_llm.close = AsyncMock()
        
        async with ConcreteAgent(name="test", llm=mock_llm) as agent:
            result = await agent.run("Test")
            assert result.is_success
        
        mock_llm.close.assert_called_once()
    
    def test_subclass_must_implement_run(self) -> None:
        """Test that subclass must implement run method."""
        # This should raise TypeError because run is abstract
        class IncompleteAgent(SimpleBaseAgent):
            pass
        
        mock_llm = AsyncMock()
        with pytest.raises(TypeError):
            IncompleteAgent(name="test", llm=mock_llm)  # type: ignore
    
    @pytest.mark.asyncio
    async def test_llm_not_called_directly_by_base(self, agent: ConcreteAgent, mock_llm: AsyncMock) -> None:
        """Test that base class doesn't call LLM directly.
        
        The subclass is responsible for calling LLM.
        """
        await agent.run("Test task")
        
        # mock_llm.generate should not be called by SimpleBaseAgent
        # (it's only called if the subclass uses it)
        mock_llm.generate.assert_not_called()
