"""Integration tests for ResearchAgent with real LLM.

These tests require actual API credentials and should be run separately.

Run with:
    uv run pytest tests/integration/test_researcher_llm.py -v -m integration
    
Or set environment variable:
    REAL_LLM_TEST=1 uv run pytest tests/integration/test_researcher_llm.py -v
"""

import os
import pytest

from app.core.config import get_settings, clear_settings_cache
from app.core.llm import CloudLLM
from app.agents.researcher import ResearchAgent
from app.agents.schemas import AgentResult


# Skip all tests in this file unless explicitly enabled
pytestmark = pytest.mark.skipif(
    os.environ.get("REAL_LLM_TEST") != "1",
    reason="Set REAL_LLM_TEST=1 to run real LLM integration tests",
)


@pytest.fixture
def llm():
    """Create real LLM client."""
    clear_settings_cache()
    settings = get_settings()
    return CloudLLM(settings)


@pytest.fixture
def agent(llm):
    """Create ResearchAgent with real LLM."""
    return ResearchAgent(llm=llm)


class TestResearchAgentRealLLM:
    """Tests with real LLM API."""

    @pytest.mark.asyncio
    async def test_simple_question(self, agent: ResearchAgent) -> None:
        """Test asking a simple question."""
        result = await agent.run("What is 2 + 2?")

        assert result.is_success
        assert result.agent_name == "researcher"
        assert result.content
        assert len(result.content) > 0
        # Should contain the answer
        assert "4" in result.content

    @pytest.mark.asyncio
    async def test_technical_question(self, agent: ResearchAgent) -> None:
        """Test asking a technical question."""
        result = await agent.run("What is Python?")

        assert result.is_success
        assert result.content
        assert "python" in result.content.lower()

    @pytest.mark.asyncio
    async def test_agent_closes_properly(self, llm: CloudLLM) -> None:
        """Test that agent closes LLM properly."""
        async with ResearchAgent(llm=llm) as agent:
            result = await agent.run("Hello")
            assert result.is_success

    @pytest.mark.asyncio
    async def test_result_structure(self, agent: ResearchAgent) -> None:
        """Test that result has correct structure."""
        result = await agent.run("Say 'test'")

        assert isinstance(result, AgentResult)
        assert result.agent_name == "researcher"
        assert result.status in ("success", "failed", "partial")
        if result.is_success:
            assert result.content
            assert result.error is None
        elif result.is_failed:
            assert result.error
