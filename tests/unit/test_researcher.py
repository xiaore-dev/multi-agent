"""Tests for ResearchAgent."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.researcher import ResearchAgent
from app.agents.schemas import AgentResult
from app.core.llm import LLMResponse


class TestResearchAgent:
    """Tests for ResearchAgent."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        llm = AsyncMock()
        llm.close = AsyncMock()
        return llm

    @pytest.fixture
    def mock_response(self) -> MagicMock:
        """Create mock LLM response."""
        response = MagicMock(spec=LLMResponse)
        response.content = "Python 是一种高级编程语言。"
        response.model = "test-model"
        response.token_usage = MagicMock(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        )
        response.finish_reason = "stop"
        return response

    @pytest.fixture
    def agent(self, mock_llm: AsyncMock) -> ResearchAgent:
        """Create ResearchAgent for testing."""
        return ResearchAgent(llm=mock_llm)

    def test_agent_name(self, agent: ResearchAgent) -> None:
        """Test agent default name."""
        assert agent.name == "researcher"

    def test_custom_agent_name(self, mock_llm: AsyncMock) -> None:
        """Test agent with custom name."""
        agent = ResearchAgent(llm=mock_llm, name="custom_researcher")
        assert agent.name == "custom_researcher"

    def test_system_prompt_loaded(self, agent: ResearchAgent) -> None:
        """Test that system prompt is loaded."""
        assert agent._system_prompt
        # 中文提示词检查
        assert "技术研究员" in agent._system_prompt

    @pytest.mark.asyncio
    async def test_run_success(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
        mock_response: MagicMock,
    ) -> None:
        """Test successful research execution."""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        result = await agent.run("Python 是什么?")

        assert result.is_success
        assert result.agent_name == "researcher"
        assert result.content == "Python 是一种高级编程语言。"

        # Verify LLM was called with correct messages
        mock_llm.generate.assert_called_once()
        call_args = mock_llm.generate.call_args[0][0]
        assert len(call_args) == 2
        assert call_args[0].role == "system"
        assert call_args[1].role == "user"
        assert call_args[1].content == "Python 是什么?"

    @pytest.mark.asyncio
    async def test_run_empty_task(self, agent: ResearchAgent) -> None:
        """Test handling empty task."""
        result = await agent.run("")

        assert result.is_failed
        assert "空" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_whitespace_task(self, agent: ResearchAgent) -> None:
        """Test handling whitespace-only task."""
        result = await agent.run("   ")

        assert result.is_failed
        assert "空" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_llm_exception(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test handling LLM exception."""
        mock_llm.generate = AsyncMock(side_effect=Exception("Connection timeout"))

        result = await agent.run("测试问题")

        assert result.is_failed
        assert "timeout" in result.error.lower()

    @pytest.mark.asyncio
    async def test_run_empty_content_response(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test handling empty content in LLM response."""
        mock_response = MagicMock(spec=LLMResponse)
        mock_response.content = ""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        result = await agent.run("测试问题")

        assert result.is_failed
        assert "未能" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_whitespace_content_response(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test handling whitespace-only content."""
        mock_response = MagicMock(spec=LLMResponse)
        mock_response.content = "   "
        mock_llm.generate = AsyncMock(return_value=mock_response)

        result = await agent.run("测试问题")

        assert result.is_failed

    @pytest.mark.asyncio
    async def test_correctly_extracts_content(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that agent correctly extracts content from LLMResponse."""
        mock_response = MagicMock(spec=LLMResponse)
        mock_response.content = "预期内容"
        mock_response.model = "test-model"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        result = await agent.run("测试")

        # Verify content is extracted, not the whole response object
        assert result.content == "预期内容"
        assert result.content != str(mock_response)

    @pytest.mark.asyncio
    async def test_sanitizes_api_key_error(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that API key errors are sanitized."""
        mock_llm.generate = AsyncMock(
            side_effect=Exception("Invalid api_key provided")
        )

        result = await agent.run("测试")

        assert result.is_failed
        assert "api_key" not in result.error.lower()

    @pytest.mark.asyncio
    async def test_sanitizes_traceback_error(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that traceback errors are sanitized."""
        mock_llm.generate = AsyncMock(
            side_effect=Exception("Traceback (most recent call last)")
        )

        result = await agent.run("测试")

        assert result.is_failed
        assert "traceback" not in result.error.lower()

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_llm: AsyncMock, mock_response: MagicMock) -> None:
        """Test async context manager."""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        async with ResearchAgent(llm=mock_llm) as agent:
            result = await agent.run("测试")
            assert result.is_success

        mock_llm.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_build_messages_structure(
        self,
        agent: ResearchAgent,
    ) -> None:
        """Test that messages are built correctly."""
        messages = agent._build_messages("测试问题")

        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert messages[1].content == "测试问题"

    @pytest.mark.asyncio
    async def test_long_error_truncated(
        self,
        agent: ResearchAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that long error messages are truncated."""
        long_error = "x" * 300
        mock_llm.generate = AsyncMock(side_effect=Exception(long_error))

        result = await agent.run("测试")

        assert len(result.error) < 300
        assert result.error.endswith("...")
