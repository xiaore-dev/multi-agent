"""Tests for WriterAgent."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.agents.writer import WriterAgent
from app.agents.schemas import AgentResult
from app.core.llm import LLMResponse


class TestWriterAgent:
    """Tests for WriterAgent."""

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
        response.content = "# Python 报告\n\nPython 是一门优秀的编程语言。"
        response.model = "test-model"
        response.token_usage = MagicMock(
            prompt_tokens=50,
            completion_tokens=100,
            total_tokens=150,
        )
        response.finish_reason = "stop"
        return response

    @pytest.fixture
    def agent(self, mock_llm: AsyncMock) -> WriterAgent:
        """Create WriterAgent for testing."""
        return WriterAgent(llm=mock_llm)

    def test_agent_name(self, agent: WriterAgent) -> None:
        """Test agent default name."""
        assert agent.name == "writer"

    def test_custom_agent_name(self, mock_llm: AsyncMock) -> None:
        """Test agent with custom name."""
        agent = WriterAgent(llm=mock_llm, name="report_writer")
        assert agent.name == "report_writer"

    def test_system_prompt_loaded(self, agent: WriterAgent) -> None:
        """Test that system prompt is loaded."""
        assert agent._system_prompt
        # 中文提示词检查
        assert "撰写师" in agent._system_prompt

    @pytest.mark.asyncio
    async def test_run_success(
        self,
        agent: WriterAgent,
        mock_llm: AsyncMock,
        mock_response: MagicMock,
    ) -> None:
        """Test successful writing execution."""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        research_result = "Python 是一种高级编程语言。"
        result = await agent.run(f"根据以下内容撰写报告: {research_result}")

        assert result.is_success
        assert result.agent_name == "writer"
        assert "Python" in result.content

    @pytest.mark.asyncio
    async def test_run_empty_task(self, agent: WriterAgent) -> None:
        """Test handling empty task."""
        result = await agent.run("")

        assert result.is_failed
        assert "空" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_whitespace_task(self, agent: WriterAgent) -> None:
        """Test handling whitespace-only task."""
        result = await agent.run("   ")

        assert result.is_failed
        assert "空" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_llm_exception(
        self,
        agent: WriterAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test handling LLM exception."""
        mock_llm.generate = AsyncMock(side_effect=Exception("Connection error"))

        result = await agent.run("撰写报告")

        assert result.is_failed
        assert "error" in result.error.lower()

    @pytest.mark.asyncio
    async def test_run_empty_content_response(
        self,
        agent: WriterAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test handling empty content in LLM response."""
        mock_response = MagicMock(spec=LLMResponse)
        mock_response.content = ""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        result = await agent.run("撰写报告")

        assert result.is_failed
        assert "未能" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_sanitizes_api_key_error(
        self,
        agent: WriterAgent,
        mock_llm: AsyncMock,
    ) -> None:
        """Test that API key errors are sanitized."""
        mock_llm.generate = AsyncMock(
            side_effect=Exception("Invalid api_key")
        )

        result = await agent.run("撰写报告")

        assert result.is_failed
        assert "api_key" not in result.error.lower()

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_llm: AsyncMock, mock_response: MagicMock) -> None:
        """Test async context manager."""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        async with WriterAgent(llm=mock_llm) as agent:
            result = await agent.run("撰写报告")
            assert result.is_success

        mock_llm.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_build_messages_structure(
        self,
        agent: WriterAgent,
    ) -> None:
        """Test that messages are built correctly."""
        messages = agent._build_messages("撰写关于 Python 的报告")

        assert len(messages) == 2
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert "Python" in messages[1].content

    @pytest.mark.asyncio
    async def test_with_research_context(
        self,
        agent: WriterAgent,
        mock_llm: AsyncMock,
        mock_response: MagicMock,
    ) -> None:
        """Test writing with research context."""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        research = """
        研究发现:
        1. Python 很流行
        2. 易于学习
        3. 用途广泛
        """
        
        result = await agent.run(f"根据以下内容撰写报告:\n{research}")

        assert result.is_success
