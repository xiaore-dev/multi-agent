"""Tests for LLM client."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.config import Settings
from app.core.llm import CloudLLM, EmptyResponseError, LLMError, Message


class TestMessage:
    """Tests for Message class."""

    def test_message_creation(self) -> None:
        """Test creating a message."""
        msg = Message(role="user", content="Hello")

        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_message_to_dict(self) -> None:
        """Test converting message to dictionary."""
        msg = Message(role="system", content="You are helpful.")

        result = msg.to_dict()

        assert result == {"role": "system", "content": "You are helpful."}


class TestCloudLLM:
    """Tests for CloudLLM class."""

    @pytest.fixture
    def mock_settings(self) -> Settings:
        """Create mock settings for testing."""
        return Settings(
            llm_api_key="test-api-key",
            llm_model="gpt-4o",
            llm_base_url="https://api.test.com/v1",
            llm_temperature=0.7,
            llm_timeout=30,
            llm_max_retries=3,
        )

    @pytest.fixture
    def mock_response(self) -> MagicMock:
        """Create a mock LLM response."""
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = "Hello, I am your assistant."
        response.choices[0].finish_reason = "stop"
        response.model = "gpt-4o"
        response.usage = MagicMock()
        response.usage.prompt_tokens = 10
        response.usage.completion_tokens = 5
        response.usage.total_tokens = 15
        return response

    @pytest.mark.asyncio
    async def test_generate_success(
        self,
        mock_settings: Settings,
        mock_response: MagicMock,
    ) -> None:
        """Test successful response generation."""
        llm = CloudLLM(mock_settings)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            messages = [
                Message(role="system", content="You are helpful."),
                Message(role="user", content="Hello"),
            ]

            response = await llm.generate(messages)

            assert response.content == "Hello, I am your assistant."
            assert response.model == "gpt-4o"
            assert response.finish_reason == "stop"
            assert response.token_usage is not None
            assert response.token_usage.prompt_tokens == 10
            assert response.token_usage.completion_tokens == 5
            assert response.token_usage.total_tokens == 15
            assert response.is_complete is True

        await llm.close()

    @pytest.mark.asyncio
    async def test_generate_empty_choices(self, mock_settings: Settings) -> None:
        """Test handling of response with no choices."""
        llm = CloudLLM(mock_settings)

        # Mock response with no choices
        mock_response = MagicMock()
        mock_response.choices = []

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            messages = [Message(role="user", content="Hello")]

            with pytest.raises(EmptyResponseError, match="empty response"):
                await llm.generate(messages)

        await llm.close()

    @pytest.mark.asyncio
    async def test_generate_none_content(self, mock_settings: Settings) -> None:
        """Test handling of None content in response."""
        llm = CloudLLM(mock_settings)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None
        mock_response.choices[0].finish_reason = "stop"
        mock_response.model = "gpt-4o"
        mock_response.usage = None

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            messages = [Message(role="user", content="Hello")]

            # Now returns empty string instead of raising exception
            response = await llm.generate(messages)
            assert response.content == ""

        await llm.close()

    @pytest.mark.asyncio
    async def test_generate_temperature_override(
        self,
        mock_settings: Settings,
        mock_response: MagicMock,
    ) -> None:
        """Test temperature override in generate call."""
        llm = CloudLLM(mock_settings)

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            messages = [Message(role="user", content="Hello")]

            await llm.generate(messages, temperature=0.3)

            # Verify temperature was passed correctly
            call_kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert call_kwargs["temperature"] == 0.3

        await llm.close()

    @pytest.mark.asyncio
    async def test_generate_no_token_usage(self, mock_settings: Settings) -> None:
        """Test response without token usage."""
        llm = CloudLLM(mock_settings)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.model = "gpt-4o"
        mock_response.usage = None

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            messages = [Message(role="user", content="Hello")]

            response = await llm.generate(messages)

            assert response.token_usage is None

        await llm.close()

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_settings: Settings, mock_response: MagicMock) -> None:
        """Test async context manager usage."""
        async with CloudLLM(mock_settings) as llm:
            with patch.object(llm, "_get_client") as mock_get_client:
                mock_client = AsyncMock()
                mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
                mock_get_client.return_value = mock_client

                messages = [Message(role="user", content="Hello")]
                response = await llm.generate(messages)

                assert response.content == "Hello, I am your assistant."

    @pytest.mark.asyncio
    async def test_generate_with_tools(
        self,
        mock_settings: Settings,
    ) -> None:
        """Test generating with tools."""
        llm = CloudLLM(mock_settings)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "I'll help you with that."
        mock_response.choices[0].finish_reason = "tool_calls"
        mock_response.model = "gpt-4o"
        mock_response.usage = None

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            messages = [Message(role="user", content="Hello")]
            tools = [{"type": "function", "function": {"name": "test", "parameters": {}}}]

            response = await llm.generate(messages, tools=tools)

            # Verify tools were passed
            call_kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert "tools" in call_kwargs
            assert call_kwargs["tool_choice"] == "auto"

        await llm.close()
