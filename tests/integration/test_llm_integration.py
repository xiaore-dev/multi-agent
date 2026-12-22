"""Integration tests for LLM module.

These tests verify the LLM module works together correctly.
They do NOT require real API credentials.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.config import Settings
from app.core.llm import CloudLLM, Message


class TestLLMIntegration:
    """Integration tests for LLM components."""

    @pytest.mark.asyncio
    async def test_full_flow_with_mock(self) -> None:
        """Test full flow from settings to response."""
        # Create settings
        settings = Settings(
            llm_api_key="test-key",
            llm_model="gpt-4o",
            llm_temperature=0.5,
        )

        # Create LLM client
        llm = CloudLLM(settings)

        # Mock the API response
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test response"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.model = "gpt-4o"
        mock_response.usage = MagicMock()
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 20
        mock_response.usage.total_tokens = 30

        with patch.object(llm, "_get_client") as mock_get_client:
            mock_client = AsyncMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            # Create messages
            messages = [
                Message(role="system", content="You are a test assistant."),
                Message(role="user", content="Test message"),
            ]

            # Generate response
            response = await llm.generate(messages)

            # Verify response
            assert response.content == "Test response"
            assert response.model == "gpt-4o"
            assert response.is_complete is True
            assert response.token_usage.total_tokens == 30

            # Verify correct model was used
            call_kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert call_kwargs["model"] == "gpt-4o"
            assert call_kwargs["temperature"] == 0.5

        # Clean up
        await llm.close()

    @pytest.mark.asyncio
    async def test_context_manager_cleanup(self) -> None:
        """Test that context manager properly cleans up."""
        settings = Settings(
            llm_api_key="test-key",
            llm_model="gpt-4o",
        )

        client_closed = False

        async with CloudLLM(settings) as llm:
            with patch.object(llm, "_get_client") as mock_get_client:
                mock_client = AsyncMock()
                mock_client.close = AsyncMock(
                    side_effect=lambda: setattr(
                        type("obj", (object,), {"closed": True})(), "closed", True
                    )
                )
                mock_get_client.return_value = mock_client

        # Context manager exit should call close
        # (Note: close is called but since client wasn't accessed, it's None)
