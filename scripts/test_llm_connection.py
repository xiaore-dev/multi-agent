#!/usr/bin/env python3
"""Test LLM connection with real API.

This script tests the LLM connection using real API credentials.
It should be run manually and is not part of the automated test suite.

Usage:
    cd agent-hub
    uv run python scripts/test_llm_connection.py
"""

import asyncio
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import clear_settings_cache, get_settings
from app.core.llm import CloudLLM, Message


async def test_connection() -> None:
    """Test LLM connection and print response."""
    print("=" * 60)
    print("AgentHub - LLM Connection Test")
    print("=" * 60)

    # Load settings
    try:
        clear_settings_cache()
        settings = get_settings()
        print(f"\nConfiguration loaded:")
        print(f"  Model: {settings.llm_model}")
        print(f"  Base URL: {settings.llm_base_url}")
        print(f"  Temperature: {settings.llm_temperature}")
        print(f"  Timeout: {settings.llm_timeout}s")
        print(f"  Max Retries: {settings.llm_max_retries}")
        print(f"  API Key: {'*' * 8}...{settings.api_key[-4:]}")
    except Exception as e:
        print(f"\nError loading configuration: {e}")
        print("\nPlease ensure you have a valid .env file with:")
        print("  LLM_API_KEY=your-api-key")
        print("  LLM_MODEL=model-name")
        sys.exit(1)

    # Create LLM client
    llm = CloudLLM(settings)

    try:
        print("\n" + "-" * 60)
        print("Sending test message to LLM...")
        print("-" * 60)

        messages = [
            Message(role="system", content="You are a helpful assistant."),
            Message(role="user", content="Say 'Hello, AgentHub!' and nothing else."),
        ]

        response = await llm.generate(messages)

        print("\nResponse received:")
        print(f"  Content: {response.content}")
        print(f"  Model: {response.model}")
        print(f"  Finish Reason: {response.finish_reason}")

        if response.token_usage:
            print(f"\nToken Usage:")
            print(f"  Prompt Tokens: {response.token_usage.prompt_tokens}")
            print(f"  Completion Tokens: {response.token_usage.completion_tokens}")
            print(f"  Total Tokens: {response.token_usage.total_tokens}")

        print("\n" + "=" * 60)
        print("SUCCESS: LLM connection test passed!")
        print("=" * 60)

    except Exception as e:
        print(f"\nERROR: LLM connection test failed!")
        print(f"  {type(e).__name__}: {e}")
        sys.exit(1)

    finally:
        await llm.close()
        print("\nResources cleaned up.")


if __name__ == "__main__":
    asyncio.run(test_connection())
