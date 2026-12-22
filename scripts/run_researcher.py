#!/usr/bin/env python3
"""Run ResearchAgent independently.

Usage:
    cd agent-hub
    uv run python scripts/run_researcher.py
    
Or with custom task:
    uv run python scripts/run_researcher.py "What is Python?"
"""

import asyncio
import sys

from app.core.config import clear_settings_cache, get_settings
from app.core.llm import CloudLLM
from app.agents.researcher import ResearchAgent


async def main(task: str) -> None:
    """Run ResearchAgent with a task.
    
    Args:
        task: Research task to execute.
    """
    print("=" * 60)
    print("AgentHub - ResearchAgent")
    print("=" * 60)
    
    # 1. Load configuration
    print("\n[1/5] Loading configuration...")
    clear_settings_cache()
    settings = get_settings()
    print(f"  Model: {settings.llm_model}")
    print(f"  Base URL: {settings.llm_base_url}")
    print(f"  API Key: {'*' * 8}...{settings.api_key[-4:]}")
    
    # 2. Initialize LLM
    print("\n[2/5] Initializing LLM client...")
    llm = CloudLLM(settings)
    print("  LLM client created")
    
    # 3. Create ResearchAgent
    print("\n[3/5] Creating ResearchAgent...")
    agent = ResearchAgent(llm=llm, name="researcher")
    print(f"  Agent: {agent.name}")
    
    try:
        # 4. Execute task
        print("\n[4/5] Executing task...")
        print(f"  Task: {task[:100]}{'...' if len(task) > 100 else ''}")
        print()
        
        result = await agent.run(task)
        
        # 5. Output result
        print("=" * 60)
        print("Result")
        print("=" * 60)
        print(f"Agent: {result.agent_name}")
        print(f"Status: {result.status}")
        
        if result.is_success:
            print(f"\nContent:\n{result.content}")
        else:
            print(f"\nError: {result.error}")
        
        print("\n" + "=" * 60)
        
    finally:
        # Close LLM client
        print("\n[5/5] Closing resources...")
        await agent.close()
        print("  Resources released")
        print("\nDone!")


if __name__ == "__main__":
    # Get task from command line or use default
    if len(sys.argv) > 1:
        task = " ".join(sys.argv[1:])
    else:
        task = "Explain what Python is and why it's popular."
    
    asyncio.run(main(task))
