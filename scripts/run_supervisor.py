#!/usr/bin/env python3
"""Stage 2 Verification: Run Supervisor with real LLM.

This script demonstrates the complete multi-agent execution flow:
    User Task -> Supervisor -> Planner -> ResearchAgent -> WriterAgent -> Final Report

Usage:
    uv run python scripts/run_supervisor.py
"""

import asyncio
import logging

from app.core.config import get_settings
from app.core.llm import CloudLLM
from app.agents.researcher import ResearchAgent
from app.agents.writer import WriterAgent
from app.orchestrator.supervisor import Supervisor


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    """Run Supervisor verification."""
    print("=" * 60)
    print("AgentHub - Stage 2 Verification")
    print("=" * 60)
    
    # Load configuration
    settings = get_settings()
    print(f"\nConfiguration loaded:")
    print(f"  Model: {settings.llm_model}")
    print(f"  Base URL: {settings.llm_base_url}")
    print(f"  Temperature: {settings.llm_temperature}")
    print(f"  API Key: {settings.llm_api_key.get_secret_value()[:8]}...{settings.llm_api_key.get_secret_value()[-3:]}")
    
    # Create LLM client
    llm = CloudLLM(settings)
    
    # Create agents
    researcher = ResearchAgent(llm)
    writer = WriterAgent(llm)
    
    # Create Supervisor and register agents
    async with Supervisor(llm) as supervisor:
        supervisor.register_agent(researcher, "Research technical topics")
        supervisor.register_agent(writer, "Write formatted reports")
        
        print("\n" + "-" * 60)
        print("Registered Agents:")
        print("-" * 60)
        for name in supervisor.registry.list_agent_names():
            info = supervisor.registry.get_info(name)
            print(f"  - {name}: {info.description if info else 'No description'}")
        
        # Define the test task
        task = "帮我研究 Python 异步编程，分析核心原理，并生成适合初学者的学习报告。"
        
        print("\n" + "-" * 60)
        print("Executing Task:")
        print("-" * 60)
        print(f"  {task}")
        print()
        
        # Execute task
        state = await supervisor.execute(task)
        
        print("\n" + "=" * 60)
        print("Execution Results")
        print("=" * 60)
        
        # Show plan
        if state.plan:
            print(f"\nPlan ID: {state.plan.plan_id}")
            print(f"Steps: {len(state.plan.steps)}")
            for step in state.plan.steps:
                status_icon = "✓" if step.is_completed else "✗" if step.is_failed else "○"
                print(f"  {status_icon} {step.step_id}: {step.agent_name} - {step.description}")
                if step.dependencies:
                    print(f"      Dependencies: {step.dependencies}")
        
        # Show execution records
        print("\nExecution Records:")
        for record in state.execution_records:
            status_icon = "✓" if record.status == "success" else "✗"
            print(f"  {status_icon} {record.step_id} ({record.agent_name}): {record.status}")
            if record.error:
                print(f"      Error: {record.error}")
        
        # Show final answer
        print("\n" + "-" * 60)
        print("Final Answer:")
        print("-" * 60)
        if state.final_answer:
            print(state.final_answer[:500] + "..." if len(state.final_answer) > 500 else state.final_answer)
        else:
            print("No final answer generated.")
        
        # Summary
        print("\n" + "=" * 60)
        if state.success:
            print("SUCCESS: Task completed successfully!")
        else:
            print("FAILED: Task execution failed.")
            if state.has_failures():
                for record in state.get_failed_steps():
                    print(f"  - {record.step_id}: {record.error}")
        print("=" * 60)
    
    # Cleanup
    await researcher.close()
    await writer.close()
    print("\nResources cleaned up.")


if __name__ == "__main__":
    asyncio.run(main())
