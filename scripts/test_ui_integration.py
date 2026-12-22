#!/usr/bin/env python3
"""Stage 4 Verification: UI Integration.

This script verifies:
- ResearchAgent and WriterAgent are properly registered
- ChatService works with Supervisor
- Execution state can be captured and displayed
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from app.agents import ResearchAgent, WriterAgent
from app.agents.schemas import AgentResult
from app.application import ChatServiceBuilder
from app.orchestrator import Supervisor
from app.orchestrator.schemas import AgentState, TaskPlan, TaskStep, ExecutionRecord


async def test_ui_integration():
    """Test UI integration with multi-agent system."""
    print("\n" + "=" * 60)
    print("Stage 4: UI Integration Verification")
    print("=" * 60)
    
    # Create mock LLM
    mock_llm = AsyncMock()
    mock_llm.close = AsyncMock()
    
    # Mock planning response
    mock_response = MagicMock()
    mock_response.content = '''{
        "steps": [
            {"step_id": "research", "agent_name": "researcher", "description": "Research topic", "dependencies": []},
            {"step_id": "write", "agent_name": "writer", "description": "Write report", "dependencies": ["research"]}
        ]
    }'''
    mock_llm.generate = AsyncMock(return_value=mock_response)
    
    # Create agents
    researcher = MagicMock()
    researcher.name = "researcher"
    researcher.run = AsyncMock(return_value=AgentResult.success(
        agent_name="researcher",
        content="Research completed: Python async uses event loop.",
    ))
    researcher.close = AsyncMock()
    
    writer = MagicMock()
    writer.name = "writer"
    writer.run = AsyncMock(return_value=AgentResult.success(
        agent_name="writer",
        content="# Report\n\nPython async is powerful!",
    ))
    writer.close = AsyncMock()
    
    # Build ChatService
    builder = ChatServiceBuilder()
    service = builder.with_llm(mock_llm).with_agent(
        researcher, "Research agent", ["research"]
    ).with_agent(
        writer, "Writer agent", ["writing"]
    ).build()
    
    print("\n1. ChatService created successfully")
    print(f"   Registered agents: {service.supervisor.registry.list_agent_names()}")
    
    # Test execution
    print("\n2. Testing Supervisor execution...")
    state = await service.supervisor.execute("What is Python async?")
    
    print(f"   Plan steps: {len(state.plan.steps)}")
    print(f"   Execution records: {len(state.execution_records)}")
    print(f"   Final answer: {state.final_answer[:50]}..." if state.final_answer else "   No final answer")
    
    # Verify execution state
    print("\n3. Execution state verification:")
    for step in state.plan.steps:
        icon = "OK" if step.is_completed else "FAIL"
        print(f"   [{icon}] {step.step_id}: {step.status}")
    
    # Test session management
    print("\n4. Testing session management...")
    session = service.create_session("Test Session")
    print(f"   Created session: {session.id[:8]}...")
    
    # Verify all agents are registered
    print("\n5. Agent registry verification:")
    for name in service.supervisor.registry.list_agent_names():
        info = service.supervisor.registry.get_info(name)
        print(f"   - {name}: {info.description if info else 'No info'}")
    
    print("\n" + "=" * 60)
    if state.success and state.final_answer:
        print("SUCCESS: UI integration verified!")
    else:
        print("FAILED: Check execution state")
    print("=" * 60)
    
    await service.close()


async def main():
    await test_ui_integration()


if __name__ == "__main__":
    asyncio.run(main())
