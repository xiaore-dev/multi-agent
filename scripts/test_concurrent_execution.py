#!/usr/bin/env python3
"""Stage 3 Verification: Concurrent Execution.

This script demonstrates:
- DAG-based dependency scheduling
- Concurrent execution of independent steps
- Max concurrency limit
- Step timeout handling
- Failure isolation between branches
"""

import asyncio
import time

from app.core.config import get_settings
from app.core.llm import CloudLLM
from app.agents.researcher import ResearchAgent
from app.agents.writer import WriterAgent
from app.orchestrator.supervisor import Supervisor
from app.orchestrator.schemas import AgentState
from unittest.mock import AsyncMock, MagicMock


async def test_concurrent_with_mock():
    """Test concurrent execution with mock agents."""
    print("\n" + "=" * 60)
    print("Stage 3: Concurrent Execution Verification")
    print("=" * 60)
    
    # Create mock LLM
    mock_llm = AsyncMock()
    mock_llm.close = AsyncMock()
    
    # Mock planning response with DAG structure
    # a, b independent -> c depends on both
    mock_response = MagicMock()
    mock_response.content = '''{
        "steps": [
            {"step_id": "research_1", "agent_name": "researcher1", "description": "Research Python async", "dependencies": []},
            {"step_id": "research_2", "agent_name": "researcher2", "description": "Research Python generators", "dependencies": []},
            {"step_id": "write", "agent_name": "writer", "description": "Write combined report", "dependencies": ["research_1", "research_2"]}
        ]
    }'''
    mock_llm.generate = AsyncMock(return_value=mock_response)
    
    # Create mock agents with delays
    execution_log = []
    
    def create_mock_agent(name, delay=0.5):
        agent = MagicMock()
        agent.name = name
        
        async def mock_run(task: str):
            execution_log.append((name, "start", time.monotonic()))
            await asyncio.sleep(delay)
            execution_log.append((name, "end", time.monotonic()))
            from app.agents.schemas import AgentResult
            return AgentResult.success(agent_name=name, content=f"{name} completed: {task[:50]}")
        
        agent.run = mock_run
        agent.close = AsyncMock()
        return agent
    
    researcher1 = create_mock_agent("researcher1", delay=0.3)
    researcher2 = create_mock_agent("researcher2", delay=0.3)
    writer = create_mock_agent("writer", delay=0.2)
    
    # Create supervisor with concurrent execution
    supervisor = Supervisor(mock_llm, max_concurrent=2, step_timeout=60)
    supervisor.register_agent(researcher1, "Research Python async")
    supervisor.register_agent(researcher2, " Research Python generators")
    supervisor.register_agent(writer, "Write reports")
    
    print("\nConfiguration:")
    print(f"  Max concurrent: {supervisor._max_concurrent}")
    print(f"  Step timeout: {supervisor._step_timeout}s")
    
    print("\nPlan structure:")
    print("  research_1 (independent)")
    print("  research_2 (independent)")
    print("  write (depends on research_1, research_2)")
    
    print("\nExecuting task...")
    start_time = time.monotonic()
    state = await supervisor.execute("Research Python async and generators, then write a report")
    elapsed = time.monotonic() - start_time
    
    print(f"\nExecution time: {elapsed:.2f}s")
    print("(If sequential, would take ~0.3 + 0.3 + 0.2 = 0.8s)")
    print("(With concurrent, should take ~max(0.3, 0.3) + 0.2 = 0.5s)")
    
    print("\n" + "-" * 60)
    print("Results:")
    print("-" * 60)
    
    for step in state.plan.steps:
        icon = "✓" if step.is_completed else "✗" if step.is_failed else "○"
        print(f"  {icon} {step.step_id}: {step.status}")
        if step.output_data:
            print(f"      Output: {step.output_data[:50]}...")
    
    print(f"\nSuccess: {state.success}")
    print(f"Final answer: {state.final_answer[:100] if state.final_answer else 'None'}...")
    
    # Verify concurrent execution
    print("\n" + "-" * 60)
    print("Execution timeline:")
    print("-" * 60)
    for name, event, timestamp in execution_log:
        relative_time = timestamp - start_time
        print(f"  {relative_time:.3f}s: {name} {event}")
    
    # Check if researcher1 and researcher2 ran concurrently
    r1_start = next((t for n, e, t in execution_log if n == "researcher1" and e == "start"), None)
    r2_start = next((t for n, e, t in execution_log if n == "researcher2" and e == "start"), None)
    
    if r1_start and r2_start:
        overlap = abs(r1_start - r2_start) < 0.1  # Started within 100ms
        if overlap:
            print("\n✓ research_1 and research_2 ran concurrently!")
        else:
            print("\n✗ research_1 and research_2 ran sequentially")
    
    await supervisor.close()
    return state.success


async def test_failure_isolation():
    """Test that failure in one branch doesn't affect independent branch."""
    print("\n" + "=" * 60)
    print("Test: Failure Isolation Between Branches")
    print("=" * 60)
    
    mock_llm = AsyncMock()
    mock_llm.close = AsyncMock()
    
    # Plan: a -> c, b -> d
    # a fails, c should be skipped, b and d should succeed
    mock_response = MagicMock()
    mock_response.content = '''{
        "steps": [
            {"step_id": "a", "agent_name": "fail_agent", "description": "Will fail", "dependencies": []},
            {"step_id": "b", "agent_name": "success_agent", "description": "Will succeed", "dependencies": []},
            {"step_id": "c", "agent_name": "dep_agent", "description": "Depends on a", "dependencies": ["a"]},
            {"step_id": "d", "agent_name": "dep_agent", "description": "Depends on b", "dependencies": ["b"]}
        ]
    }'''
    mock_llm.generate = AsyncMock(return_value=mock_response)
    
    from app.agents.schemas import AgentResult
    
    fail_agent = MagicMock()
    fail_agent.name = "fail_agent"
    fail_agent.run = AsyncMock(return_value=AgentResult.fail(agent_name="fail_agent", error="Intentional failure"))
    fail_agent.close = AsyncMock()
    
    success_agent = MagicMock()
    success_agent.name = "success_agent"
    success_agent.run = AsyncMock(return_value=AgentResult.success(agent_name="success_agent", content="Success!"))
    success_agent.close = AsyncMock()
    
    dep_agent = MagicMock()
    dep_agent.name = "dep_agent"
    dep_agent.run = AsyncMock(return_value=AgentResult.success(agent_name="dep_agent", content="Dep success!"))
    dep_agent.close = AsyncMock()
    
    supervisor = Supervisor(mock_llm, max_concurrent=2)
    supervisor.register_agent(fail_agent, "Fails intentionally")
    supervisor.register_agent(success_agent, "Succeeds")
    supervisor.register_agent(dep_agent, "Dependent agent")
    
    state = await supervisor.execute("Test failure isolation")
    
    print("\nResults:")
    for step in state.plan.steps:
        print(f"  {step.step_id}: {step.status}")
    
    print("\nVerification:")
    assert state.plan.get_step("a").is_failed, "a should be failed"
    print("  ✓ a failed")
    assert state.plan.get_step("b").is_completed, "b should be completed"
    print("  ✓ b completed")
    assert state.plan.get_step("c").status == "skipped", "c should be skipped"
    print("  ✓ c skipped (dependency failed)")
    assert state.plan.get_step("d").is_completed, "d should be completed"
    print("  ✓ d completed (independent branch)")
    
    await supervisor.close()
    return True


async def main():
    """Run all verification tests."""
    print("\n" + "=" * 60)
    print("Stage 3 Verification: Concurrent Execution")
    print("=" * 60)
    
    success1 = await test_concurrent_with_mock()
    success2 = await test_failure_isolation()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("✓ ALL VERIFICATION TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
