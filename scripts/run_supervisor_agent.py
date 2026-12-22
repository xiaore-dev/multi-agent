#!/usr/bin/env python3
"""SupervisorAgent 测试脚本。"""

import asyncio

from app.agents import PlannerAgent, ResearchAgent, SupervisorAgent, WriterAgent
from app.core.config import get_settings
from app.core.llm import CloudLLM


async def main():
    """Test SupervisorAgent with sub-agents."""
    print("=" * 60)
    print("Testing SupervisorAgent (Parent Agent)")
    print("=" * 60)
    
    settings = get_settings()
    llm = CloudLLM(settings)
    
    # Create supervisor (parent agent)
    supervisor = SupervisorAgent(llm)
    
    # Create sub-agents
    planner = PlannerAgent(llm)
    researcher = ResearchAgent(llm)
    writer = WriterAgent(llm)
    
    # Register sub-agents
    supervisor.register_sub_agent(
        planner,
        description="任务规划，将复杂任务拆解为可执行步骤",
        capabilities=["planning", "decomposition"],
    )
    supervisor.register_sub_agent(
        researcher,
        description="技术研究，提供技术分析和知识解答",
        capabilities=["research", "analysis"],
    )
    supervisor.register_sub_agent(
        writer,
        description="撰写报告，综合研究结果生成结构化文档",
        capabilities=["writing", "reporting"],
    )
    
    print("\nRegistered sub-agents:")
    for info in supervisor.registry.list_agents():
        print(f"  - {info.name}: {info.description}")
    
    # Test task
    task = "研究 Python 异步编程的主要特点和优势"
    
    print(f"\nTask: {task}")
    print("-" * 60)
    
    # Execute
    result = await supervisor.run(task)
    
    print("\nResult:")
    print(f"  Status: {result.status}")
    print(f"  Agent: {result.agent_name}")
    
    if result.is_success:
        print(f"\nContent:\n{result.content[:500]}...")
    else:
        print(f"\nError: {result.error}")
    
    await supervisor.close()
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
