#!/usr/bin/env python3
"""Example of creating and using multiple agents."""

import asyncio

from app.agents import BaseAgent, FunctionTool, ToolRegistry
from app.application import ChatServiceBuilder
from app.core.config import get_settings
from app.core.llm import CloudLLM


# 定义一些工具
def calculator(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


def get_current_time() -> str:
    """Get current time."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


async def main() -> None:
    """Run example with multiple agents."""
    settings = get_settings()
    llm = CloudLLM(settings)

    # 创建工具注册表
    math_tools = ToolRegistry()
    math_tools.register(FunctionTool(
        name="calculator",
        description="Evaluate mathematical expressions",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to evaluate",
                },
            },
            "required": ["expression"],
        },
        func=calculator,
    ))

    general_tools = ToolRegistry()
    general_tools.register(FunctionTool(
        name="get_current_time",
        description="Get current date and time",
        parameters={
            "type": "object",
            "properties": {},
        },
        func=get_current_time,
    ))

    # 创建 Agent
    chat_agent = BaseAgent(
        name="chat_agent",
        llm=llm,
        tools=ToolRegistry(),  # 无工具
        system_prompt="You are a friendly conversational assistant. Handle general chat.",
    )

    math_agent = BaseAgent(
        name="math_agent",
        llm=llm,
        tools=math_tools,
        system_prompt="You are a math expert. Use the calculator tool for calculations.",
    )

    assistant_agent = BaseAgent(
        name="assistant_agent",
        llm=llm,
        tools=general_tools,
        system_prompt="You are a helpful assistant. Use tools when needed.",
    )

    # 构建 ChatService 并注册 Agent
    service = (ChatServiceBuilder()
        .with_llm(llm)
        .with_agent(
            chat_agent,
            description="General chat and conversation",
            capabilities=["chat", "conversation", "greeting"],
        )
        .with_agent(
            math_agent,
            description="Math calculations and numerical problems",
            capabilities=["math", "calculation", "numbers"],
        )
        .with_agent(
            assistant_agent,
            description="General purpose assistant with tools",
            capabilities=["assistant", "time", "general"],
        )
        .build())

    print("=" * 60)
    print("AgentHub - Multi-Agent System")
    print("=" * 60)
    print(f"\nRegistered Agents: {len(service.supervisor.registry)}")
    for info in service.supervisor.registry.list_agents():
        print(f"  - {info.name}: {info.description}")
        print(f"    Capabilities: {info.capabilities}")

    # 创建会话
    session = service.create_session("Multi-Agent Demo")

    # 测试不同类型的消息
    test_messages = [
        "Hello, how are you?",           # -> chat_agent
        "What is 123 * 456?",            # -> math_agent
        "What time is it?",              # -> assistant_agent
        "Tell me a joke",                # -> chat_agent
    ]

    print("\n" + "=" * 60)
    print("Testing Task Routing")
    print("=" * 60)

    for msg in test_messages:
        print(f"\nUser: {msg}")
        try:
            _, response = await service.send_message(session.id, msg)
            print(f"Assistant: {response.content}")
        except Exception as e:
            print(f"Error: {e}")

    await service.close()
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
