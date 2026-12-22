"""Tests for agents module."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents import (
    AgentResponse,
    AgentStatus,
    BaseAgent,
    FunctionTool,
    ToolCall,
    ToolRegistry,
    tool,
)
from app.agents.schemas import ToolResult
from app.core.llm import Message


class TestToolResult:
    """Tests for ToolResult."""

    def test_ok_result(self) -> None:
        """Test successful result."""
        result = ToolResult.ok("Success")

        assert result.success is True
        assert result.output == "Success"
        assert result.error is None

    def test_fail_result(self) -> None:
        """Test failed result."""
        result = ToolResult.fail("Error occurred")

        assert result.success is False
        assert result.output == ""
        assert result.error == "Error occurred"


class TestToolCall:
    """Tests for ToolCall."""

    def test_from_openai(self) -> None:
        """Test creating from OpenAI format."""
        data = {
            "id": "call_123",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "Beijing"}',
            },
        }

        tool_call = ToolCall.from_openai(data)

        assert tool_call.id == "call_123"
        assert tool_call.name == "get_weather"
        assert tool_call.arguments == {"location": "Beijing"}


class TestFunctionTool:
    """Tests for FunctionTool."""

    def test_tool_creation(self) -> None:
        """Test creating a function tool."""
        def add(a: int, b: int) -> int:
            return a + b

        tool = FunctionTool(
            name="add",
            description="Add two numbers",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
            func=add,
        )

        assert tool.definition.name == "add"
        assert tool.definition.description == "Add two numbers"

    @pytest.mark.asyncio
    async def test_tool_execute(self) -> None:
        """Test executing a function tool."""
        def add(a: int, b: int) -> int:
            return a + b

        tool = FunctionTool(
            name="add",
            description="Add two numbers",
            parameters={},
            func=add,
        )

        result = await tool.execute(a=1, b=2)
        assert result == "3"

    @pytest.mark.asyncio
    async def test_async_tool_execute(self) -> None:
        """Test executing an async function tool."""
        async def async_add(a: int, b: int) -> int:
            return a + b

        tool = FunctionTool(
            name="async_add",
            description="Add two numbers asynchronously",
            parameters={},
            func=async_add,
        )

        result = await tool.execute(a=1, b=2)
        assert result == "3"

    def test_to_openai_schema(self) -> None:
        """Test converting to OpenAI schema."""
        tool = FunctionTool(
            name="test",
            description="Test tool",
            parameters={"type": "object"},
            func=lambda: None,
        )

        schema = tool.to_openai_schema()

        assert schema["type"] == "function"
        assert schema["function"]["name"] == "test"
        assert schema["function"]["description"] == "Test tool"


class TestToolDecorator:
    """Tests for @tool decorator."""

    def test_tool_decorator(self) -> None:
        """Test @tool decorator."""
        @tool(
            name="multiply",
            description="Multiply two numbers",
            parameters={},
        )
        def multiply(a: int, b: int) -> int:
            return a * b

        assert isinstance(multiply, FunctionTool)
        assert multiply.definition.name == "multiply"


class TestToolRegistry:
    """Tests for ToolRegistry."""

    def test_register_and_get(self) -> None:
        """Test registering and getting tools."""
        registry = ToolRegistry()
        tool = FunctionTool(
            name="test",
            description="Test tool",
            parameters={},
            func=lambda: "ok",
        )

        registry.register(tool)

        assert registry.get("test") == tool
        assert "test" in registry

    def test_unregister(self) -> None:
        """Test unregistering tools."""
        registry = ToolRegistry()
        tool = FunctionTool(
            name="test",
            description="Test tool",
            parameters={},
            func=lambda: "ok",
        )

        registry.register(tool)
        result = registry.unregister("test")

        assert result is True
        assert registry.get("test") is None

    def test_list_tools(self) -> None:
        """Test listing tools."""
        registry = ToolRegistry()
        tool1 = FunctionTool("a", "Tool A", {}, lambda: None)
        tool2 = FunctionTool("b", "Tool B", {}, lambda: None)

        registry.register(tool1)
        registry.register(tool2)

        tools = registry.list_tools()
        assert len(tools) == 2

    def test_get_openai_schemas(self) -> None:
        """Test getting OpenAI schemas."""
        registry = ToolRegistry()
        tool = FunctionTool("test", "Test", {"type": "object"}, lambda: None)
        registry.register(tool)

        schemas = registry.get_openai_schemas()
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"

    @pytest.mark.asyncio
    async def test_execute(self) -> None:
        """Test executing tool via registry."""
        registry = ToolRegistry()
        tool = FunctionTool("add", "Add", {}, lambda a, b: a + b)
        registry.register(tool)

        result = await registry.execute("add", a=1, b=2)
        assert result == "3"

    @pytest.mark.asyncio
    async def test_execute_not_found(self) -> None:
        """Test executing non-existent tool."""
        registry = ToolRegistry()

        with pytest.raises(KeyError):
            await registry.execute("nonexistent")


class TestAgentResponse:
    """Tests for AgentResponse."""

    def test_is_complete(self) -> None:
        """Test is_complete property."""
        response = AgentResponse(
            content="Done",
            status=AgentStatus.COMPLETED,
            tool_calls=[],
        )
        assert response.is_complete is True

    def test_needs_tool_execution(self) -> None:
        """Test needs_tool_execution property."""
        response = AgentResponse(
            content="",
            status=AgentStatus.EXECUTING,
            tool_calls=[ToolCall(id="1", name="test", arguments={})],
        )
        assert response.needs_tool_execution is True


class TestBaseAgent:
    """Tests for BaseAgent."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        llm = AsyncMock()
        llm.close = AsyncMock()
        return llm

    @pytest.fixture
    def mock_response(self) -> MagicMock:
        """Create mock LLM response."""
        response = MagicMock()
        response.content = "Hello, I am an assistant."
        response.model = "gpt-4o"
        response.token_usage = MagicMock(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )
        response.finish_reason = "stop"
        response.raw_response = MagicMock()
        response.raw_response.choices = []
        return response

    def test_agent_creation(self, mock_llm: AsyncMock) -> None:
        """Test creating an agent."""
        agent = BaseAgent(
            name="test_agent",
            llm=mock_llm,
        )

        assert agent.name == "test_agent"
        assert agent.status == AgentStatus.IDLE

    def test_set_system_prompt(self, mock_llm: AsyncMock) -> None:
        """Test setting system prompt."""
        agent = BaseAgent(name="test", llm=mock_llm)
        agent.set_system_prompt("You are helpful.")

        assert agent._system_prompt == "You are helpful."

    def test_add_message(self, mock_llm: AsyncMock) -> None:
        """Test adding messages."""
        agent = BaseAgent(name="test", llm=mock_llm)
        agent.add_message("user", "Hello")

        assert len(agent._state.messages) == 1
        assert agent._state.messages[0].role == "user"

    def test_clear_history(self, mock_llm: AsyncMock) -> None:
        """Test clearing history."""
        agent = BaseAgent(name="test", llm=mock_llm)
        agent.add_message("user", "Hello")
        agent.clear_history()

        assert len(agent._state.messages) == 0

    @pytest.mark.asyncio
    async def test_run(
        self,
        mock_llm: AsyncMock,
        mock_response: MagicMock,
    ) -> None:
        """Test running agent."""
        mock_llm.generate = AsyncMock(return_value=mock_response)

        agent = BaseAgent(name="test", llm=mock_llm)
        response = await agent.run("Hello")

        assert response.content == "Hello, I am an assistant."
        assert response.status == AgentStatus.COMPLETED
        mock_llm.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_context_manager(self, mock_llm: AsyncMock) -> None:
        """Test async context manager."""
        async with BaseAgent(name="test", llm=mock_llm) as agent:
            assert agent.name == "test"

        mock_llm.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_execute_tool(self, mock_llm: AsyncMock) -> None:
        """Test executing a tool."""
        registry = ToolRegistry()
        registry.register(FunctionTool(
            name="add",
            description="Add",
            parameters={},
            func=lambda a, b: a + b,
        ))

        agent = BaseAgent(name="test", llm=mock_llm, tools=registry)
        tool_call = ToolCall(id="1", name="add", arguments={"a": 1, "b": 2})

        result = await agent.execute_tool(tool_call)

        assert result == "3"
        assert len(agent._state.tool_results) == 1
