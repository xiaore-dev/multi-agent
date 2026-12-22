"""Agents module."""

from .base import BaseAgent, SimpleBaseAgent
from .planner import PlannerAgent
from .prompts import SystemPrompts, get_system_prompt, build_user_prompt
from .researcher import ResearchAgent
from .supervisor import SupervisorAgent
from .writer import WriterAgent
from .schemas import AgentResult, AgentResponse, AgentStatus, ToolCall, ToolResult
from .tools import BaseTool, FunctionTool, ToolDefinition, ToolRegistry, tool

__all__ = [
    # Base classes
    "SimpleBaseAgent",
    "BaseAgent",
    # Agents
    "PlannerAgent",
    "ResearchAgent",
    "WriterAgent",
    "SupervisorAgent",
    # Prompts
    "SystemPrompts",
    "get_system_prompt",
    "build_user_prompt",
    # Schemas
    "AgentResult",
    "AgentResponse",
    "AgentStatus",
    "ToolCall",
    "ToolResult",
    # Tools
    "BaseTool",
    "FunctionTool",
    "ToolDefinition",
    "ToolRegistry",
    "tool",
]
