"""Agent 数据结构定义。"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class AgentStatus(str, Enum):
    """Agent 执行状态。"""

    IDLE = "idle"           # 空闲
    THINKING = "thinking"   # 思考中
    EXECUTING = "executing" # 执行工具中
    COMPLETED = "completed" # 已完成
    FAILED = "failed"       # 已失败


@dataclass(frozen=True)
class ToolResult:
    """工具执行结果。"""

    success: bool
    output: str
    error: str | None = None

    @classmethod
    def ok(cls, output: str) -> "ToolResult":
        """创建成功结果。"""
        return cls(success=True, output=output, error=None)

    @classmethod
    def fail(cls, error: str) -> "ToolResult":
        """创建失败结果。"""
        return cls(success=False, output="", error=error)


@dataclass
class ToolCall:
    """工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_openai(cls, data: dict) -> "ToolCall":
        """从 OpenAI 工具调用格式创建。

        Args:
            data: OpenAI 工具调用数据。

        Returns:
            ToolCall 实例。
        """
        import json
        return cls(
            id=data["id"],
            name=data["function"]["name"],
            arguments=json.loads(data["function"]["arguments"]),
        )


@dataclass
class AgentResponse:
    """Agent 执行响应。"""

    content: str
    status: AgentStatus
    tool_calls: list[ToolCall] = field(default_factory=list)
    token_usage: dict | None = None

    @property
    def is_complete(self) -> bool:
        """检查是否已完成（无待执行工具调用）。"""
        return self.status == AgentStatus.COMPLETED and len(self.tool_calls) == 0

    @property
    def needs_tool_execution(self) -> bool:
        """检查是否需要执行工具。"""
        return len(self.tool_calls) > 0




# ============ Stage 1: AgentResult ============

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal


class AgentResult(BaseModel):
    """Agent 执行统一结果结构。
    
    Stage 1 单 Agent 实现。
    """
    
    agent_name: str = Field(..., min_length=1, description="Agent 名称")
    status: Literal["success", "failed", "partial"] = Field(..., description="执行状态")
    content: str = Field(default="", description="结果内容")
    error: str | None = Field(default=None, description="错误信息（失败时）")
    
    @model_validator(mode="after")
    def validate_result(self) -> "AgentResult":
        """根据状态验证结果。
        
        - 成功结果必须有有效内容。
        - 失败结果应提供错误信息。
        """
        if self.status == "success" and (not self.content or not self.content.strip()):
            raise ValueError("成功结果必须有有效内容")
        
        if self.status == "failed" and not self.error:
            raise ValueError("失败结果应提供错误信息")
        
        # 清理错误信息 - 移除可能的堆栈跟踪
        if self.error and any(keyword in self.error.lower() for keyword in ["traceback", "exception", "error: <"]):
            self.error = "内部错误，请稍后重试。"
        
        return self
    
    @classmethod
    def success(cls, agent_name: str, content: str) -> "AgentResult":
        """创建成功结果。
        
        Args:
            agent_name: Agent 名称。
            content: 结果内容。
            
        Returns:
            成功的 AgentResult。
        """
        return cls(agent_name=agent_name, status="success", content=content)
    
    @classmethod
    def fail(cls, agent_name: str, error: str) -> "AgentResult":
        """创建失败结果。
        
        Args:
            agent_name: Agent 名称。
            error: 错误信息。
            
        Returns:
            失败的 AgentResult。
        """
        return cls(agent_name=agent_name, status="failed", error=error)
    
    @classmethod
    def partial(cls, agent_name: str, content: str, error: str | None = None) -> "AgentResult":
        """创建部分成功结果。
        
        Args:
            agent_name: Agent 名称。
            content: 部分结果内容。
            error: 可选的错误信息。
            
        Returns:
            部分成功的 AgentResult。
        """
        return cls(agent_name=agent_name, status="partial", content=content, error=error)
    
    @property
    def is_success(self) -> bool:
        """检查是否成功。"""
        return self.status == "success"
    
    @property
    def is_failed(self) -> bool:
        """检查是否失败。"""
        return self.status == "failed"
