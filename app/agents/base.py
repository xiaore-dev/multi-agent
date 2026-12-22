"""Agent 基类实现。

此模块包含两个基类：
1. SimpleBaseAgent - Stage 1 简单抽象基类
2. BaseAgent - Stage 2+ 完整功能基类（支持工具）
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.llm import BaseLLM, Message
from app.storage import Message as StorageMessage

from .schemas import AgentResult, AgentResponse, AgentStatus, ToolCall
from .tools import ToolRegistry


# ============ Stage 1: SimpleBaseAgent ============

class SimpleBaseAgent(ABC):
    """Stage 1 简单抽象基类。
    
    定义 Agent 执行任务的最小接口。
    子类必须实现 run 方法。
    
    此基类设计简单：
    - 无工具支持
    - 无状态管理
    - 无对话历史
    
    适用于简单的无状态 Agent，如 ResearchAgent。
    """
    
    def __init__(self, name: str, llm: BaseLLM) -> None:
        """初始化 Agent。
        
        Args:
            name: Agent 名称。
            llm: LLM 客户端，用于生成响应。
        """
        self.name = name
        self._llm = llm
    
    @abstractmethod
    async def run(self, task: str) -> AgentResult:
        """执行任务并返回结果。
        
        Args:
            task: 用户任务描述。
            
        Returns:
            AgentResult 执行结果。
        """
        pass
    
    async def close(self) -> None:
        """关闭 Agent 并释放 LLM 资源。"""
        await self._llm.close()
    
    async def __aenter__(self) -> "SimpleBaseAgent":
        """异步上下文管理器入口。"""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """异步上下文管理器出口。"""
        await self.close()


# ============ Stage 2+: BaseAgent with Tools ============

@dataclass
class AgentState:
    """Agent 可变状态。"""

    status: AgentStatus = AgentStatus.IDLE
    messages: list[Message] = field(default_factory=list)
    tool_results: list[dict] = field(default_factory=list)


class BaseAgent(ABC):
    """支持工具的 Agent 基类。

    Stage 2+ 完整功能基类。
    """

    def __init__(
        self,
        name: str,
        llm: BaseLLM,
        tools: ToolRegistry | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """初始化 Agent。

        Args:
            name: Agent 名称。
            llm: LLM 客户端。
            tools: 可选的工具注册表。
            system_prompt: 可选的系统提示词。
        """
        self.name = name
        self._llm = llm
        self._tools = tools or ToolRegistry()
        self._system_prompt = system_prompt
        self._state = AgentState()

    @property
    def status(self) -> AgentStatus:
        """获取当前 Agent 状态。"""
        return self._state.status

    @property
    def tools(self) -> ToolRegistry:
        """获取工具注册表。"""
        return self._tools

    def set_system_prompt(self, prompt: str) -> None:
        """设置系统提示词。

        Args:
            prompt: 系统提示词文本。
        """
        self._system_prompt = prompt

    def add_message(self, role: str, content: str) -> None:
        """添加消息到对话历史。

        Args:
            role: 消息角色（system, user, assistant）。
            content: 消息内容。
        """
        self._state.messages.append(Message(role=role, content=content))

    def clear_history(self) -> None:
        """清空对话历史。"""
        self._state.messages.clear()
        self._state.tool_results.clear()

    async def run(self, user_input: str) -> AgentResponse:
        """运行 Agent 处理用户输入。

        Args:
            user_input: 用户输入文本。

        Returns:
            Agent 响应。
        """
        self._state.status = AgentStatus.THINKING

        # 添加用户消息
        self.add_message("user", user_input)

        try:
            response = await self._generate_response()
            return response
        except Exception as e:
            self._state.status = AgentStatus.FAILED
            raise

    async def _generate_response(self) -> AgentResponse:
        """从 LLM 生成响应。

        Returns:
            Agent 响应。
        """
        # 构建消息列表
        messages = self._build_messages()

        # 获取 LLM 响应
        llm_response = await self._llm.generate(messages)

        # 解析工具调用
        tool_calls = self._parse_tool_calls(llm_response.raw_response)

        # 更新 Agent 状态
        self.add_message("assistant", llm_response.content)

        # 确定状态
        if tool_calls:
            self._state.status = AgentStatus.EXECUTING
        else:
            self._state.status = AgentStatus.COMPLETED

        return AgentResponse(
            content=llm_response.content,
            status=self._state.status,
            tool_calls=tool_calls,
            token_usage={
                "prompt_tokens": llm_response.token_usage.prompt_tokens if llm_response.token_usage else 0,
                "completion_tokens": llm_response.token_usage.completion_tokens if llm_response.token_usage else 0,
                "total_tokens": llm_response.token_usage.total_tokens if llm_response.token_usage else 0,
            } if llm_response.token_usage else None,
        )

    def _build_messages(self) -> list[Message]:
        """构建 LLM 消息列表。

        Returns:
            消息列表。
        """
        messages = []

        # 添加系统提示词
        if self._system_prompt:
            messages.append(Message(role="system", content=self._system_prompt))

        # 添加对话历史
        messages.extend(self._state.messages)

        return messages

    def _parse_tool_calls(self, raw_response: Any) -> list[ToolCall]:
        """从 LLM 响应解析工具调用。

        Args:
            raw_response: 原始 LLM 响应对象。

        Returns:
            工具调用列表。
        """
        tool_calls = []

        if hasattr(raw_response, "choices") and raw_response.choices:
            choice = raw_response.choices[0]
            if hasattr(choice, "message") and hasattr(choice.message, "tool_calls"):
                if choice.message.tool_calls:
                    for tc in choice.message.tool_calls:
                        tool_calls.append(ToolCall.from_openai(tc.model_dump()))

        return tool_calls

    async def execute_tool(self, tool_call: ToolCall) -> str:
        """执行工具调用。

        Args:
            tool_call: 工具调用请求。

        Returns:
            工具执行结果。
        """
        result = await self._tools.execute(tool_call.name, **tool_call.arguments)

        # 存储工具结果
        self._state.tool_results.append({
            "tool_call_id": tool_call.id,
            "name": tool_call.name,
            "result": result,
        })

        return result

    async def run_with_tools(self, user_input: str, max_iterations: int = 10) -> AgentResponse:
        """运行 Agent 并自动执行工具循环。

        Args:
            user_input: 用户输入文本。
            max_iterations: 最大工具执行迭代次数。

        Returns:
            最终 Agent 响应。
        """
        response = await self.run(user_input)

        iterations = 0
        while response.needs_tool_execution and iterations < max_iterations:
            # 执行所有工具调用
            for tool_call in response.tool_calls:
                result = await self.execute_tool(tool_call)
                # 添加工具结果作为消息
                self.add_message("tool", result)

            # 生成新响应
            response = await self._generate_response()
            iterations += 1

        return response

    async def close(self) -> None:
        """关闭 Agent 并释放资源。"""
        await self._llm.close()

    async def __aenter__(self) -> "BaseAgent":
        """异步上下文管理器入口。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """异步上下文管理器出口。"""
        await self.close()
