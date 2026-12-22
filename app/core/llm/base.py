"""LLM 基类接口。"""

from abc import ABC, abstractmethod
from typing import Literal

from .schemas import LLMResponse


MessageRole = Literal["system", "user", "assistant"]


class Message:
    """对话中的消息。"""

    def __init__(self, role: MessageRole, content: str) -> None:
        """初始化消息。

        Args:
            role: 消息发送者角色。
            content: 消息内容。
        """
        self.role = role
        self.content = content

    def to_dict(self) -> dict[str, str]:
        """将消息转换为字典格式。"""
        return {"role": self.role, "content": self.content}


class BaseLLM(ABC):
    """LLM 实现的抽象基类。"""

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
    ) -> LLMResponse:
        """从 LLM 生成响应。

        Args:
            messages: 对话中的消息列表。
            temperature: 可选的温度覆盖值。

        Returns:
            包含生成内容和元数据的 LLMResponse。
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """关闭 LLM 客户端并释放资源。"""
        pass

    async def __aenter__(self) -> "BaseLLM":
        """异步上下文管理器入口。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """异步上下文管理器出口。"""
        await self.close()
