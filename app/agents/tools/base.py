"""工具基类定义。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ToolDefinition:
    """LLM 函数调用的工具定义。"""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_schema(self) -> dict:
        """转换为 OpenAI 函数模式格式。

        Returns:
            OpenAI 函数模式。
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class BaseTool(ABC):
    """工具基类。"""

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition:
        """获取工具定义。

        Returns:
            LLM 工具定义。
        """
        pass

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        """执行工具。

        Args:
            **kwargs: 工具参数。

        Returns:
            工具执行结果字符串。
        """
        pass

    def to_openai_schema(self) -> dict:
        """获取 OpenAI 函数模式。

        Returns:
            OpenAI 函数模式。
        """
        return self.definition.to_openai_schema()


class FunctionTool(BaseTool):
    """简单函数的工具包装器。"""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        func: Callable[..., Any],
    ) -> None:
        """初始化函数工具。

        Args:
            name: 工具名称。
            description: 工具描述。
            parameters: 参数的 JSON Schema。
            func: 要执行的函数。
        """
        self._definition = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
        )
        self._func = func

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    async def execute(self, **kwargs: Any) -> str:
        """执行函数。

        Args:
            **kwargs: 函数参数。

        Returns:
            函数结果字符串。
        """
        import asyncio
        import inspect

        result = self._func(**kwargs)

        # Handle async functions
        if inspect.isawaitable(result):
            result = await result

        return str(result)


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
) -> Callable[[Callable], FunctionTool]:
    """装饰器：从函数创建工具。

    Args:
        name: 工具名称。
        description: 工具描述。
        parameters: 参数的 JSON Schema。

    Returns:
        装饰器函数。
    """
    def decorator(func: Callable) -> FunctionTool:
        return FunctionTool(
            name=name,
            description=description,
            parameters=parameters,
            func=func,
        )

    return decorator
