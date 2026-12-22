"""工具注册表，用于管理可用工具。"""

from typing import Any

from .base import BaseTool, ToolDefinition


class ToolRegistry:
    """工具管理注册表。"""

    def __init__(self) -> None:
        """初始化空注册表。"""
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册工具。

        Args:
            tool: 要注册的工具。
        """
        self._tools[tool.definition.name] = tool

    def unregister(self, name: str) -> bool:
        """按名称注销工具。

        Args:
            name: 工具名称。

        Returns:
            工具被移除返回 True，未找到返回 False。
        """
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get(self, name: str) -> BaseTool | None:
        """按名称获取工具。

        Args:
            name: 工具名称。

        Returns:
            找到返回工具，否则返回 None。
        """
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        """列出所有已注册的工具定义。

        Returns:
            工具定义列表。
        """
        return [tool.definition for tool in self._tools.values()]

    def get_openai_schemas(self) -> list[dict]:
        """获取所有工具的 OpenAI 函数模式。

        Returns:
            OpenAI 函数模式列表。
        """
        return [tool.to_openai_schema() for tool in self._tools.values()]

    async def execute(self, name: str, **kwargs: Any) -> str:
        """按名称执行工具。

        Args:
            name: 工具名称。
            **kwargs: 工具参数。

        Returns:
            工具执行结果。

        Raises:
            KeyError: 工具未找到时。
        """
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"Tool not found: {name}")
        return await tool.execute(**kwargs)

    def __contains__(self, name: str) -> bool:
        """检查工具是否已注册。"""
        return name in self._tools

    def __len__(self) -> int:
        """获取已注册工具数量。"""
        return len(self._tools)
