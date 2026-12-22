"""Agent 注册表，用于管理可用 Agent。"""

from typing import TYPE_CHECKING, Protocol

from .schemas import AgentInfo

if TYPE_CHECKING:
    from app.agents import BaseAgent, SimpleBaseAgent


class AgentNotFoundError(Exception):
    """在注册表中未找到 Agent 时抛出。"""
    pass


class AgentAlreadyRegisteredError(Exception):
    """尝试使用已注册的名称注册 Agent 时抛出。"""
    pass


class AgentRegistry:
    """Agent 管理注册表。
    
    支持 SimpleBaseAgent (Stage 1) 和 BaseAgent (Stage 2+)。
    
    特性：
    - 按名称注册和获取 Agent
    - 防止重复注册
    - Agent 未找到时提供清晰的错误信息
    - 列出所有已注册 Agent
    """
    
    def __init__(self) -> None:
        """初始化空注册表。"""
        self._agents: dict[str, "BaseAgent | SimpleBaseAgent"] = {}
        self._info: dict[str, AgentInfo] = {}

    def register(
        self,
        agent: "BaseAgent | SimpleBaseAgent",
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> None:
        """注册 Agent。
        
        Args:
            agent: 要注册的 Agent 实例。
            description: Agent 描述。
            capabilities: Agent 能力列表。
            
        Raises:
            AgentAlreadyRegisteredError: 如果同名 Agent 已注册。
        """
        if agent.name in self._agents:
            raise AgentAlreadyRegisteredError(
                f"Agent '{agent.name}' is already registered. "
                f"Use unregister() first if you want to replace it."
            )
        
        self._agents[agent.name] = agent
        
        # 如果 Agent 有工具，获取工具名称
        tool_names: list[str] = []
        if hasattr(agent, "tools") and agent.tools is not None:
            tool_names = [t.name for t in agent.tools.list_tools()]

        self._info[agent.name] = AgentInfo(
            name=agent.name,
            description=description,
            capabilities=capabilities or [],
            tools=tool_names,
        )

    def unregister(self, name: str) -> bool:
        """按名称注销 Agent。

        Args:
            name: Agent 名称。

        Returns:
            Agent 被移除返回 True，未找到返回 False。
        """
        if name in self._agents:
            del self._agents[name]
            del self._info[name]
            return True
        return False

    def get(self, name: str) -> "BaseAgent | SimpleBaseAgent":
        """按名称获取 Agent。

        Args:
            name: Agent 名称。

        Returns:
            Agent 实例。
            
        Raises:
            AgentNotFoundError: Agent 未注册时。
        """
        if name not in self._agents:
            available = list(self._agents.keys())
            raise AgentNotFoundError(
                f"Agent '{name}' not found. "
                f"Available agents: {available if available else 'none'}"
            )
        return self._agents[name]

    def get_info(self, name: str) -> AgentInfo | None:
        """按名称获取 Agent 信息。

        Args:
            name: Agent 名称。

        Returns:
            找到返回 AgentInfo，否则返回 None。
        """
        return self._info.get(name)

    def list_agents(self) -> list[AgentInfo]:
        """列出所有已注册的 Agent。

        Returns:
            Agent 信息列表。
        """
        return list(self._info.values())

    def list_agent_names(self) -> list[str]:
        """列出所有已注册的 Agent 名称。

        Returns:
            Agent 名称列表。
        """
        return list(self._agents.keys())

    def find_by_capability(self, capability: str) -> list[AgentInfo]:
        """按能力查找 Agent。

        Args:
            capability: 要搜索的能力。

        Returns:
            具有该能力的 Agent 列表。
        """
        return [info for info in self._info.values() if info.can_handle(capability)]

    def has_agent(self, name: str) -> bool:
        """检查 Agent 是否已注册。

        Args:
            name: Agent 名称。

        Returns:
            Agent 已注册返回 True。
        """
        return name in self._agents

    def __contains__(self, name: str) -> bool:
        """检查 Agent 是否已注册。"""
        return name in self._agents

    def __len__(self) -> int:
        """获取已注册 Agent 数量。"""
        return len(self._agents)
