"""Agent 注册表，用于管理可用 Agent。"""

from typing import TYPE_CHECKING, Protocol

from .schemas import AgentInfo

if TYPE_CHECKING:
    from app.agents import BaseAgent, SimpleBaseAgent


class AgentNotFoundError(Exception):
    """Raised when an agent is not found in the registry."""
    pass


class AgentAlreadyRegisteredError(Exception):
    """Raised when attempting to register an agent with a name that's already registered."""
    pass


class AgentRegistry:
    """Registry for managing agents.
    
    Supports both SimpleBaseAgent (Stage 1) and BaseAgent (Stage 2+).
    
    Features:
    - Register and retrieve agents by name
    - Prevent duplicate registrations
    - Clear error messages when agent not found
    - List all registered agents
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
        """Register an agent.
        
        Args:
            agent: Agent instance to register.
            description: Agent description.
            capabilities: List of agent capabilities.
            
        Raises:
            AgentAlreadyRegisteredError: If an agent with this name is already registered.
        """
        if agent.name in self._agents:
            raise AgentAlreadyRegisteredError(
                f"Agent '{agent.name}' is already registered. "
                f"Use unregister() first if you want to replace it."
            )
        
        self._agents[agent.name] = agent
        
        # Get tool names from agent if it has tools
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
        """Unregister an agent by name.

        Args:
            name: Agent name.

        Returns:
            True if agent was removed, False if not found.
        """
        if name in self._agents:
            del self._agents[name]
            del self._info[name]
            return True
        return False

    def get(self, name: str) -> "BaseAgent | SimpleBaseAgent":
        """Get agent by name.

        Args:
            name: Agent name.

        Returns:
            Agent instance.
            
        Raises:
            AgentNotFoundError: If agent is not registered.
        """
        if name not in self._agents:
            available = list(self._agents.keys())
            raise AgentNotFoundError(
                f"Agent '{name}' not found. "
                f"Available agents: {available if available else 'none'}"
            )
        return self._agents[name]

    def get_info(self, name: str) -> AgentInfo | None:
        """Get agent info by name.

        Args:
            name: Agent name.

        Returns:
            AgentInfo if found, None otherwise.
        """
        return self._info.get(name)

    def list_agents(self) -> list[AgentInfo]:
        """List all registered agents.

        Returns:
            List of agent info.
        """
        return list(self._info.values())

    def list_agent_names(self) -> list[str]:
        """List all registered agent names.

        Returns:
            List of agent names.
        """
        return list(self._agents.keys())

    def find_by_capability(self, capability: str) -> list[AgentInfo]:
        """Find agents by capability.

        Args:
            capability: Capability to search for.

        Returns:
            List of agents with the capability.
        """
        return [info for info in self._info.values() if info.can_handle(capability)]

    def has_agent(self, name: str) -> bool:
        """Check if an agent is registered.

        Args:
            name: Agent name.

        Returns:
            True if agent is registered.
        """
        return name in self._agents

    def __contains__(self, name: str) -> bool:
        """Check if agent is registered."""
        return name in self._agents

    def __len__(self) -> int:
        """Get number of registered agents."""
        return len(self._agents)
