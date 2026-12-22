"""任务路由器，决定哪个 Agent 处理任务。"""

from typing import TYPE_CHECKING

from app.core.llm import BaseLLM, Message

from .schemas import AgentInfo, RoutingDecision, Task

if TYPE_CHECKING:
    from .agent_registry import AgentRegistry


class TaskRouter:
    """将任务路由到合适的 Agent。"""

    def __init__(
        self,
        llm: BaseLLM,
        registry: "AgentRegistry",
    ) -> None:
        """Initialize router.

        Args:
            llm: LLM for making routing decisions.
            registry: Agent registry.
        """
        self._llm = llm
        self._registry = registry

    async def route(self, task: Task) -> RoutingDecision:
        """Determine which agent should handle a task.

        Args:
            task: Task to route.

        Returns:
            Routing decision with agent name and reason.
        """
        agents = self._registry.list_agents()

        if not agents:
            return RoutingDecision(
                agent_name="",
                reason="No agents registered",
                confidence=0.0,
            )

        # If only one agent, route directly
        if len(agents) == 1:
            return RoutingDecision(
                agent_name=agents[0].name,
                reason="Only one agent available",
                confidence=1.0,
            )

        # Use LLM to decide routing
        return await self._llm_route(task, agents)

    async def _llm_route(
        self,
        task: Task,
        agents: list[AgentInfo],
    ) -> RoutingDecision:
        """Use LLM to route task.

        Args:
            task: Task to route.
            agents: Available agents.

        Returns:
            Routing decision.
        """
        import json

        # Build agent descriptions
        agent_descriptions = []
        for agent in agents:
            agent_descriptions.append({
                "name": agent.name,
                "description": agent.description,
                "capabilities": agent.capabilities,
            })

        system_prompt = """You are a task router. Given a task and a list of agents, decide which agent is best suited to handle the task.

Respond in JSON format:
{
    "agent": "agent_name",
    "reason": "brief explanation",
    "confidence": 0.0-1.0
}

Choose the agent that best matches the task requirements based on their capabilities and description."""

        user_message = f"""Task: {task.description}

Available agents:
{json.dumps(agent_descriptions, indent=2)}

Which agent should handle this task?"""

        try:
            response = await self._llm.generate([
                Message(role="system", content=system_prompt),
                Message(role="user", content=user_message),
            ])

            # Parse JSON response
            content = response.content.strip()
            # Remove markdown code blocks if present
            if content.startswith("```"):
                content = content.split("\n", 1)[1]
                content = content.rsplit("```", 1)[0]

            data = json.loads(content)

            # Validate agent name
            agent_name = data.get("agent", "")
            if agent_name not in self._registry:
                # Fallback to first agent
                agent_name = agents[0].name

            return RoutingDecision(
                agent_name=agent_name,
                reason=data.get("reason", "LLM routing decision"),
                confidence=float(data.get("confidence", 0.8)),
            )

        except Exception as e:
            # Fallback to first agent on error
            return RoutingDecision(
                agent_name=agents[0].name,
                reason=f"Routing error: {e}, using fallback",
                confidence=0.5,
            )

    def route_by_capability(self, task: Task, capability: str) -> RoutingDecision | None:
        """Route task by explicit capability requirement.

        Args:
            task: Task to route.
            capability: Required capability.

        Returns:
            Routing decision or None if no agent has the capability.
        """
        agents = self._registry.find_by_capability(capability)

        if not agents:
            return None

        # Return first agent with capability
        return RoutingDecision(
            agent_name=agents[0].name,
            reason=f"Agent has required capability: {capability}",
            confidence=1.0,
        )
