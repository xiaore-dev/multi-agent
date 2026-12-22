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
        """初始化路由器。

        Args:
            llm: 用于路由决策的 LLM。
            registry: Agent 注册表。
        """
        self._llm = llm
        self._registry = registry

    async def route(self, task: Task) -> RoutingDecision:
        """确定哪个 Agent 应处理任务。

        Args:
            task: 要路由的任务。

        Returns:
            包含 Agent 名称和原因的路由决策。
        """
        agents = self._registry.list_agents()

        if not agents:
            return RoutingDecision(
                agent_name="",
                reason="No agents registered",
                confidence=0.0,
            )

        # 如果只有一个 Agent，直接路由
        if len(agents) == 1:
            return RoutingDecision(
                agent_name=agents[0].name,
                reason="Only one agent available",
                confidence=1.0,
            )

        # 使用 LLM 决定路由
        return await self._llm_route(task, agents)

    async def _llm_route(
        self,
        task: Task,
        agents: list[AgentInfo],
    ) -> RoutingDecision:
        """使用 LLM 路由任务。

        Args:
            task: 要路由的任务。
            agents: 可用的 Agent。

        Returns:
            路由决策。
        """
        import json

        # 构建 Agent 描述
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

            # 解析 JSON 响应
            content = response.content.strip()
            # 移除 markdown 代码块（如果存在）
            if content.startswith("```"):
                content = content.split("\n", 1)[1]
                content = content.rsplit("```", 1)[0]

            data = json.loads(content)

            # 验证 Agent 名称
            agent_name = data.get("agent", "")
            if agent_name not in self._registry:
                # 回退到第一个 Agent
                agent_name = agents[0].name

            return RoutingDecision(
                agent_name=agent_name,
                reason=data.get("reason", "LLM routing decision"),
                confidence=float(data.get("confidence", 0.8)),
            )

        except Exception as e:
            # 出错时回退到第一个 Agent
            return RoutingDecision(
                agent_name=agents[0].name,
                reason=f"Routing error: {e}, using fallback",
                confidence=0.5,
            )

    def route_by_capability(self, task: Task, capability: str) -> RoutingDecision | None:
        """按显式能力要求路由任务。

        Args:
            task: 要路由的任务。
            capability: 所需能力。

        Returns:
            路由决策，如果没有 Agent 具有该能力则返回 None。
        """
        agents = self._registry.find_by_capability(capability)

        if not agents:
            return None

        # 返回第一个具有该能力的 Agent
        return RoutingDecision(
            agent_name=agents[0].name,
            reason=f"Agent has required capability: {capability}",
            confidence=1.0,
        )
