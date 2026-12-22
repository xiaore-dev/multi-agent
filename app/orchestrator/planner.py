"""任务规划器，用于生成执行计划。

Planner 接收用户任务，生成结构化的 TaskPlan，
其中包含分配给已注册 Agent 的步骤。
"""

import json
import logging
from typing import TYPE_CHECKING

from app.core.llm import BaseLLM, Message

from .schemas import TaskPlan, TaskStep

if TYPE_CHECKING:
    from .agent_registry import AgentRegistry

logger = logging.getLogger(__name__)


class PlannerError(Exception):
    """规划失败时抛出。"""
    pass


class Planner:
    """Plans task execution by breaking down complex tasks.
    
    Uses LLM to generate structured plans with:
    - Proper agent assignments
    - Valid dependencies
    - Clear step descriptions
    """
    
    def __init__(self, llm: BaseLLM, registry: "AgentRegistry") -> None:
        """Initialize Planner.
        
        Args:
            llm: LLM client for generating plans.
            registry: Agent registry to validate agent names.
        """
        self._llm = llm
        self._registry = registry
    
    async def plan(self, task: str) -> TaskPlan:
        """Generate an execution plan for a task.
        
        Args:
            task: User's task description.
            
        Returns:
            TaskPlan with execution steps.
            
        Raises:
            PlannerError: If planning fails.
        """
        if not task or not task.strip():
            raise PlannerError("Task cannot be empty")
        
        logger.info(f"[Planner] Planning task: {task[:100]}...")
        
        # Get available agents
        agent_names = self._registry.list_agent_names()
        if not agent_names:
            raise PlannerError("No agents registered. Cannot plan task.")
        
        # Build planning prompt
        messages = self._build_planning_messages(task, agent_names)
        
        try:
            # Call LLM for plan
            response = await self._llm.generate(messages)
            content = response.content.strip()
            
            # Parse JSON from response
            plan_data = self._parse_plan_json(content)
            
            # Create and validate TaskPlan
            plan = self._create_plan(task, plan_data)
            
            logger.info(f"[Planner] Plan created with {len(plan.steps)} steps")
            
            return plan
            
        except Exception as e:
            if isinstance(e, PlannerError):
                raise
            raise PlannerError(f"Planning failed: {e}") from e
    
    def _build_planning_messages(
        self,
        task: str,
        agent_names: list[str],
    ) -> list[Message]:
        """Build messages for planning request.
        
        Args:
            task: User task.
            agent_names: Available agent names.
            
        Returns:
            List of messages for LLM.
        """
        system_prompt = """You are a task planner. Your job is to break down complex tasks into smaller steps.

You MUST respond with valid JSON in this exact format:
{
    "steps": [
        {
            "step_id": "step_1",
            "agent_name": "agent_name_here",
            "description": "What this step should accomplish",
            "dependencies": []
        }
    ]
}

Rules:
1. Each step MUST use an agent from the available agents list
2. step_id must be unique (step_1, step_2, etc.)
3. dependencies must reference existing step_ids
4. Keep descriptions clear and actionable
5. For simple tasks, a single step is acceptable
6. Order steps logically - later steps can depend on earlier ones

Respond ONLY with the JSON object, no additional text."""

        user_prompt = f"""Task: {task}

Available agents: {', '.join(agent_names)}

Create a plan to accomplish this task. Remember to use only the available agents."""

        return [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt),
        ]
    
    def _parse_plan_json(self, content: str) -> dict:
        """Parse JSON from LLM response.
        
        Args:
            content: LLM response content.
            
        Returns:
            Parsed JSON data.
            
        Raises:
            PlannerError: If JSON is invalid.
        """
        # Remove markdown code blocks if present
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first and last line if they're code block markers
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)
        
        try:
            data = json.loads(content.strip())
        except json.JSONDecodeError as e:
            raise PlannerError(f"Invalid JSON response: {e}")
        
        if "steps" not in data:
            raise PlannerError("Plan must contain 'steps' array")
        
        if not isinstance(data["steps"], list):
            raise PlannerError("'steps' must be an array")
        
        return data
    
    def _create_plan(self, original_task: str, plan_data: dict) -> TaskPlan:
        """Create TaskPlan from parsed data.
        
        Args:
            original_task: User's original task.
            plan_data: Parsed JSON data.
            
        Returns:
            Validated TaskPlan.
            
        Raises:
            PlannerError: If plan is invalid.
        """
        # Get available agents
        available_agents = set(self._registry.list_agent_names())
        
        steps = []
        for i, step_data in enumerate(plan_data["steps"]):
            # Validate required fields
            if "step_id" not in step_data:
                raise PlannerError(f"Step {i} missing 'step_id'")
            if "agent_name" not in step_data:
                raise PlannerError(f"Step {i} missing 'agent_name'")
            if "description" not in step_data:
                raise PlannerError(f"Step {i} missing 'description'")
            
            agent_name = step_data["agent_name"]
            
            # Validate agent exists
            if agent_name not in available_agents:
                raise PlannerError(
                    f"Step '{step_data['step_id']}' references unknown agent '{agent_name}'. "
                    f"Available agents: {list(available_agents)}"
                )
            
            # Create TaskStep
            step = TaskStep(
                step_id=step_data["step_id"],
                agent_name=agent_name,
                description=step_data["description"],
                dependencies=step_data.get("dependencies", []),
            )
            steps.append(step)
        
        # Create and validate TaskPlan
        try:
            plan = TaskPlan(
                original_task=original_task,
                steps=steps,
            )
        except Exception as e:
            raise PlannerError(f"Invalid plan: {e}") from e
        
        return plan
