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
        """初始化 Planner。
        
        Args:
            llm: 用于生成计划的 LLM 客户端。
            registry: 用于验证 Agent 名称的 Agent 注册表。
        """
        self._llm = llm
        self._registry = registry
    
    async def plan(self, task: str) -> TaskPlan:
        """为任务生成执行计划（支持校验失败重试）。
        
        Args:
            task: 用户任务描述。
            
        Returns:
            包含执行步骤的 TaskPlan。
            
        Raises:
            PlannerError: 规划失败时。
        """
        if not task or not task.strip():
            raise PlannerError("Task cannot be empty")
        
        logger.info(f"[Planner] Planning task: {task[:100]}...")
        
        # 获取可用的 Agent
        agent_names = self._registry.list_agent_names()
        if not agent_names:
            raise PlannerError("No agents registered. Cannot plan task.")
        
        # 构建初始规划消息
        messages = self._build_planning_messages(task, agent_names)
        
        max_retries = 2  # 校验失败最多重试 2 次
        
        for attempt in range(max_retries + 1):
            try:
                # 调用 LLM 生成计划
                response = await self._llm.generate(messages)
                content = response.content.strip()
                
                # 从响应解析 JSON
                plan_data = self._parse_plan_json(content)
                
                # 创建并验证 TaskPlan
                plan = self._create_plan(task, plan_data)
                
                logger.info(f"[Planner] Plan created with {len(plan.steps)} steps")
                
                return plan
                
            except PlannerError as e:
                if attempt < max_retries:
                    # 带反馈重试：告诉 LLM 哪里错了
                    logger.warning(f"[Planner] Validation failed (attempt {attempt + 1}): {e}")
                    
                    # 添加 LLM 的错误回复和用户的纠正
                    messages.append(Message(role="assistant", content=content))
                    messages.append(Message(
                        role="user", 
                        content=f"上次规划失败，错误原因：{e}\n\n请修正后重新输出完整的 JSON 计划。确保：\n1. 使用可用的 agent：{', '.join(agent_names)}\n2. step_id 唯一\n3. dependencies 引用存在的 step_id\n4. 输出纯 JSON，不要其他文字"
                    ))
                    continue
                else:
                    # 重试失败，尝试重新规划拆分更小的任务
                    logger.warning(f"[Planner] All retries failed, re-planning with smaller tasks")
                    return await self._replan_with_smaller_tasks(task, agent_names, str(e))
                    
            except Exception as e:
                if isinstance(e, PlannerError):
                    raise
                raise PlannerError(f"Planning failed: {e}") from e
        
        raise PlannerError("Planning failed after all retries")
    
    async def _replan_with_smaller_tasks(
        self, 
        task: str, 
        agent_names: list[str],
        previous_error: str,
    ) -> TaskPlan:
        """重新规划，拆分为更小的任务。
        
        Args:
            task: 原始任务。
            agent_names: 可用的 Agent 名称。
            previous_error: 之前的错误信息。
            
        Returns:
            拆分后的 TaskPlan。
            
        Raises:
            PlannerError: 重新规划也失败时。
        """
        # 构建重新规划的消息，强调拆分更小的任务
        system_prompt = """You are a task planner. Your previous plan failed validation.

IMPORTANT: Break down the task into SMALLER, SIMPLER steps.
- Each step should be a single, focused action
- Avoid complex multi-part descriptions
- More steps is better than complex steps

You MUST respond with valid JSON in this exact format:
{
    "steps": [
        {
            "step_id": "step_1",
            "agent_name": "agent_name_here",
            "description": "A single, simple action",
            "dependencies": []
        }
    ]
}

Rules:
1. Each step MUST use an agent from the available agents list
2. step_id must be unique (step_1, step_2, etc.)
3. dependencies must reference existing step_ids
4. Keep each description SHORT and FOCUSED - one action per step
5. Create MORE steps if needed, not more complex steps
6. Respond ONLY with the JSON object, no additional text"""

        user_message = f"""Original task: {task}

Previous plan failed with error: {previous_error}

Available agents: {', '.join(agent_names)}

Create a NEW plan with SMALLER, SIMPLER steps. Break complex tasks into multiple simple steps."""

        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_message),
        ]
        
        try:
            response = await self._llm.generate(messages)
            content = response.content.strip()
            
            plan_data = self._parse_plan_json(content)
            plan = self._create_plan(task, plan_data)
            
            logger.info(f"[Planner] Re-planned with {len(plan.steps)} smaller steps")
            
            return plan
            
        except Exception as e:
            raise PlannerError(f"Re-planning also failed: {e}") from e


    def _build_planning_messages(
        self,
        task: str,
        agent_names: list[str],
    ) -> list[Message]:
        """构建规划请求的消息。
        
        Args:
            task: 用户任务。
            agent_names: 可用的 Agent 名称列表。
            
        Returns:
            LLM 消息列表。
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
        """从 LLM 响应解析 JSON。
        
        Args:
            content: LLM 响应内容。
            
        Returns:
            解析后的 JSON 数据。
            
        Raises:
            PlannerError: JSON 无效时。
        """
        # 移除 markdown 代码块（如果存在）
        if content.startswith("```"):
            lines = content.split("\n")
            # 如果首尾是代码块标记则移除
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
        """从解析数据创建 TaskPlan。
        
        Args:
            original_task: 用户原始任务。
            plan_data: 解析后的 JSON 数据。
            
        Returns:
            已验证的 TaskPlan。
            
        Raises:
            PlannerError: 计划无效时。
        """
        # 获取可用的 Agent
        available_agents = set(self._registry.list_agent_names())
        
        steps = []
        for i, step_data in enumerate(plan_data["steps"]):
            # 验证必填字段
            if "step_id" not in step_data:
                raise PlannerError(f"Step {i} missing 'step_id'")
            if "agent_name" not in step_data:
                raise PlannerError(f"Step {i} missing 'agent_name'")
            if "description" not in step_data:
                raise PlannerError(f"Step {i} missing 'description'")
            
            agent_name = step_data["agent_name"]
            
            # 验证 Agent 是否存在
            if agent_name not in available_agents:
                raise PlannerError(
                    f"Step '{step_data['step_id']}' references unknown agent '{agent_name}'. "
                    f"Available agents: {list(available_agents)}"
                )
            
            # 创建 TaskStep
            step = TaskStep(
                step_id=step_data["step_id"],
                agent_name=agent_name,
                description=step_data["description"],
                dependencies=step_data.get("dependencies", []),
            )
            steps.append(step)
        
        # 创建并验证 TaskPlan
        try:
            plan = TaskPlan(
                original_task=original_task,
                steps=steps,
            )
        except Exception as e:
            raise PlannerError(f"Invalid plan: {e}") from e
        
        return plan
