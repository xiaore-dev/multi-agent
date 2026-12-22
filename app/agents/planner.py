"""Planner Agent - 负责任务规划的子 Agent。"""

import json
import logging
from typing import Any

from app.core.llm import BaseLLM, Message

from .base import SimpleBaseAgent
from .prompts import get_system_prompt
from .schemas import AgentResult

logger = logging.getLogger(__name__)


class PlannerAgent(SimpleBaseAgent):
    """Sub-agent: 负责任务规划.
    
    职责：
    - 分析用户任务
    - 拆解为可执行步骤
    - 分配给合适的 agent
    - 定义步骤依赖关系
    
    输出：
    - JSON 格式的 TaskPlan
    """
    
    def __init__(self, llm: BaseLLM, name: str = "planner") -> None:
        """初始化 PlannerAgent。
        
        Args:
            llm: 用于生成计划的 LLM 客户端。
            name: Agent 名称（默认："planner"）。
        """
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("planner")
    
    async def run(self, task: str) -> AgentResult:
        """为任务生成执行计划。
        
        Args:
            task: 包含可用 Agent 信息的任务描述。
            
        Returns:
            content 中包含 JSON 计划的 AgentResult。
        """
        if not task or not task.strip():
            logger.warning(f"[{self.name}] Received empty task")
            return AgentResult.fail(
                agent_name=self.name,
                error="任务不能为空。",
            )
        
        logger.info(f"[{self.name}] Planning task: {task[:100]}...")
        
        try:
            messages = self._build_messages(task)
            response = await self._llm.generate(messages)
            
            content = response.content.strip()
            
            if not content:
                logger.warning(f"[{self.name}] Empty response from LLM")
                return AgentResult.fail(
                    agent_name=self.name,
                    error="未能生成执行计划。",
                )
            
            # Validate JSON
            plan_data = self._parse_plan_json(content)
            
            logger.info(f"[{self.name}] Plan created with {len(plan_data.get('steps', []))} steps")
            
            return AgentResult.success(
                agent_name=self.name,
                content=content,
            )
            
        except Exception as e:
            error_msg = self._sanitize_error(str(e))
            logger.error(f"[{self.name}] Planning failed: {error_msg}")
            return AgentResult.fail(
                agent_name=self.name,
                error=error_msg,
            )
    
    def _build_messages(self, task: str) -> list[Message]:
        """构建 LLM 消息。
        
        Args:
            task: 包含可用 Agent 的用户任务。
            
        Returns:
            消息列表。
        """
        return [
            Message(role="system", content=self._system_prompt),
            Message(role="user", content=task),
        ]
    
    def _parse_plan_json(self, content: str) -> dict[str, Any]:
        """解析并验证计划 JSON。
        
        Args:
            content: LLM 响应内容。
            
        Returns:
            解析后的 JSON 数据。
            
        Raises:
            ValueError: JSON 无效时。
        """
        # 移除 markdown 代码块（如果存在）
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)
        
        try:
            data = json.loads(content.strip())
        except json.JSONDecodeError as e:
            raise ValueError(f"无效的 JSON 格式: {e}")
        
        if "steps" not in data:
            raise ValueError("计划必须包含 'steps' 数组")
        
        if not isinstance(data["steps"], list):
            raise ValueError("'steps' 必须是数组")
        
        return data
    
    def _sanitize_error(self, error: str) -> str:
        """清理错误消息。
        
        Args:
            error: 原始错误消息。
            
        Returns:
            清理后的错误消息。
        """
        if len(error) > 200:
            return error[:200] + "..."
        return error
