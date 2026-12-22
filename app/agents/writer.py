"""Writer Agent 实现。

Stage 2：将研究结果综合成结构化报告的 Agent。
"""

import logging

from app.core.llm import BaseLLM, LLMResponse, Message

from .base import SimpleBaseAgent
from .prompts import get_system_prompt
from .schemas import AgentResult

logger = logging.getLogger(__name__)


class WriterAgent(SimpleBaseAgent):
    """专门根据研究结果撰写结构化报告的 Agent。
    
    此 Agent：
    - 接收研究结果作为输入
    - 将其综合成清晰、结构化的报告
    - 不编造数据或声明
    - 研究不足时明确说明局限性
    
    适用于：
    - 创建最终报告
    - 总结研究发现
    - 编写文档
    """
    
    def __init__(self, llm: BaseLLM, name: str = "writer") -> None:
        """Initialize WriterAgent.
        
        Args:
            llm: LLM client for generating responses.
            name: Agent name (default: "writer").
        """
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("writer")
    
    async def run(self, task: str) -> AgentResult:
        """Execute a writing task.
        
        Args:
            task: The writing task, typically with research context included.
            
        Returns:
            AgentResult with the written report.
        """
        # Handle empty task
        if not task or not task.strip():
            logger.warning(f"[{self.name}] Received empty task")
            return AgentResult.fail(
                agent_name=self.name,
                error="任务不能为空，请提供研究结果以供综合。",
            )
        
        logger.info(f"[{self.name}] Starting writing task: {task[:100]}...")
        
        try:
            # Build messages
            messages = self._build_messages(task)
            
            # Call LLM
            response = await self._call_llm(messages)
            
            # Extract content
            content = response.content
            
            # Handle empty response
            if not content or not content.strip():
                logger.warning(f"[{self.name}] Received empty response from LLM")
                return AgentResult.fail(
                    agent_name=self.name,
                    error="未能生成报告，请稍后重试。",
                )
            
            logger.info(f"[{self.name}] Writing completed successfully")
            
            return AgentResult.success(
                agent_name=self.name,
                content=content,
            )
            
        except Exception as e:
            error_msg = self._sanitize_error(str(e))
            logger.error(f"[{self.name}] Writing failed: {error_msg}")
            
            return AgentResult.fail(
                agent_name=self.name,
                error=error_msg,
            )
    
    def _build_messages(self, task: str) -> list[Message]:
        """Build message list for LLM.
        
        Args:
            task: User task with research context.
            
        Returns:
            List of messages (system + user).
        """
        return [
            Message(role="system", content=self._system_prompt),
            Message(role="user", content=task),
        ]
    
    async def _call_llm(self, messages: list[Message]) -> LLMResponse:
        """Call LLM with messages.
        
        Args:
            messages: Message list for LLM.
            
        Returns:
            LLMResponse from the model.
        """
        return await self._llm.generate(messages)
    
    def _sanitize_error(self, error: str) -> str:
        """Sanitize error message for user display.
        
        Args:
            error: Raw error message.
            
        Returns:
            Sanitized error message.
        """
        # Remove sensitive information
        sensitive_keywords = ["api_key", "apikey", "secret", "token", "password"]
        error_lower = error.lower()
        
        for keyword in sensitive_keywords:
            if keyword in error_lower:
                return "认证错误，请检查配置。"
        
        if "traceback" in error_lower or "exception" in error_lower:
            return "内部错误，请稍后重试。"
        
        if len(error) > 200:
            return error[:200] + "..."
        return error
