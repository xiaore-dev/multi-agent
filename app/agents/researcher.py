"""Research Agent 实现。

Stage 1：使用 LLM 知识进行研究任务的单 Agent。
无网络搜索或外部工具。
"""

import logging

from app.core.llm import BaseLLM, LLMResponse, Message

from .base import SimpleBaseAgent
from .prompts import get_system_prompt
from .schemas import AgentResult

logger = logging.getLogger(__name__)


class ResearchAgent(SimpleBaseAgent):
    """使用 LLM 知识进行技术研究的 Agent。
    
    此 Agent：
    - 使用模型训练知识回答技术问题
    - 无实时网络搜索能力
    - 明确指出信息可能过时或不确定
    
    适用于：
    - 解释技术概念
    - 回答编程问题
    - 提供概念分析
    """
    
    def __init__(self, llm: BaseLLM, name: str = "researcher") -> None:
        """Initialize ResearchAgent.
        
        Args:
            llm: LLM client for generating responses.
            name: Agent name (default: "researcher").
        """
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("researcher")
    
    async def run(self, task: str) -> AgentResult:
        """Execute a research task.
        
        Args:
            task: The research question or task from user.
            
        Returns:
            AgentResult with research content.
        """
        # Handle empty task
        if not task or not task.strip():
            logger.warning(f"[{self.name}] Received empty task")
            return AgentResult.fail(
                agent_name=self.name,
                error="任务不能为空，请提供需要研究的问题或主题。",
            )
        
        logger.info(f"[{self.name}] Starting research task: {task[:100]}...")
        
        try:
            # Build messages
            messages = self._build_messages(task)
            
            # Call LLM
            response = await self._call_llm(messages)
            
            # Extract content from LLMResponse
            content = response.content
            
            # Handle empty response
            if not content or not content.strip():
                logger.warning(f"[{self.name}] Received empty response from LLM")
                return AgentResult.fail(
                    agent_name=self.name,
                    error="未能生成回复，请稍后重试。",
                )
            
            logger.info(f"[{self.name}] Research completed successfully")
            
            return AgentResult.success(
                agent_name=self.name,
                content=content,
            )
            
        except Exception as e:
            # Log error without exposing sensitive information
            error_msg = self._sanitize_error(str(e))
            logger.error(f"[{self.name}] Research failed: {error_msg}")
            
            return AgentResult.fail(
                agent_name=self.name,
                error=error_msg,
            )
    
    def _build_messages(self, task: str) -> list[Message]:
        """Build message list for LLM.
        
        Args:
            task: User task.
            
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
            
        Raises:
            Exception: If LLM call fails.
        """
        # BaseLLM.generate returns LLMResponse
        response = await self._llm.generate(messages)
        return response
    
    def _sanitize_error(self, error: str) -> str:
        """Sanitize error message for user display.
        
        Removes sensitive information like API keys, stack traces.
        
        Args:
            error: Raw error message.
            
        Returns:
            Sanitized error message.
        """
        # Remove potential API keys
        sensitive_keywords = ["api_key", "apikey", "secret", "token", "password"]
        error_lower = error.lower()
        
        for keyword in sensitive_keywords:
            if keyword in error_lower:
                return "认证错误，请检查配置。"
        
        # Remove stack traces
        if "traceback" in error_lower or "exception" in error_lower:
            return "内部错误，请稍后重试。"
        
        # Return original if not sensitive
        if len(error) > 200:
            return error[:200] + "..."
        return error
