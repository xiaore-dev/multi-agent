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
        """初始化 ResearchAgent。
        
        Args:
            llm: 用于生成响应的 LLM 客户端。
            name: Agent 名称（默认："researcher"）。
        """
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("researcher")
    
    async def run(self, task: str) -> AgentResult:
        """执行研究任务。
        
        Args:
            task: 用户的研究问题或任务。
            
        Returns:
            包含研究内容的 AgentResult。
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
        """构建 LLM 消息列表。
        
        Args:
            task: 用户任务。
            
        Returns:
            消息列表（system + user）。
        """
        return [
            Message(role="system", content=self._system_prompt),
            Message(role="user", content=task),
        ]
    
    async def _call_llm(self, messages: list[Message]) -> LLMResponse:
        """使用消息调用 LLM。
        
        Args:
            messages: LLM 消息列表。
            
        Returns:
            模型返回的 LLMResponse。
            
        Raises:
            Exception: LLM 调用失败时。
        """
        # BaseLLM.generate returns LLMResponse
        response = await self._llm.generate(messages)
        return response
    
    def _sanitize_error(self, error: str) -> str:
        """清理错误消息用于用户显示。
        
        移除敏感信息如 API 密钥、堆栈跟踪。
        
        Args:
            error: 原始错误消息。
            
        Returns:
            清理后的错误消息。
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
