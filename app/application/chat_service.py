"""聊天服务，用于管理对话。"""

from datetime import datetime
from typing import List, Optional

from app.agents import AgentResponse, BaseAgent
from app.core.llm import Message as LLMMessage
from app.orchestrator import OrchestratorResponse, Supervisor, Task
from app.storage import Message, Session

from .session_service import SessionService


class ChatService:
    """聊天交互服务。"""

    def __init__(
        self,
        session_service: SessionService,
        supervisor: Supervisor,
        system_prompt: str = "You are a helpful assistant.",
    ) -> None:
        """初始化聊天服务。

        Args:
            session_service: 用于持久化的会话服务。
            supervisor: 用于 Agent 编排的 Supervisor。
            system_prompt: 默认系统提示词。
        """
        self._session_service = session_service
        self._supervisor = supervisor
        self._system_prompt = system_prompt

    @property
    def supervisor(self) -> Supervisor:
        """获取 Supervisor。"""
        return self._supervisor

    def create_session(self, title: str | None = None) -> Session:
        """创建新的聊天会话。

        Args:
            title: 可选的会话标题。

        Returns:
            创建的会话。
        """
        session = self._session_service.create_session(title=title)

        # Add system message
        self._session_service.add_message(
            session_id=session.id,
            role="system",
            content=self._system_prompt,
        )

        return session

    def get_session(self, session_id: str) -> Session | None:
        """按 ID 获取会话。

        Args:
            session_id: 会话 ID。

        Returns:
            找到返回 Session，否则返回 None。
        """
        return self._session_service.get_session(session_id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[Session]:
        """列出所有会话。

        Args:
            limit: 最大会话数。
            offset: 分页偏移量。

        Returns:
            会话列表。
        """
        return self._session_service.list_sessions(limit=limit, offset=offset)

    def delete_session(self, session_id: str) -> bool:
        """删除会话。

        Args:
            session_id: 会话 ID。

        Returns:
            删除成功返回 True。
        """
        return self._session_service.delete_session(session_id)

    async def send_message(
        self,
        session_id: str,
        user_message: str,
    ) -> tuple[Message, Message]:
        """发送用户消息并获取助手响应。

        Args:
            session_id: 会话 ID。
            user_message: 用户消息内容。

        Returns:
            (user_message, assistant_message) 元组。

        Raises:
            ValueError: 会话未找到时。
        """
        # 验证会话是否存在
        session = self._session_service.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found: {session_id}")

        # 保存用户消息
        saved_user_message = self._session_service.add_message(
            session_id=session_id,
            role="user",
            content=user_message,
        )

        if saved_user_message is None:
            raise ValueError("Failed to save user message")

        # 获取对话历史
        messages = self._session_service.get_messages(session_id)

        # 转换为 LLM 消息作为上下文
        context = self._build_context(messages)

        # 通过 supervisor 执行任务
        task = Task.create(description=user_message)
        response = await self._supervisor.execute(task)

        # 保存助手响应
        assistant_message = self._session_service.add_message(
            session_id=session_id,
            role="assistant",
            content=response.content,
        )

        if assistant_message is None:
            raise ValueError("Failed to save assistant message")

        return saved_user_message, assistant_message

    async def send_message_simple(
        self,
        user_message: str,
        session_id: str | None = None,
    ) -> str:
        """发送消息并获取响应的简单接口。

        Args:
            user_message: 用户消息内容。
            session_id: 可选的会话 ID。如果为 None，创建新会话。

        Returns:
            助手响应内容。
        """
        if session_id is None:
            session = self.create_session()
            session_id = session.id

        _, assistant_message = await self.send_message(session_id, user_message)
        return assistant_message.content

    def get_history(self, session_id: str) -> List[Message]:
        """获取会话的对话历史。

        Args:
            session_id: 会话 ID。

        Returns:
            消息列表。
        """
        return self._session_service.get_messages(session_id)

    def clear_history(self, session_id: str) -> int:
        """清除会话的对话历史。

        Args:
            session_id: 会话 ID。

        Returns:
            删除的消息数量。
        """
        return self._session_service.clear_messages(session_id)

    def _build_context(self, messages: List[Message]) -> List[LLMMessage]:
        """从存储的消息构建 LLM 上下文。

        Args:
            messages: 存储的消息。

        Returns:
            LLM 消息列表。
        """
        context = []
        for msg in messages:
            if msg.role in ("system", "user", "assistant"):
                context.append(LLMMessage(
                    role=msg.role,
                    content=msg.content,
                ))
        return context

    async def close(self) -> None:
        """关闭聊天服务并释放资源。"""
        await self._supervisor.close()

    async def __aenter__(self) -> "ChatService":
        """异步上下文管理器入口。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """异步上下文管理器出口。"""
        await self.close()
