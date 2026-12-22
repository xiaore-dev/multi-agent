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
        """Initialize chat service.

        Args:
            session_service: Session service for persistence.
            supervisor: Supervisor for agent orchestration.
            system_prompt: Default system prompt.
        """
        self._session_service = session_service
        self._supervisor = supervisor
        self._system_prompt = system_prompt

    @property
    def supervisor(self) -> Supervisor:
        """Get the supervisor."""
        return self._supervisor

    def create_session(self, title: str | None = None) -> Session:
        """Create a new chat session.

        Args:
            title: Optional session title.

        Returns:
            Created session.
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
        """Get session by ID.

        Args:
            session_id: Session ID.

        Returns:
            Session if found, None otherwise.
        """
        return self._session_service.get_session(session_id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[Session]:
        """List all sessions.

        Args:
            limit: Maximum number of sessions.
            offset: Offset for pagination.

        Returns:
            List of sessions.
        """
        return self._session_service.list_sessions(limit=limit, offset=offset)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session.

        Args:
            session_id: Session ID.

        Returns:
            True if deleted.
        """
        return self._session_service.delete_session(session_id)

    async def send_message(
        self,
        session_id: str,
        user_message: str,
    ) -> tuple[Message, Message]:
        """Send a user message and get assistant response.

        Args:
            session_id: Session ID.
            user_message: User message content.

        Returns:
            Tuple of (user_message, assistant_message).

        Raises:
            ValueError: If session not found.
        """
        # Verify session exists
        session = self._session_service.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found: {session_id}")

        # Save user message
        saved_user_message = self._session_service.add_message(
            session_id=session_id,
            role="user",
            content=user_message,
        )

        if saved_user_message is None:
            raise ValueError("Failed to save user message")

        # Get conversation history
        messages = self._session_service.get_messages(session_id)

        # Convert to LLM messages for context
        context = self._build_context(messages)

        # Execute task via supervisor
        task = Task.create(description=user_message)
        response = await self._supervisor.execute(task)

        # Save assistant response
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
        """Simple interface to send message and get response.

        Args:
            user_message: User message content.
            session_id: Optional session ID. If None, creates new session.

        Returns:
            Assistant response content.
        """
        if session_id is None:
            session = self.create_session()
            session_id = session.id

        _, assistant_message = await self.send_message(session_id, user_message)
        return assistant_message.content

    def get_history(self, session_id: str) -> List[Message]:
        """Get conversation history for a session.

        Args:
            session_id: Session ID.

        Returns:
            List of messages.
        """
        return self._session_service.get_messages(session_id)

    def clear_history(self, session_id: str) -> int:
        """Clear conversation history for a session.

        Args:
            session_id: Session ID.

        Returns:
            Number of messages deleted.
        """
        return self._session_service.clear_messages(session_id)

    def _build_context(self, messages: List[Message]) -> List[LLMMessage]:
        """Build LLM context from stored messages.

        Args:
            messages: Stored messages.

        Returns:
            List of LLM messages.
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
        """Close chat service and release resources."""
        await self._supervisor.close()

    async def __aenter__(self) -> "ChatService":
        """异步上下文管理器入口。"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """异步上下文管理器出口。"""
        await self.close()
