"""会话管理服务。"""

from datetime import datetime
from typing import List, Optional

from app.storage import Database, Message, Session, MessageRepository, SessionRepository


class SessionService:
    """聊天会话管理服务。"""

    def __init__(
        self,
        session_repo: SessionRepository | None = None,
        message_repo: MessageRepository | None = None,
    ) -> None:
        """Initialize session service.

        Args:
            session_repo: Session repository. If None, creates default.
            message_repo: Message repository. If None, creates default.
        """
        self._session_repo = session_repo or SessionRepository()
        self._message_repo = message_repo or MessageRepository()

    def create_session(self, title: str | None = None) -> Session:
        """Create a new chat session.

        Args:
            title: Optional session title.

        Returns:
            Created session.
        """
        session = Session.create(title=title)
        return self._session_repo.create(session)

    def get_session(self, session_id: str) -> Session | None:
        """Get session by ID.

        Args:
            session_id: Session ID.

        Returns:
            Session if found, None otherwise.
        """
        return self._session_repo.get_by_id(session_id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[Session]:
        """List all sessions.

        Args:
            limit: Maximum number of sessions.
            offset: Offset for pagination.

        Returns:
            List of sessions.
        """
        return self._session_repo.get_all(limit=limit, offset=offset)

    def update_session_title(self, session_id: str, title: str) -> Session | None:
        """Update session title.

        Args:
            session_id: Session ID.
            title: New title.

        Returns:
            Updated session if found, None otherwise.
        """
        session = self._session_repo.get_by_id(session_id)
        if session is None:
            return None

        updated = Session(
            id=session.id,
            title=title,
            created_at=session.created_at,
            updated_at=datetime.now(),
        )
        return self._session_repo.update(updated)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages.

        Args:
            session_id: Session ID.

        Returns:
            True if deleted, False if not found.
        """
        return self._session_repo.delete(session_id)

    def get_session_count(self) -> int:
        """Get total number of sessions.

        Returns:
            Session count.
        """
        return self._session_repo.count()

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> Message | None:
        """Add a message to a session.

        Args:
            session_id: Session ID.
            role: Message role (system, user, assistant).
            content: Message content.

        Returns:
            Created message if session exists, None otherwise.
        """
        session = self._session_repo.get_by_id(session_id)
        if session is None:
            return None

        message = Message.create(
            session_id=session_id,
            role=role,
            content=content,
        )
        return self._message_repo.create(message)

    def get_messages(
        self,
        session_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Message]:
        """Get messages for a session.

        Args:
            session_id: Session ID.
            limit: Maximum number of messages.
            offset: Offset for pagination.

        Returns:
            List of messages.
        """
        return self._message_repo.get_by_session(session_id, limit=limit, offset=offset)

    def get_message_count(self, session_id: str) -> int:
        """Get message count for a session.

        Args:
            session_id: Session ID.

        Returns:
            Message count.
        """
        return self._message_repo.count(session_id)

    def clear_messages(self, session_id: str) -> int:
        """Clear all messages for a session.

        Args:
            session_id: Session ID.

        Returns:
            Number of messages deleted.
        """
        return self._message_repo.delete_by_session(session_id)
