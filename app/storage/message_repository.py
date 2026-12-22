"""消息数据库操作仓库。"""

import sqlite3
from datetime import datetime
from typing import List

from .database import Database
from .models import Message, MessageRole


class MessageRepository:
    """Message 增删改查操作仓库。"""

    def __init__(self, db: Database | None = None) -> None:
        """Initialize repository.

        Args:
            db: Database instance. If None, uses global instance.
        """
        self._db = db

    @property
    def db(self) -> Database:
        """Get database instance."""
        if self._db is None:
            from .database import get_database
            return get_database()
        return self._db

    def create(self, message: Message) -> Message:
        """Create a new message in database.

        Args:
            message: Message to create.

        Returns:
            Created message.
        """
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, session_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    message.id,
                    message.session_id,
                    message.role,
                    message.content,
                    message.created_at.isoformat(),
                ),
            )
            # Update session's updated_at timestamp
            conn.execute(
                """
                UPDATE sessions
                SET updated_at = ?
                WHERE id = ?
                """,
                (message.created_at.isoformat(), message.session_id),
            )
        return message

    def get_by_id(self, message_id: str) -> Message | None:
        """Get message by ID.

        Args:
            message_id: Message ID.

        Returns:
            Message if found, None otherwise.
        """
        cursor = self.db.execute(
            """
            SELECT id, session_id, role, content, created_at
            FROM messages
            WHERE id = ?
            """,
            (message_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_message(row)

    def get_by_session(
        self,
        session_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Message]:
        """Get messages for a session, ordered by created_at ascending.

        Args:
            session_id: Session ID.
            limit: Maximum number of messages to return.
            offset: Number of messages to skip.

        Returns:
            List of messages.
        """
        cursor = self.db.execute(
            """
            SELECT id, session_id, role, content, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY created_at ASC
            LIMIT ? OFFSET ?
            """,
            (session_id, limit, offset),
        )
        rows = cursor.fetchall()
        return [self._row_to_message(row) for row in rows]

    def get_all(self, limit: int = 100, offset: int = 0) -> List[Message]:
        """Get all messages, ordered by created_at descending.

        Args:
            limit: Maximum number of messages to return.
            offset: Number of messages to skip.

        Returns:
            List of messages.
        """
        cursor = self.db.execute(
            """
            SELECT id, session_id, role, content, created_at
            FROM messages
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        rows = cursor.fetchall()
        return [self._row_to_message(row) for row in rows]

    def delete(self, message_id: str) -> bool:
        """Delete message by ID.

        Args:
            message_id: Message ID.

        Returns:
            True if message was deleted, False if not found.
        """
        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE id = ?",
                (message_id,),
            )
            return cursor.rowcount > 0

    def delete_by_session(self, session_id: str) -> int:
        """Delete all messages for a session.

        Args:
            session_id: Session ID.

        Returns:
            Number of messages deleted.
        """
        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,),
            )
            return cursor.rowcount

    def count(self, session_id: str | None = None) -> int:
        """Get message count.

        Args:
            session_id: Optional session ID to filter by.

        Returns:
            Message count.
        """
        if session_id:
            cursor = self.db.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?",
                (session_id,),
            )
        else:
            cursor = self.db.execute("SELECT COUNT(*) FROM messages")
        return cursor.fetchone()[0]

    def _row_to_message(self, row: sqlite3.Row) -> Message:
        """Convert database row to Message object.

        Args:
            row: Database row.

        Returns:
            Message instance.
        """
        return Message(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
