"""会话数据库操作仓库。"""

import sqlite3
from datetime import datetime
from typing import List, Optional

from .database import Database
from .models import Session


class SessionRepository:
    """Session 增删改查操作仓库。"""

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

    def create(self, session: Session) -> Session:
        """Create a new session in database.

        Args:
            session: Session to create.

        Returns:
            Created session.
        """
        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session.id,
                    session.title,
                    session.created_at.isoformat(),
                    session.updated_at.isoformat(),
                ),
            )
        return session

    def get_by_id(self, session_id: str) -> Session | None:
        """Get session by ID.

        Args:
            session_id: Session ID.

        Returns:
            Session if found, None otherwise.
        """
        cursor = self.db.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM sessions
            WHERE id = ?
            """,
            (session_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def get_all(self, limit: int = 100, offset: int = 0) -> List[Session]:
        """Get all sessions, ordered by updated_at descending.

        Args:
            limit: Maximum number of sessions to return.
            offset: Number of sessions to skip.

        Returns:
            List of sessions.
        """
        cursor = self.db.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM sessions
            ORDER BY updated_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        rows = cursor.fetchall()
        return [self._row_to_session(row) for row in rows]

    def update(self, session: Session) -> Session:
        """Update session in database.

        Args:
            session: Session with updated data.

        Returns:
            Updated session.
        """
        with self.db.session() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    session.title,
                    session.updated_at.isoformat(),
                    session.id,
                ),
            )
        return session

    def delete(self, session_id: str) -> bool:
        """Delete session by ID.

        Args:
            session_id: Session ID.

        Returns:
            True if session was deleted, False if not found.
        """
        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE id = ?",
                (session_id,),
            )
            return cursor.rowcount > 0

    def count(self) -> int:
        """Get total number of sessions.

        Returns:
            Session count.
        """
        cursor = self.db.execute("SELECT COUNT(*) FROM sessions")
        return cursor.fetchone()[0]

    def _row_to_session(self, row: sqlite3.Row) -> Session:
        """Convert database row to Session object.

        Args:
            row: Database row.

        Returns:
            Session instance.
        """
        return Session(
            id=row["id"],
            title=row["title"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
