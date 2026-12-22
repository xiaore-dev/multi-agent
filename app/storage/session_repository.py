"""会话数据库操作仓库。"""

import sqlite3
from datetime import datetime
from typing import List, Optional

from .database import Database
from .models import Session


class SessionRepository:
    """Session 增删改查操作仓库。"""

    def __init__(self, db: Database | None = None) -> None:
        """初始化仓库。

        Args:
            db: 数据库实例。如果为 None，使用全局实例。
        """
        self._db = db

    @property
    def db(self) -> Database:
        """获取数据库实例。"""
        if self._db is None:
            from .database import get_database
            return get_database()
        return self._db

    def create(self, session: Session) -> Session:
        """在数据库中创建新会话。

        Args:
            session: 要创建的会话。

        Returns:
            创建的会话。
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
        """按 ID 获取会话。

        Args:
            session_id: 会话 ID。

        Returns:
            找到返回 Session，否则返回 None。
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
        """获取所有会话，按 updated_at 降序排列。

        Args:
            limit: 返回的最大会话数。
            offset: 跳过的会话数。

        Returns:
            会话列表。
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
        """在数据库中更新会话。

        Args:
            session: 包含更新数据的会话。

        Returns:
            更新后的会话。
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
        """按 ID 删除会话。

        Args:
            session_id: 会话 ID。

        Returns:
            会话被删除返回 True，未找到返回 False。
        """
        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE id = ?",
                (session_id,),
            )
            return cursor.rowcount > 0

    def count(self) -> int:
        """获取会话总数。

        Returns:
            会话数量。
        """
        cursor = self.db.execute("SELECT COUNT(*) FROM sessions")
        return cursor.fetchone()[0]

    def _row_to_session(self, row: sqlite3.Row) -> Session:
        """将数据库行转换为 Session 对象。

        Args:
            row: 数据库行。

        Returns:
            Session 实例。
        """
        return Session(
            id=row["id"],
            title=row["title"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
