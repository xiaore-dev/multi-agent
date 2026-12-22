"""消息数据库操作仓库。"""

import sqlite3
from datetime import datetime
from typing import List

from .database import Database
from .models import Message, MessageRole


class MessageRepository:
    """Message 增删改查操作仓库。"""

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

    def create(self, message: Message) -> Message:
        """在数据库中创建新消息。

        Args:
            message: 要创建的消息。

        Returns:
            创建的消息。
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
            # 更新会话的 updated_at 时间戳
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
        """按 ID 获取消息。

        Args:
            message_id: 消息 ID。

        Returns:
            找到返回 Message，否则返回 None。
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
        """获取会话的消息，按 created_at 升序排列。

        Args:
            session_id: 会话 ID。
            limit: 返回的最大消息数。
            offset: 跳过的消息数。

        Returns:
            消息列表。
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
        """获取所有消息，按 created_at 降序排列。

        Args:
            limit: 返回的最大消息数。
            offset: 跳过的消息数。

        Returns:
            消息列表。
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
        """按 ID 删除消息。

        Args:
            message_id: 消息 ID。

        Returns:
            消息被删除返回 True，未找到返回 False。
        """
        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE id = ?",
                (message_id,),
            )
            return cursor.rowcount > 0

    def delete_by_session(self, session_id: str) -> int:
        """删除会话的所有消息。

        Args:
            session_id: 会话 ID。

        Returns:
            删除的消息数量。
        """
        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,),
            )
            return cursor.rowcount

    def count(self, session_id: str | None = None) -> int:
        """获取消息数量。

        Args:
            session_id: 可选的会话 ID 用于筛选。

        Returns:
            消息数量。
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
        """将数据库行转换为 Message 对象。

        Args:
            row: 数据库行。

        Returns:
            Message 实例。
        """
        return Message(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
