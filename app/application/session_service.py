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
        """初始化会话服务。

        Args:
            session_repo: 会话仓库。如果为 None，创建默认值。
            message_repo: 消息仓库。如果为 None，创建默认值。
        """
        self._session_repo = session_repo or SessionRepository()
        self._message_repo = message_repo or MessageRepository()

    def create_session(self, title: str | None = None) -> Session:
        """创建新的聊天会话。

        Args:
            title: 可选的会话标题。

        Returns:
            创建的会话。
        """
        session = Session.create(title=title)
        return self._session_repo.create(session)

    def get_session(self, session_id: str) -> Session | None:
        """按 ID 获取会话。

        Args:
            session_id: 会话 ID。

        Returns:
            找到返回 Session，否则返回 None。
        """
        return self._session_repo.get_by_id(session_id)

    def list_sessions(self, limit: int = 50, offset: int = 0) -> List[Session]:
        """列出所有会话。

        Args:
            limit: 最大会话数。
            offset: 分页偏移量。

        Returns:
            会话列表。
        """
        return self._session_repo.get_all(limit=limit, offset=offset)

    def update_session_title(self, session_id: str, title: str) -> Session | None:
        """更新会话标题。

        Args:
            session_id: 会话 ID。
            title: 新标题。

        Returns:
            找到返回更新后的会话，否则返回 None。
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
        """删除会话及其所有消息。

        Args:
            session_id: 会话 ID。

        Returns:
            删除成功返回 True，未找到返回 False。
        """
        return self._session_repo.delete(session_id)

    def get_session_count(self) -> int:
        """获取会话总数。

        Returns:
            会话数量。
        """
        return self._session_repo.count()

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> Message | None:
        """向会话添加消息。

        Args:
            session_id: 会话 ID。
            role: 消息角色（system、user、assistant）。
            content: 消息内容。

        Returns:
            会话存在返回创建的消息，否则返回 None。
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
        """获取会话的消息。

        Args:
            session_id: 会话 ID。
            limit: 最大消息数。
            offset: 分页偏移量。

        Returns:
            消息列表。
        """
        return self._message_repo.get_by_session(session_id, limit=limit, offset=offset)

    def get_message_count(self, session_id: str) -> int:
        """获取会话的消息数量。

        Args:
            session_id: 会话 ID。

        Returns:
            消息数量。
        """
        return self._message_repo.count(session_id)

    def clear_messages(self, session_id: str) -> int:
        """清除会话的所有消息。

        Args:
            session_id: 会话 ID。

        Returns:
            删除的消息数量。
        """
        return self._message_repo.delete_by_session(session_id)
