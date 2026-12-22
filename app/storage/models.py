"""存储数据模型。"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Session:
    """聊天会话模型。"""

    id: str
    title: str | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def create(cls, title: str | None = None) -> "Session":
        """创建带有生成 ID 和时间戳的新会话。

        Args:
            title: 可选的会话标题。

        Returns:
            新 Session 实例。
        """
        now = datetime.now()
        return cls(
            id=str(uuid.uuid4()),
            title=title,
            created_at=now,
            updated_at=now,
        )

    def to_dict(self) -> dict:
        """转换为字典以便序列化。"""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        """从字典创建。

        Args:
            data: 包含会话数据的字典。

        Returns:
            Session 实例。
        """
        return cls(
            id=data["id"],
            title=data.get("title"),
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
        )


@dataclass(frozen=True)
class Message:
    """聊天消息模型。"""

    id: str
    session_id: str
    role: MessageRole
    content: str
    created_at: datetime

    @classmethod
    def create(
        cls,
        session_id: str,
        role: MessageRole,
        content: str,
    ) -> "Message":
        """创建带有生成 ID 和时间戳的新消息。

        Args:
            session_id: 此消息所属会话的 ID。
            role: 消息角色（system、user、assistant）。
            content: 消息内容。

        Returns:
            新 Message 实例。
        """
        return cls(
            id=str(uuid.uuid4()),
            session_id=session_id,
            role=role,
            content=content,
            created_at=datetime.now(),
        )

    def to_dict(self) -> dict:
        """转换为字典以便序列化。"""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        """Create from dictionary.

        Args:
            data: Dictionary with message data.

        Returns:
            Message instance.
        """
        return cls(
            id=data["id"],
            session_id=data["session_id"],
            role=data["role"],
            content=data["content"],
            created_at=datetime.fromisoformat(data["created_at"]),
        )
