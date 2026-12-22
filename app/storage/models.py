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
        """Create a new session with generated ID and timestamps.

        Args:
            title: Optional session title.

        Returns:
            New Session instance.
        """
        now = datetime.now()
        return cls(
            id=str(uuid.uuid4()),
            title=title,
            created_at=now,
            updated_at=now,
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        """Create from dictionary.

        Args:
            data: Dictionary with session data.

        Returns:
            Session instance.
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
        """Create a new message with generated ID and timestamp.

        Args:
            session_id: ID of the session this message belongs to.
            role: Message role (system, user, assistant).
            content: Message content.

        Returns:
            New Message instance.
        """
        return cls(
            id=str(uuid.uuid4()),
            session_id=session_id,
            role=role,
            content=content,
            created_at=datetime.now(),
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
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
