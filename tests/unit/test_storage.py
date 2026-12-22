"""Tests for storage layer."""

import os
import tempfile
import pytest

from app.storage import (
    Database,
    Session,
    Message,
    SessionRepository,
    MessageRepository,
)


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)
        db.init_schema()
        yield db
        db.close()


@pytest.fixture
def session_repo(temp_db):
    """Create session repository with temporary database."""
    return SessionRepository(temp_db)


@pytest.fixture
def message_repo(temp_db):
    """Create message repository with temporary database."""
    return MessageRepository(temp_db)


class TestSession:
    """Tests for Session model."""

    def test_create_session(self) -> None:
        """Test creating a session."""
        session = Session.create(title="Test Session")

        assert session.id is not None
        assert session.title == "Test Session"
        assert session.created_at is not None
        assert session.updated_at is not None

    def test_create_session_without_title(self) -> None:
        """Test creating a session without title."""
        session = Session.create()

        assert session.id is not None
        assert session.title is None

    def test_session_to_dict(self) -> None:
        """Test session serialization."""
        session = Session.create(title="Test")
        data = session.to_dict()

        assert data["id"] == session.id
        assert data["title"] == "Test"
        assert "created_at" in data
        assert "updated_at" in data

    def test_session_from_dict(self) -> None:
        """Test session deserialization."""
        session1 = Session.create(title="Test")
        data = session1.to_dict()
        session2 = Session.from_dict(data)

        assert session2.id == session1.id
        assert session2.title == session1.title


class TestMessage:
    """Tests for Message model."""

    def test_create_message(self) -> None:
        """Test creating a message."""
        session_id = "test-session-id"
        message = Message.create(
            session_id=session_id,
            role="user",
            content="Hello",
        )

        assert message.id is not None
        assert message.session_id == session_id
        assert message.role == "user"
        assert message.content == "Hello"
        assert message.created_at is not None

    def test_message_to_dict(self) -> None:
        """Test message serialization."""
        message = Message.create(
            session_id="session-1",
            role="assistant",
            content="Response",
        )
        data = message.to_dict()

        assert data["id"] == message.id
        assert data["session_id"] == "session-1"
        assert data["role"] == "assistant"
        assert data["content"] == "Response"

    def test_message_from_dict(self) -> None:
        """Test message deserialization."""
        message1 = Message.create(
            session_id="session-1",
            role="user",
            content="Test",
        )
        data = message1.to_dict()
        message2 = Message.from_dict(data)

        assert message2.id == message1.id
        assert message2.content == message1.content


class TestSessionRepository:
    """Tests for SessionRepository."""

    def test_create_and_get(self, session_repo: SessionRepository) -> None:
        """Test creating and retrieving a session."""
        session = Session.create(title="Test Session")
        created = session_repo.create(session)

        retrieved = session_repo.get_by_id(session.id)

        assert retrieved is not None
        assert retrieved.id == session.id
        assert retrieved.title == "Test Session"

    def test_get_nonexistent(self, session_repo: SessionRepository) -> None:
        """Test getting nonexistent session."""
        result = session_repo.get_by_id("nonexistent-id")
        assert result is None

    def test_get_all(self, session_repo: SessionRepository) -> None:
        """Test getting all sessions."""
        session1 = Session.create(title="Session 1")
        session2 = Session.create(title="Session 2")
        session_repo.create(session1)
        session_repo.create(session2)

        sessions = session_repo.get_all()

        assert len(sessions) == 2

    def test_update(self, session_repo: SessionRepository) -> None:
        """Test updating a session."""
        session = Session.create(title="Original")
        session_repo.create(session)

        # Update session title
        updated_session = Session(
            id=session.id,
            title="Updated",
            created_at=session.created_at,
            updated_at=session.updated_at,
        )
        session_repo.update(updated_session)

        retrieved = session_repo.get_by_id(session.id)
        assert retrieved is not None
        assert retrieved.title == "Updated"

    def test_delete(self, session_repo: SessionRepository) -> None:
        """Test deleting a session."""
        session = Session.create(title="Test")
        session_repo.create(session)

        result = session_repo.delete(session.id)
        assert result is True

        retrieved = session_repo.get_by_id(session.id)
        assert retrieved is None

    def test_delete_nonexistent(self, session_repo: SessionRepository) -> None:
        """Test deleting nonexistent session."""
        result = session_repo.delete("nonexistent-id")
        assert result is False

    def test_count(self, session_repo: SessionRepository) -> None:
        """Test session count."""
        assert session_repo.count() == 0

        session_repo.create(Session.create())
        session_repo.create(Session.create())

        assert session_repo.count() == 2


class TestMessageRepository:
    """Tests for MessageRepository."""

    @pytest.fixture
    def session_id(self, session_repo: SessionRepository) -> str:
        """Create a session and return its ID."""
        session = Session.create()
        session_repo.create(session)
        return session.id

    def test_create_and_get(
        self,
        message_repo: MessageRepository,
        session_id: str,
    ) -> None:
        """Test creating and retrieving a message."""
        message = Message.create(
            session_id=session_id,
            role="user",
            content="Hello",
        )
        created = message_repo.create(message)

        retrieved = message_repo.get_by_id(message.id)

        assert retrieved is not None
        assert retrieved.content == "Hello"

    def test_get_by_session(
        self,
        message_repo: MessageRepository,
        session_id: str,
    ) -> None:
        """Test getting messages by session."""
        message_repo.create(Message.create(session_id, "user", "Hello"))
        message_repo.create(Message.create(session_id, "assistant", "Hi"))

        messages = message_repo.get_by_session(session_id)

        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"

    def test_delete(
        self,
        message_repo: MessageRepository,
        session_id: str,
    ) -> None:
        """Test deleting a message."""
        message = Message.create(session_id, "user", "Test")
        message_repo.create(message)

        result = message_repo.delete(message.id)
        assert result is True

        retrieved = message_repo.get_by_id(message.id)
        assert retrieved is None

    def test_delete_by_session(
        self,
        message_repo: MessageRepository,
        session_id: str,
    ) -> None:
        """Test deleting all messages for a session."""
        message_repo.create(Message.create(session_id, "user", "A"))
        message_repo.create(Message.create(session_id, "user", "B"))

        count = message_repo.delete_by_session(session_id)
        assert count == 2

        messages = message_repo.get_by_session(session_id)
        assert len(messages) == 0

    def test_count(
        self,
        message_repo: MessageRepository,
        session_id: str,
    ) -> None:
        """Test message count."""
        assert message_repo.count(session_id) == 0

        message_repo.create(Message.create(session_id, "user", "A"))
        message_repo.create(Message.create(session_id, "user", "B"))

        assert message_repo.count(session_id) == 2
        assert message_repo.count() == 2


class TestDatabase:
    """Tests for Database."""

    def test_init_schema(self, temp_db: Database) -> None:
        """Test schema initialization."""
        # Check tables exist
        cursor = temp_db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        tables = [row[0] for row in cursor.fetchall()]
        assert "sessions" in tables
        assert "messages" in tables

    def test_session_context_manager(self, temp_db: Database) -> None:
        """Test session context manager."""
        with temp_db.session() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                ("test-id", "Test", "2024-01-01T00:00:00", "2024-01-01T00:00:00"),
            )

        # Verify commit happened
        cursor = temp_db.execute("SELECT COUNT(*) FROM sessions")
        assert cursor.fetchone()[0] == 1
