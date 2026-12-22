"""Tests for application layer."""

import os
import tempfile
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.application import ChatService, ChatServiceBuilder, SessionService
from app.agents import AgentResponse, AgentStatus, BaseAgent
from app.orchestrator import Supervisor, Task
from app.storage import Database, Session, Message, SessionRepository, MessageRepository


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
def session_repo(temp_db: Database) -> SessionRepository:
    """Create session repository."""
    return SessionRepository(temp_db)


@pytest.fixture
def message_repo(temp_db: Database) -> MessageRepository:
    """Create message repository."""
    return MessageRepository(temp_db)


@pytest.fixture
def session_service(
    session_repo: SessionRepository,
    message_repo: MessageRepository,
) -> SessionService:
    """Create session service."""
    return SessionService(session_repo, message_repo)


class TestSessionService:
    """Tests for SessionService."""

    def test_create_session(self, session_service: SessionService) -> None:
        """Test creating a session."""
        session = session_service.create_session(title="Test Session")

        assert session.id is not None
        assert session.title == "Test Session"

    def test_get_session(self, session_service: SessionService) -> None:
        """Test getting a session."""
        created = session_service.create_session("Test")
        retrieved = session_service.get_session(created.id)

        assert retrieved is not None
        assert retrieved.id == created.id

    def test_list_sessions(self, session_service: SessionService) -> None:
        """Test listing sessions."""
        session_service.create_session("Session 1")
        session_service.create_session("Session 2")

        sessions = session_service.list_sessions()

        assert len(sessions) == 2

    def test_update_session_title(self, session_service: SessionService) -> None:
        """Test updating session title."""
        session = session_service.create_session("Original")

        updated = session_service.update_session_title(session.id, "Updated")

        assert updated is not None
        assert updated.title == "Updated"

    def test_delete_session(self, session_service: SessionService) -> None:
        """Test deleting a session."""
        session = session_service.create_session("Test")

        result = session_service.delete_session(session.id)

        assert result is True
        assert session_service.get_session(session.id) is None

    def test_add_message(self, session_service: SessionService) -> None:
        """Test adding a message."""
        session = session_service.create_session()

        message = session_service.add_message(
            session_id=session.id,
            role="user",
            content="Hello",
        )

        assert message is not None
        assert message.content == "Hello"
        assert message.role == "user"

    def test_get_messages(self, session_service: SessionService) -> None:
        """Test getting messages."""
        session = session_service.create_session()
        session_service.add_message(session.id, "user", "Hello")
        session_service.add_message(session.id, "assistant", "Hi")

        messages = session_service.get_messages(session.id)

        assert len(messages) == 2

    def test_clear_messages(self, session_service: SessionService) -> None:
        """Test clearing messages."""
        session = session_service.create_session()
        session_service.add_message(session.id, "user", "A")
        session_service.add_message(session.id, "user", "B")

        count = session_service.clear_messages(session.id)

        assert count == 2
        assert len(session_service.get_messages(session.id)) == 0


class TestChatService:
    """Tests for ChatService."""

    @pytest.fixture
    def mock_llm(self) -> AsyncMock:
        """Create mock LLM."""
        from unittest.mock import MagicMock
        llm = AsyncMock()
        llm.close = AsyncMock()
        # Create mock response with JSON plan
        mock_response = MagicMock()
        mock_response.content = '''{"steps": [{"step_id": "step_1", "agent_name": "test_agent", "description": "Execute task", "dependencies": []}]}'''
        llm.generate = AsyncMock(return_value=mock_response)
        return llm

    @pytest.fixture
    def mock_agent(self, mock_llm: AsyncMock) -> MagicMock:
        """Create mock agent."""
        from app.agents.schemas import AgentResult

        agent = MagicMock()
        agent.name = "test_agent"
        agent.run = AsyncMock(return_value=AgentResult.success(
            agent_name="test_agent",
            content="Response",
        ))
        agent.close = AsyncMock()
        return agent

    @pytest.fixture
    def supervisor(self, mock_llm: AsyncMock, mock_agent: MagicMock) -> Supervisor:
        """Create supervisor with mock agent."""
        supervisor = Supervisor(mock_llm)
        supervisor.register_agent(mock_agent, "Test agent", ["chat"])
        return supervisor

    @pytest.fixture
    def chat_service(
        self,
        session_service: SessionService,
        supervisor: Supervisor,
    ) -> ChatService:
        """Create chat service."""
        return ChatService(
            session_service=session_service,
            supervisor=supervisor,
            system_prompt="You are helpful.",
        )

    def test_create_session(self, chat_service: ChatService) -> None:
        """Test creating session via chat service."""
        session = chat_service.create_session("Test")

        assert session.title == "Test"

        # Check system message was added
        messages = chat_service.get_history(session.id)
        assert len(messages) == 1
        assert messages[0].role == "system"

    def test_get_session(self, chat_service: ChatService) -> None:
        """Test getting session."""
        session = chat_service.create_session()

        retrieved = chat_service.get_session(session.id)

        assert retrieved is not None

    def test_list_sessions(self, chat_service: ChatService) -> None:
        """Test listing sessions."""
        chat_service.create_session("A")
        chat_service.create_session("B")

        sessions = chat_service.list_sessions()

        assert len(sessions) == 2

    def test_delete_session(self, chat_service: ChatService) -> None:
        """Test deleting session."""
        session = chat_service.create_session()

        result = chat_service.delete_session(session.id)

        assert result is True

    @pytest.mark.asyncio
    async def test_send_message(self, chat_service: ChatService) -> None:
        """Test sending message."""
        session = chat_service.create_session()

        user_msg, assistant_msg = await chat_service.send_message(
            session_id=session.id,
            user_message="Hello",
        )

        assert user_msg.content == "Hello"
        assert user_msg.role == "user"
        assert assistant_msg.content == "Response"
        assert assistant_msg.role == "assistant"

    @pytest.mark.asyncio
    async def test_send_message_simple(self, chat_service: ChatService) -> None:
        """Test simple send message interface."""
        response = await chat_service.send_message_simple("Hello")

        assert response == "Response"

    @pytest.mark.asyncio
    async def test_send_message_new_session(self, chat_service: ChatService) -> None:
        """Test send message with new session creation."""
        response = await chat_service.send_message_simple(
            "Hello",
            session_id=None,  # Will create new session
        )

        assert response == "Response"

    @pytest.mark.asyncio
    async def test_send_message_session_not_found(self, chat_service: ChatService) -> None:
        """Test sending message to non-existent session."""
        with pytest.raises(ValueError, match="Session not found"):
            await chat_service.send_message(
                session_id="nonexistent",
                user_message="Hello",
            )

    def test_get_history(self, chat_service: ChatService) -> None:
        """Test getting history."""
        session = chat_service.create_session()

        history = chat_service.get_history(session.id)

        assert len(history) == 1  # System message

    def test_clear_history(self, chat_service: ChatService) -> None:
        """Test clearing history."""
        session = chat_service.create_session()

        count = chat_service.clear_history(session.id)

        assert count == 1  # System message deleted

    @pytest.mark.asyncio
    async def test_context_manager(self, chat_service: ChatService) -> None:
        """Test async context manager."""
        async with chat_service as service:
            assert service is not None


class TestChatServiceBuilder:
    """Tests for ChatServiceBuilder."""

    def test_build_default(self) -> None:
        """Test building with defaults."""
        with patch("app.application.builder.get_database") as mock_get_db, \
             patch("app.application.builder.get_settings") as mock_get_settings:

            # Create temp database
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = os.path.join(tmpdir, "test.db")
                db = Database(db_path)
                db.init_schema()
                mock_get_db.return_value = db

                # Mock settings
                mock_settings = MagicMock()
                mock_settings.api_key = "test-key"
                mock_settings.llm_model = "test-model"
                mock_settings.llm_base_url = "https://api.test.com/v1"
                mock_settings.llm_temperature = 0.7
                mock_settings.llm_timeout = 30
                mock_settings.llm_max_retries = 3
                mock_get_settings.return_value = mock_settings

                builder = ChatServiceBuilder()
                service = builder.build()

                assert service is not None
                db.close()

    def test_builder_fluent_api(self, temp_db: Database) -> None:
        """Test fluent API."""
        mock_llm = AsyncMock()
        mock_supervisor = MagicMock()

        builder = ChatServiceBuilder()
        builder.with_database(temp_db)
        builder.with_llm(mock_llm)
        builder.with_supervisor(mock_supervisor)
        builder.with_system_prompt("Custom prompt")

        service = builder.build()

        assert service is not None
