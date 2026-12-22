"""创建聊天服务及其依赖的构建器。"""

from typing import Callable

from app.agents import BaseAgent, SimpleBaseAgent, SupervisorAgent, ToolRegistry
from app.core.config import get_settings
from app.core.llm import CloudLLM
from app.orchestrator import Supervisor
from app.storage import Database, get_database

from .chat_service import ChatService
from .session_service import SessionService


class ChatServiceBuilder:
    """使用流式 API 构建 ChatService 的构建器。"""

    def __init__(self) -> None:
        """Initialize builder with defaults."""
        self._database: Database | None = None
        self._llm: CloudLLM | None = None
        self._supervisor: Supervisor | SupervisorAgent | None = None
        self._agents: list[tuple[BaseAgent, str, list[str]]] = []
        self._system_prompt: str = "You are a helpful assistant."
        self._max_concurrent: int = 3
        self._step_timeout: float = 300.0

    def with_database(self, db: Database) -> "ChatServiceBuilder":
        """Set database.

        Args:
            db: Database instance.

        Returns:
            Self for chaining.
        """
        self._database = db
        return self

    def with_llm(self, llm: CloudLLM) -> "ChatServiceBuilder":
        """Set LLM client.

        Args:
            llm: LLM client instance.

        Returns:
            Self for chaining.
        """
        self._llm = llm
        return self

    def with_supervisor(self, supervisor: Supervisor) -> "ChatServiceBuilder":
        """Set supervisor (old Supervisor class).

        Args:
            supervisor: Supervisor instance.

        Returns:
            Self for chaining.
        """
        self._supervisor = supervisor
        return self

    def with_supervisor_agent(
        self, 
        supervisor: SupervisorAgent
    ) -> "ChatServiceBuilder":
        """Set supervisor agent (new SupervisorAgent).

        Args:
            supervisor: SupervisorAgent instance.

        Returns:
            Self for chaining.
        """
        self._supervisor = supervisor
        return self

    def with_supervisor_settings(
        self,
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
    ) -> "ChatServiceBuilder":
        """Set supervisor concurrency settings.

        Args:
            max_concurrent: Maximum concurrent step executions.
            step_timeout: Timeout in seconds for each step.

        Returns:
            Self for chaining.
        """
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
        return self

    def with_agent(
        self,
        agent: BaseAgent,
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> "ChatServiceBuilder":
        """Add an agent.

        Args:
            agent: Agent instance.
            description: Agent description.
            capabilities: Agent capabilities.

        Returns:
            Self for chaining.
        """
        self._agents.append((agent, description, capabilities or []))
        return self

    def with_system_prompt(self, prompt: str) -> "ChatServiceBuilder":
        """Set system prompt.

        Args:
            prompt: System prompt.

        Returns:
            Self for chaining.
        """
        self._system_prompt = prompt
        return self

    def build(self) -> ChatService:
        """Build the chat service.

        Returns:
            Configured ChatService instance.
        """
        # Initialize database if not set
        if self._database is None:
            self._database = get_database()
            self._database.init_schema()

        # Initialize LLM if not set
        if self._llm is None:
            settings = get_settings()
            self._llm = CloudLLM(settings)

        # Initialize supervisor if not set
        if self._supervisor is None:
            self._supervisor = Supervisor(
                self._llm,
                max_concurrent=self._max_concurrent,
                step_timeout=self._step_timeout,
            )

        # Register agents (only for old Supervisor, SupervisorAgent manages its own)
        if isinstance(self._supervisor, Supervisor):
            for agent, description, capabilities in self._agents:
                self._supervisor.register_agent(agent, description, capabilities)

        # Create services
        session_service = SessionService()
        chat_service = ChatService(
            session_service=session_service,
            supervisor=self._supervisor,
            system_prompt=self._system_prompt,
        )

        return chat_service

    @classmethod
    def create_default(cls) -> ChatService:
        """Create chat service with default configuration.

        Returns:
            ChatService with single default agent.
        """
        builder = cls()
        return builder.build()
