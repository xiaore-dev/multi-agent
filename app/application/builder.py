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
        """使用默认值初始化构建器。"""
        self._database: Database | None = None
        self._llm: CloudLLM | None = None
        self._supervisor: Supervisor | SupervisorAgent | None = None
        self._agents: list[tuple[BaseAgent, str, list[str]]] = []
        self._system_prompt: str = "You are a helpful assistant."
        self._max_concurrent: int = 3
        self._step_timeout: float = 300.0

    def with_database(self, db: Database) -> "ChatServiceBuilder":
        """设置数据库。

        Args:
            db: 数据库实例。

        Returns:
            Self 用于链式调用。
        """
        self._database = db
        return self

    def with_llm(self, llm: CloudLLM) -> "ChatServiceBuilder":
        """设置 LLM 客户端。

        Args:
            llm: LLM 客户端实例。

        Returns:
            Self 用于链式调用。
        """
        self._llm = llm
        return self

    def with_supervisor(self, supervisor: Supervisor) -> "ChatServiceBuilder":
        """设置 Supervisor（旧 Supervisor 类）。

        Args:
            supervisor: Supervisor 实例。

        Returns:
            Self 用于链式调用。
        """
        self._supervisor = supervisor
        return self

    def with_supervisor_agent(
        self, 
        supervisor: SupervisorAgent
    ) -> "ChatServiceBuilder":
        """设置 Supervisor Agent（新 SupervisorAgent）。

        Args:
            supervisor: SupervisorAgent 实例。

        Returns:
            Self 用于链式调用。
        """
        self._supervisor = supervisor
        return self

    def with_supervisor_settings(
        self,
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
    ) -> "ChatServiceBuilder":
        """设置 Supervisor 并发配置。

        Args:
            max_concurrent: 最大并发步骤执行数。
            step_timeout: 每个步骤的超时时间（秒）。

        Returns:
            Self 用于链式调用。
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
        """添加 Agent。

        Args:
            agent: Agent 实例。
            description: Agent 描述。
            capabilities: Agent 能力列表。

        Returns:
            Self 用于链式调用。
        """
        self._agents.append((agent, description, capabilities or []))
        return self

    def with_system_prompt(self, prompt: str) -> "ChatServiceBuilder":
        """设置系统提示词。

        Args:
            prompt: 系统提示词。

        Returns:
            Self 用于链式调用。
        """
        self._system_prompt = prompt
        return self

    def build(self) -> ChatService:
        """构建聊天服务。

        Returns:
            配置好的 ChatService 实例。
        """
        # 如果未设置则初始化数据库
        if self._database is None:
            self._database = get_database()
            self._database.init_schema()

        # 如果未设置则初始化 LLM
        if self._llm is None:
            settings = get_settings()
            self._llm = CloudLLM(settings)

        # 如果未设置则初始化 supervisor
        if self._supervisor is None:
            self._supervisor = Supervisor(
                self._llm,
                max_concurrent=self._max_concurrent,
                step_timeout=self._step_timeout,
            )

        # 注册 Agent（仅用于旧 Supervisor，SupervisorAgent 自行管理）
        if isinstance(self._supervisor, Supervisor):
            for agent, description, capabilities in self._agents:
                self._supervisor.register_agent(agent, description, capabilities)

        # 创建服务
        session_service = SessionService()
        chat_service = ChatService(
            session_service=session_service,
            supervisor=self._supervisor,
            system_prompt=self._system_prompt,
        )

        return chat_service

    @classmethod
    def create_default(cls) -> ChatService:
        """使用默认配置创建聊天服务。

        Returns:
            包含单个默认 Agent 的 ChatService。
        """
        builder = cls()
        return builder.build()
