"""AgentHub 主入口，使用 Streamlit UI。"""

import asyncio

import streamlit as st

from app.agents import (
    PlannerAgent,
    ResearchAgent,
    SupervisorAgent,
    WriterAgent,
)
from app.application import ChatService, ChatServiceBuilder
from app.core.config import get_settings
from app.core.llm import CloudLLM
from app.ui.components import render_execution_status, render_empty_state


def init_session_state() -> None:
    """Initialize Streamlit session state."""
    if "chat_service" not in st.session_state:
        st.session_state.chat_service = None
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "last_execution_state" not in st.session_state:
        st.session_state.last_execution_state = None


def create_supervisor_agent() -> SupervisorAgent:
    """Create SupervisorAgent with sub-agents.

    Returns:
        Configured SupervisorAgent with registered sub-agents.
    """
    settings = get_settings()
    llm = CloudLLM(settings)

    # Create supervisor (parent agent)
    supervisor = SupervisorAgent(
        llm=llm,
        max_concurrent=settings.supervisor_max_concurrent,
        step_timeout=settings.supervisor_step_timeout,
    )

    # Create sub-agents
    planner = PlannerAgent(llm)
    researcher = ResearchAgent(llm)
    writer = WriterAgent(llm)

    # Register sub-agents with supervisor
    supervisor.register_sub_agent(
        planner,
        description="任务规划，将复杂任务拆解为可执行步骤",
        capabilities=["planning", "decomposition", "scheduling"],
    )
    supervisor.register_sub_agent(
        researcher,
        description="技术研究，提供技术分析和知识解答",
        capabilities=["research", "analysis", "technical"],
    )
    supervisor.register_sub_agent(
        writer,
        description="撰写报告，综合研究结果生成结构化文档",
        capabilities=["writing", "reporting", "summarization"],
    )

    return supervisor


def create_chat_service() -> ChatService:
    """Create chat service with SupervisorAgent.

    Returns:
        Configured ChatService.
    """
    settings = get_settings()
    llm = CloudLLM(settings)
    supervisor = create_supervisor_agent()

    # Build service with supervisor agent
    builder = ChatServiceBuilder()
    service = (
        builder
        .with_llm(llm)
        .with_supervisor_agent(supervisor)
        .build()
    )

    return service


async def get_chat_service() -> ChatService:
    """Get or create chat service.

    Returns:
        ChatService instance.
    """
    if st.session_state.chat_service is None:
        st.session_state.chat_service = create_chat_service()
    return st.session_state.chat_service


def render_sidebar(chat_service: ChatService) -> None:
    """Render sidebar with session list."""
    with st.sidebar:
        st.title("AgentHub")
        st.caption("Multi-Agent Assistant")
        st.markdown("---")

        # Agent info - show sub-agents
        st.subheader("Active Agents")
        supervisor = chat_service.supervisor
        if hasattr(supervisor, "registry"):
            for info in supervisor.registry.list_agents():
                # Exclude planner from display
                if info.name == "planner":
                    continue
                st.caption(f"*{info.name}*: {info.description[:40]}...")
        st.markdown("---")

        # New session button
        if st.button("New Chat", use_container_width=True):
            session = chat_service.create_session()
            st.session_state.current_session_id = session.id
            st.rerun()

        st.markdown("---")

        # Session list
        st.subheader("Sessions")
        sessions = chat_service.list_sessions(limit=20)

        for session in sessions:
            col1, col2 = st.columns([4, 1])
            with col1:
                title = session.title or f"Chat {session.id[:8]}"
                is_active = st.session_state.current_session_id == session.id
                button_type = "primary" if is_active else "secondary"
                if st.button(
                    f"{title}",
                    key=f"session_{session.id}",
                    use_container_width=True,
                    type=button_type,
                ):
                    st.session_state.current_session_id = session.id
                    st.rerun()
            with col2:
                if st.button("X", key=f"delete_{session.id}", help="Delete"):
                    chat_service.delete_session(session.id)
                    if st.session_state.current_session_id == session.id:
                        st.session_state.current_session_id = None
                    st.rerun()


def render_chat(chat_service: ChatService) -> None:
    """Render main chat area."""
    if not st.session_state.current_session_id:
        render_empty_state()
        return

    session_id = st.session_state.current_session_id
    session = chat_service.get_session(session_id)

    if not session:
        st.error("Session not found.")
        st.session_state.current_session_id = None
        st.rerun()
        return

    # Title
    title = session.title or "New Chat"
    st.title(f"{title}")

    # Message history
    messages = chat_service.get_history(session_id)

    for msg in messages:
        if msg.role == "system":
            continue
        avatar = "user" if msg.role == "user" else "assistant"
        with st.chat_message(msg.role, avatar=avatar):
            st.markdown(msg.content)

    # Show last execution status if available
    if st.session_state.last_execution_state:
        render_execution_status(st.session_state.last_execution_state)

    # Chat input
    if prompt := st.chat_input("Type your message..."):
        with st.chat_message("user", avatar="user"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Get the AgentState from supervisor execution
                    state = asyncio.run(
                        chat_service.supervisor.execute(prompt)
                    )

                    # Store execution state
                    st.session_state.last_execution_state = state

                    # Display result
                    if state.final_answer:
                        st.markdown(state.final_answer)
                    else:
                        st.error("No response generated")

                    # Save to session
                    chat_service._session_service.add_message(
                        session_id=session_id,
                        role="user",
                        content=prompt,
                    )
                    chat_service._session_service.add_message(
                        session_id=session_id,
                        role="assistant",
                        content=state.final_answer or "No response",
                    )

                    # Show execution status
                    render_execution_status(state)

                except Exception as e:
                    st.error(f"Error: {e}")


def main() -> None:
    """Main entry point."""
    st.set_page_config(
        page_title="AgentHub",
        page_icon="",
        layout="wide",
    )

    init_session_state()

    try:
        chat_service = asyncio.run(get_chat_service())
        render_sidebar(chat_service)
        render_chat(chat_service)
    except Exception as e:
        st.error(f"Failed to initialize: {e}")
        st.info("Please check your .env configuration.")


if __name__ == "__main__":
    main()
