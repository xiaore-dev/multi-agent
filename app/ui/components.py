"""AgentHub UI 组件。"""

import streamlit as st
from datetime import datetime


def format_timestamp(timestamp: str) -> str:
    """Format timestamp for display.

    Args:
        timestamp: ISO format timestamp string.

    Returns:
        Human-readable timestamp.
    """
    try:
        dt = datetime.fromisoformat(timestamp)
        return dt.strftime("%H:%M")
    except (ValueError, TypeError):
        return ""


def render_message(role: str, content: str) -> None:
    """Render a chat message.

    Args:
        role: Message role (user/assistant).
        content: Message content.
    """
    avatar = "👤" if role == "user" else "🤖"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)


def render_execution_status(state) -> None:
    """Render execution status for multi-agent workflow.

    Args:
        state: AgentState with execution information.
    """
    if not state or not state.plan:
        return

    with st.expander("🔄 Execution Status", expanded=True):
        # Plan overview
        st.markdown(f"**Plan:** {len(state.plan.steps)} steps")
        
        # Step status
        for step in state.plan.steps:
            col1, col2, col3 = st.columns([2, 3, 1])
            
            with col1:
                # Status icon
                if step.is_completed:
                    icon = "✅"
                elif step.is_failed:
                    icon = "❌"
                elif step.status == "running":
                    icon = "🔄"
                elif step.status == "skipped":
                    icon = "⏭️"
                else:
                    icon = "⏳"
                st.markdown(f"{icon} **{step.step_id}**")
            
            with col2:
                st.markdown(f"{step.agent_name}: {step.description}")
            
            with col3:
                st.caption(step.status)
        
        # Final answer
        if state.final_answer:
            st.markdown("---")
            st.markdown("**Final Answer:**")
            st.markdown(state.final_answer[:500] + "..." if len(state.final_answer) > 500 else state.final_answer)


def render_agent_info(registry) -> None:
    """Render information about registered agents.

    Args:
        registry: AgentRegistry with registered agents.
    """
    with st.expander("🤖 Active Agents", expanded=False):
        for name in registry.list_agent_names():
            info = registry.get_info(name)
            if info:
                st.markdown(f"**{name}**")
                st.caption(info.description)
                if info.capabilities:
                    st.caption(f"Capabilities: {', '.join(info.capabilities)}")


def render_empty_state() -> None:
    """Render welcome screen for new users."""
    st.markdown("""
    # 🤖 Welcome to AgentHub!

    Your multi-agent intelligent assistant.

    ## Getting Started

    👈 Click **➕ New Chat** in the sidebar to start a conversation.

    ## Features

    - **Multi-Agent**: Tasks are routed to specialized agents
    - **Concurrent Execution**: Independent tasks run in parallel
    - **Smart Planning**: Complex tasks are automatically decomposed
    - **Persistent History**: Your chats are saved automatically
    """)


def render_error(message: str) -> None:
    """Render error message.

    Args:
        message: Error message to display.
    """
    st.error(f"❌ {message}")
