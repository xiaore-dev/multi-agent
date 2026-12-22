"""AgentHub UI 组件。"""

import streamlit as st
from datetime import datetime


def format_timestamp(timestamp: str) -> str:
    """格式化时间戳用于显示。

    Args:
        timestamp: ISO 格式时间戳字符串。

    Returns:
        人类可读的时间戳。
    """
    try:
        dt = datetime.fromisoformat(timestamp)
        return dt.strftime("%H:%M")
    except (ValueError, TypeError):
        return ""


def render_message(role: str, content: str) -> None:
    """渲染聊天消息。

    Args:
        role: 消息角色（user/assistant）。
        content: 消息内容。
    """
    avatar = "👤" if role == "user" else "🤖"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)


def render_execution_status(state) -> None:
    """渲染多 Agent 工作流的执行状态。

    Args:
        state: 包含执行信息的 AgentState。
    """
    if not state or not state.plan:
        return

    with st.expander("🔄 Execution Status", expanded=True):
        # 计划概览
        st.markdown(f"**Plan:** {len(state.plan.steps)} steps")
        
        # 步骤状态
        for step in state.plan.steps:
            col1, col2, col3 = st.columns([2, 3, 1])
            
            with col1:
                # 状态图标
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
        
        # 最终答案
        if state.final_answer:
            st.markdown("---")
            st.markdown("**Final Answer:**")
            st.markdown(state.final_answer[:500] + "..." if len(state.final_answer) > 500 else state.final_answer)


def render_agent_info(registry) -> None:
    """渲染已注册 Agent 的信息。

    Args:
        registry: 包含已注册 Agent 的 AgentRegistry。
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
    """为新用户渲染欢迎界面。"""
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
    """渲染错误消息。

    Args:
        message: 要显示的错误消息。
    """
    st.error(f"❌ {message}")
