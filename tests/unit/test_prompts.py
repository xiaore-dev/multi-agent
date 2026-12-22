"""Tests for prompts module."""

import pytest

from app.agents.prompts import (
    SystemPrompts,
    get_system_prompt,
    build_user_prompt,
)


class TestSystemPrompts:
    """Tests for SystemPrompts."""

    def test_researcher_prompt_exists(self) -> None:
        """Test researcher prompt exists and is not empty."""
        assert SystemPrompts.RESEARCHER
        assert len(SystemPrompts.RESEARCHER) > 100

    def test_planner_prompt_exists(self) -> None:
        """Test planner prompt exists."""
        assert SystemPrompts.PLANNER

    def test_writer_prompt_exists(self) -> None:
        """Test writer prompt exists."""
        assert SystemPrompts.WRITER

    def test_supervisor_prompt_exists(self) -> None:
        """Test supervisor prompt exists."""
        assert SystemPrompts.SUPERVISOR

    def test_researcher_prompt_contains_key_content(self) -> None:
        """Test researcher prompt contains expected content."""
        prompt = SystemPrompts.RESEARCHER
        # 中文提示词的关键词检查
        assert "技术研究员" in prompt
        assert "理解" in prompt
        assert "不确定" in prompt

    def test_planner_prompt_contains_key_content(self) -> None:
        """Test planner prompt contains expected content."""
        prompt = SystemPrompts.PLANNER
        assert "任务规划专家" in prompt
        assert "steps" in prompt.lower()

    def test_writer_prompt_contains_key_content(self) -> None:
        """Test writer prompt contains expected content."""
        prompt = SystemPrompts.WRITER
        assert "撰写师" in prompt
        assert "报告" in prompt


class TestGetSystemPrompt:
    """Tests for get_system_prompt function."""

    def test_get_researcher_prompt(self) -> None:
        """Test getting researcher prompt."""
        prompt = get_system_prompt("researcher")
        assert prompt == SystemPrompts.RESEARCHER

    def test_get_supervisor_prompt(self) -> None:
        """Test getting supervisor prompt."""
        prompt = get_system_prompt("supervisor")
        assert prompt == SystemPrompts.SUPERVISOR

    def test_get_prompt_case_insensitive(self) -> None:
        """Test that agent type is case insensitive."""
        assert get_system_prompt("RESEARCHER") == SystemPrompts.RESEARCHER
        assert get_system_prompt("Researcher") == SystemPrompts.RESEARCHER

    def test_unknown_agent_type_raises(self) -> None:
        """Test that unknown agent type raises error."""
        with pytest.raises(ValueError, match="未知的 Agent 类型"):
            get_system_prompt("unknown_agent")

    def test_error_message_lists_available_types(self) -> None:
        """Test error message lists available agent types."""
        with pytest.raises(ValueError) as exc_info:
            get_system_prompt("invalid")

        error_msg = str(exc_info.value)
        assert "researcher" in error_msg
        assert "planner" in error_msg
        assert "writer" in error_msg
        assert "supervisor" in error_msg


class TestBuildUserPrompt:
    """Tests for build_user_prompt function."""

    def test_simple_task(self) -> None:
        """Test building prompt with simple task."""
        prompt = build_user_prompt("Python 是什么?")

        assert prompt == "Python 是什么?"

    def test_task_with_context(self) -> None:
        """Test building prompt with context."""
        prompt = build_user_prompt(
            task="解释这段代码",
            context="这是一个 Python 函数",
        )

        # 中文格式
        assert "背景: 这是一个 Python 函数" in prompt
        assert "任务: 解释这段代码" in prompt

    def test_empty_context_ignored(self) -> None:
        """Test that empty context is ignored."""
        prompt = build_user_prompt(task="测试任务", context=None)

        assert prompt == "测试任务"
        assert "背景:" not in prompt
