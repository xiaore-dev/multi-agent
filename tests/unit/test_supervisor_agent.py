"""Tests for SupervisorAgent and PlannerAgent."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents import PlannerAgent, SupervisorAgent, ResearchAgent, WriterAgent
from app.agents.schemas import AgentResult
from app.core.llm import LLMResponse


class TestPlannerAgent:
    """Tests for PlannerAgent."""

    def test_agent_name(self):
        """Test default agent name."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = PlannerAgent(llm)
            
            assert agent.name == "planner"
            
    def test_custom_agent_name(self):
        """Test custom agent name."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = PlannerAgent(llm, name="custom_planner")
            
            assert agent.name == "custom_planner"

    @pytest.mark.asyncio
    async def test_run_empty_task(self):
        """Test run with empty task."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = PlannerAgent(llm)
            
            result = await agent.run("")
            
            assert result.is_failed
            assert "空" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_success(self):
        """Test successful planning."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = PlannerAgent(llm)
            
            # Mock LLM response
            mock_response = LLMResponse(
                content='{"steps": [{"step_id": "step_1", "agent_name": "researcher", "description": "测试", "dependencies": []}]}',
                model="test",
                token_usage=None,
                finish_reason="stop",
            )
            
            with patch.object(llm, "generate", new_callable=AsyncMock, return_value=mock_response):
                result = await agent.run("测试任务")
                
                assert result.is_success
                assert "steps" in result.content


class TestSupervisorAgent:
    """Tests for SupervisorAgent."""

    def test_agent_name(self):
        """Test default agent name."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = SupervisorAgent(llm)
            
            assert agent.name == "supervisor"

    def test_register_sub_agent(self):
        """Test registering sub-agent."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            supervisor = SupervisorAgent(llm)
            planner = PlannerAgent(llm)
            
            supervisor.register_sub_agent(planner, "任务规划")
            
            assert "planner" in supervisor.registry.list_agent_names()

    def test_register_multiple_sub_agents(self):
        """Test registering multiple sub-agents."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            supervisor = SupervisorAgent(llm)
            planner = PlannerAgent(llm)
            researcher = ResearchAgent(llm)
            writer = WriterAgent(llm)
            
            supervisor.register_sub_agent(planner, "规划")
            supervisor.register_sub_agent(researcher, "研究")
            supervisor.register_sub_agent(writer, "撰写")
            
            names = supervisor.registry.list_agent_names()
            assert "planner" in names
            assert "researcher" in names
            assert "writer" in names

    @pytest.mark.asyncio
    async def test_run_empty_task(self):
        """Test run with empty task."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = SupervisorAgent(llm)
            
            result = await agent.run("")
            
            assert result.is_failed
            assert "空" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_run_without_planner(self):
        """Test run without planner registered."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            supervisor = SupervisorAgent(llm)
            # No planner registered
            
            result = await supervisor.run("测试任务")
            
            assert result.is_failed
            assert "计划" in result.error  # 中文错误消息

    @pytest.mark.asyncio
    async def test_context_manager(self):
        """Test async context manager."""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            async with SupervisorAgent(llm) as agent:
                assert agent.name == "supervisor"
