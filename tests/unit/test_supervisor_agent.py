"""SupervisorAgent 和 PlannerAgent 测试。"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents import PlannerAgent, SupervisorAgent, ResearchAgent, WriterAgent
from app.agents.schemas import AgentResult
from app.core.llm import LLMResponse


class TestPlannerAgent:
    """PlannerAgent 测试。"""

    def test_agent_name(self):
        """测试默认 Agent 名称。"""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = PlannerAgent(llm)
            
            assert agent.name == "planner"
            
    def test_custom_agent_name(self):
        """测试自定义 Agent 名称。"""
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
        """测试空任务处理。"""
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
        """测试成功规划。"""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = PlannerAgent(llm)
            
            # Mock LLM 响应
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
    """SupervisorAgent 测试。"""

    def test_agent_name(self):
        """测试默认 Agent 名称。"""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            agent = SupervisorAgent(llm)
            
            assert agent.name == "supervisor"

    def test_register_sub_agent(self):
        """测试注册子 Agent。"""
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
        """测试注册多个子 Agent。"""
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
        """测试空任务处理。"""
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
    async def test_run_without_agents(self):
        """测试没有注册任何 Agent 时的处理。"""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            supervisor = SupervisorAgent(llm)
            # 没有注册任何 Agent
            
            result = await supervisor.run("测试任务")
            
            assert result.is_failed
            assert "Agent" in result.error  # 找不到合适的 Agent

    @pytest.mark.asyncio
    async def test_run_simple_task_direct(self):
        """测试简单任务直接执行（不经过 Planner）。"""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            supervisor = SupervisorAgent(llm)
            researcher = ResearchAgent(llm)
            supervisor.register_sub_agent(researcher, "研究")
            
            # Mock LLM 响应
            mock_response = LLMResponse(
                content="Python 是一种高级编程语言。",
                model="test",
                token_usage=None,
                finish_reason="stop",
            )
            
            with patch.object(llm, "generate", new_callable=AsyncMock, return_value=mock_response):
                # 简单问答，应该直接执行
                result = await supervisor.run("Python 是什么？")
                
                assert result.is_success

    @pytest.mark.asyncio
    async def test_context_manager(self):
        """测试异步上下文管理器。"""
        with pytest.MonkeyPatch.context() as m:
            m.setenv("LLM_API_KEY", "test-key")
            from app.core.config import get_settings
            from app.core.llm import CloudLLM
            
            settings = get_settings()
            llm = CloudLLM(settings)
            
            async with SupervisorAgent(llm) as agent:
                assert agent.name == "supervisor"
