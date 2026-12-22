"""Supervisor Agent - 父 Agent，负责调度 sub-agents。

职责：
1. 意图识别：规则引擎 + LLM 混合分析
2. 路由决策：决定是直接执行还是走 Planner 规划
3. 任务分发：协调子 Agent 执行
4. 结果综合：汇总各 Agent 输出
"""

import asyncio
import json
import logging
import re

from app.core.llm import BaseLLM, Message
from app.orchestrator.agent_registry import AgentRegistry
from app.orchestrator.schemas import AgentState, ExecutionRecord, TaskPlan, TaskStep

from .base import SimpleBaseAgent
from .prompts import get_system_prompt
from .schemas import AgentResult

logger = logging.getLogger(__name__)


class IntentType:
    """意图类型枚举。"""
    
    SIMPLE_QA = "simple_qa"           # 简单问答，直接执行
    COMPLEX_TASK = "complex_task"     # 复杂任务，需要规划
    RESEARCH = "research"             # 研究任务
    WRITING = "writing"               # 写作任务
    UNKNOWN = "unknown"               # 未知类型，需要 LLM 判断


class SupervisorAgent(SimpleBaseAgent):
    """父 Agent：负责意图识别和任务调度。
    
    意图识别采用规则 + LLM 混合策略：
    1. 规则引擎快速匹配已知模式
    2. 规则无法判断时，调用 LLM 进行语义分析
    
    作为父 Agent，负责：
    - 分析用户意图，判断任务复杂度
    - 简单问题直接路由到对应 Agent
    - 复杂任务调用 PlannerAgent 生成计划
    - 协调执行并综合结果
    """
    
    # 意图识别的系统提示词
    INTENT_PROMPT = """你是一个任务意图分析专家。你的任务是判断用户问题的复杂度。

只回答以下两个选项之一：
- simple：简单问答，单一问题，只需一次回答
- complex：复杂任务，需要多个步骤或多个工具协作

判断标准：
1. 如果问题只要求解释、定义、说明一个概念 → simple
2. 如果问题要求研究、分析、对比多个主题 → complex
3. 如果问题包含多个子任务（如"研究...并写报告"）→ complex
4. 如果问题要求生成完整的文档或报告 → complex

只回答 simple 或 complex，不要有其他内容。"""

    def __init__(
        self, 
        llm: BaseLLM, 
        name: str = "supervisor",
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
        use_llm_intent: bool = True,  # 是否使用 LLM 辅助意图识别
    ) -> None:
        """初始化 SupervisorAgent。
        
        Args:
            llm: LLM 客户端。
            name: Agent 名称（默认 "supervisor"）。
            max_concurrent: 最大并发执行数。
            step_timeout: 步骤超时时间（秒）。
            use_llm_intent: 是否在规则无法判断时使用 LLM。
        """
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("supervisor")
        self._registry = AgentRegistry()
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
        self._use_llm_intent = use_llm_intent
        self._state: AgentState | None = None
    
    @property
    def registry(self) -> AgentRegistry:
        """获取子 Agent 注册表。"""
        return self._registry
    
    def register_sub_agent(
        self,
        agent,
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> None:
        """注册子 Agent。
        
        Args:
            agent: 要注册的 Agent。
            description: Agent 描述。
            capabilities: Agent 能力列表。
        """
        self._registry.register(agent, description, capabilities)
        logger.info(f"[{self.name}] 已注册子 Agent: {agent.name}")
    
    async def run(self, task: str) -> AgentResult:
        """执行任务：意图识别 → 路由 → 执行 → 综合。
        
        Args:
            task: 用户任务描述。
            
        Returns:
            AgentResult 包含最终结果。
        """
        logger.info(f"[{self.name}] 收到任务: {task[:100]}...")
        
        # 处理空任务
        if not task or not task.strip():
            return AgentResult.fail(
                agent_name=self.name,
                error="任务不能为空。",
            )
        
        # 初始化状态
        self._state = AgentState(original_task=task)
        
        try:
            # 1. 意图识别（规则 + LLM 混合）
            intent = await self._analyze_intent(task)
            logger.info(f"[{self.name}] 意图识别结果: {intent}")
            
            # 2. 根据意图路由
            if intent == IntentType.SIMPLE_QA:
                # 简单问答，直接执行
                return await self._execute_direct(task)
            else:
                # 复杂任务，走 Planner 规划
                return await self._execute_with_planner(task)
            
        except Exception as e:
            error_msg = self._sanitize_error(str(e))
            logger.error(f"[{self.name}] 执行失败: {error_msg}")
            return AgentResult.fail(
                agent_name=self.name,
                error=error_msg,
            )
    
    async def _analyze_intent(self, task: str) -> str:
        """分析用户意图（规则 + LLM 混合）。
        
        策略：
        1. 先用规则引擎快速匹配
        2. 规则返回 unknown 时，调用 LLM 语义分析
        3. LLM 也无法判断时，默认复杂任务
        
        Args:
            task: 用户任务。
            
        Returns:
            意图类型。
        """
        # 1. 规则引擎分析
        rule_result = self._rule_based_analysis(task)
        if rule_result != IntentType.UNKNOWN:
            logger.debug(f"[{self.name}] 规则引擎判断: {rule_result}")
            return rule_result
        
        # 2. 规则无法判断，使用 LLM
        if self._use_llm_intent:
            llm_result = await self._llm_based_analysis(task)
            logger.debug(f"[{self.name}] LLM 判断: {llm_result}")
            return llm_result
        
        # 3. 默认复杂任务
        return IntentType.COMPLEX_TASK
    
    def _rule_based_analysis(self, task: str) -> str:
        """基于规则的意图分析。
        
        Args:
            task: 用户任务。
            
        Returns:
            意图类型。
        """
        # 复杂任务的关键词
        complex_keywords = [
            "并写", "并撰写", "并生成", "然后写", "之后写",  # 需要多步骤
            "研究并", "分析并", "调研并",                    # 研究 + 写作
            "综合", "汇总", "整理成报告",                    # 需要综合
            "分步骤", "按步骤", "逐步",                       # 明确需要规划
            "首先", "然后", "最后",                          # 多步骤描述
            "对比", "比较", "评估",                          # 需要分析
        ]
        
        # 简单问答的关键词
        simple_keywords = [
            "是什么", "什么是", "解释一下", "介绍一下",       # 定义类
            "怎么理解", "如何理解", "是什么意思",             # 解释类
            "有什么区别", "区别是什么",                       # 比较类（简单）
            "举个例子", "示例",                              # 示例类
            "如何使用", "怎么用", "用法",                     # 用法类
        ]
        
        # 检查复杂任务关键词
        for keyword in complex_keywords:
            if keyword in task:
                return IntentType.COMPLEX_TASK
        
        # 检查简单问答关键词
        for keyword in simple_keywords:
            if keyword in task:
                return IntentType.SIMPLE_QA
        
        # 根据任务长度判断
        if len(task) < 50:
            return IntentType.SIMPLE_QA
        
        # 无法确定
        return IntentType.UNKNOWN
    
    async def _llm_based_analysis(self, task: str) -> str:
        """基于 LLM 的意图分析。
        
        当规则引擎无法判断时，调用 LLM 进行语义分析。
        
        Args:
            task: 用户任务。
            
        Returns:
            意图类型。
        """
        try:
            messages = [
                Message(role="system", content=self.INTENT_PROMPT),
                Message(role="user", content=f"任务: {task}\n\n这个任务是简单还是复杂？"),
            ]
            
            response = await self._llm.generate(messages)
            content = response.content.strip().lower()
            
            # 解析 LLM 响应
            if "simple" in content:
                return IntentType.SIMPLE_QA
            elif "complex" in content:
                return IntentType.COMPLEX_TASK
            else:
                # 无法解析，默认复杂
                logger.warning(f"[{self.name}] LLM 返回无法解析: {content}")
                return IntentType.COMPLEX_TASK
                
        except Exception as e:
            logger.warning(f"[{self.name}] LLM 意图分析失败: {e}")
            return IntentType.COMPLEX_TASK
    
    async def _execute_direct(self, task: str) -> AgentResult:
        """直接执行简单任务（不经过 Planner）。
        
        Args:
            task: 用户任务。
            
        Returns:
            AgentResult。
        """
        logger.info(f"[{self.name}] 直接执行模式")
        
        # 选择合适的 Agent
        agent_name = self._select_agent_for_task(task)
        
        if not agent_name:
            return AgentResult.fail(
                agent_name=self.name,
                error="无法找到合适的 Agent 处理此任务。",
            )
        
        try:
            agent = self._registry.get(agent_name)
            result = await agent.run(task)
            
            if result.is_success:
                logger.info(f"[{self.name}] 任务完成，由 {agent_name} 执行")
                return AgentResult.success(
                    agent_name=self.name,
                    content=result.content,
                )
            else:
                return AgentResult.fail(
                    agent_name=self.name,
                    error=result.error,
                )
                
        except Exception as e:
            return AgentResult.fail(
                agent_name=self.name,
                error=str(e),
            )
    
    def _select_agent_for_task(self, task: str) -> str | None:
        """根据任务选择合适的 Agent。
        
        Args:
            task: 用户任务。
            
        Returns:
            Agent 名称，如果没有合适的则返回 None。
        """
        task_lower = task.lower()
        
        # 写作相关
        writing_keywords = ["写", "撰写", "生成报告", "写一份", "写个"]
        if any(kw in task for kw in writing_keywords) and "writer" in self._registry:
            # 检查是否是纯写作任务（没有研究需求）
            research_keywords = ["研究", "调研", "分析"]
            if not any(kw in task for kw in research_keywords):
                return "writer"
        
        # 研究相关 - 默认
        if "researcher" in self._registry:
            return "researcher"
        
        # 返回第一个可用的非 planner agent
        for name in self._registry.list_agent_names():
            if name != "planner":
                return name
        
        return None
    
    async def _execute_with_planner(self, task: str) -> AgentResult:
        """通过 Planner 规划后执行复杂任务。
        
        Args:
            task: 用户任务。
            
        Returns:
            AgentResult。
        """
        logger.info(f"[{self.name}] 规划执行模式")
        
        # 调用 Planner 生成计划
        plan = await self._create_plan(task)
        if not plan:
            return AgentResult.fail(
                agent_name=self.name,
                error="无法生成执行计划。",
            )
        self._state.plan = plan
        
        # 执行计划
        await self._execute_plan()
        
        # 检查失败
        if self._state.has_failures():
            failed = self._state.get_failed_steps()
            failed_steps = [r.step_id for r in failed]
            logger.warning(f"[{self.name}] 部分步骤失败: {failed_steps}")
        
        # 综合结果
        final_answer = await self._synthesize_result()
        
        if not final_answer:
            return AgentResult.fail(
                agent_name=self.name,
                error="未能生成有效结果。",
            )
        
        return AgentResult.success(
            agent_name=self.name,
            content=final_answer,
        )
    
    async def _create_plan(self, task: str) -> TaskPlan | None:
        """调用 PlannerAgent 生成执行计划。
        
        Args:
            task: 用户任务。
            
        Returns:
            TaskPlan 或 None（规划失败时）。
        """
        if "planner" not in self._registry:
            logger.error(f"[{self.name}] PlannerAgent 未注册")
            return None
        
        planner = self._registry.get("planner")
        
        # 准备输入：任务 + 可用 agents
        agent_names = self._registry.list_agent_names()
        # 排除 planner
        available_agents = [name for name in agent_names if name != "planner"]
        
        planner_input = f"""任务: {task}

可用的 Agents: {', '.join(available_agents)}

请根据任务需求，选择合适的 agents 并制定执行计划。"""
        
        result = await planner.run(planner_input)
        
        if not result.is_success:
            logger.error(f"[{self.name}] Planner 失败: {result.error}")
            return None
        
        try:
            # 解析 JSON 为 TaskPlan
            plan_data = self._parse_plan_json(result.content)
            
            # 验证 agents 存在
            available_set = set(agent_names)
            for step_data in plan_data["steps"]:
                if step_data["agent_name"] not in available_set:
                    logger.error(
                        f"[{self.name}] 计划中包含未知 Agent: {step_data['agent_name']}"
                    )
                    return None
            
            # 创建 TaskStep 对象
            steps = [
                TaskStep(
                    step_id=s["step_id"],
                    agent_name=s["agent_name"],
                    description=s["description"],
                    dependencies=s.get("dependencies", []),
                )
                for s in plan_data["steps"]
            ]
            
            plan = TaskPlan(original_task=task, steps=steps)
            logger.info(f"[{self.name}] 计划创建成功，共 {len(steps)} 个步骤")
            
            return plan
            
        except Exception as e:
            logger.error(f"[{self.name}] 解析计划失败: {e}")
            return None
    
    def _parse_plan_json(self, content: str) -> dict:
        """解析 LLM 响应中的计划 JSON。
        
        Args:
            content: LLM 响应内容。
            
        Returns:
            解析后的 JSON 数据。
        """
        # 移除 markdown 代码块
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)
        
        data = json.loads(content.strip())
        
        if "steps" not in data:
            raise ValueError("计划必须包含 'steps' 数组")
        
        return data
    
    async def _execute_plan(self) -> None:
        """执行计划（基于 DAG 的并发调度）。"""
        if not self._state or not self._state.plan:
            return
        
        # 并发控制信号量
        semaphore = asyncio.Semaphore(self._max_concurrent)
        
        # 运行中的任务
        running_tasks: dict[str, asyncio.Task] = {}
        
        # 安全迭代限制
        max_iterations = len(self._state.plan.steps) * 3 + 10
        iteration = 0
        
        while not self._is_execution_complete() and iteration < max_iterations:
            iteration += 1
            
            # 检查被阻塞的步骤
            blocked = self._state.plan.get_blocked_steps()
            for step in blocked:
                step.status = "skipped"
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="skipped",
                    error="依赖步骤失败",
                )
                self._state.add_execution_record(record)
                logger.warning(
                    f"[{self.name}] 步骤 {step.step_id} 因依赖失败而跳过"
                )
            
            # 获取就绪步骤
            ready_steps = self._state.plan.get_ready_steps()
            ready_steps = [s for s in ready_steps if s.step_id not in running_tasks]
            
            # 启动新任务
            for step in ready_steps:
                if len(running_tasks) >= self._max_concurrent:
                    break
                
                task = asyncio.create_task(
                    self._execute_step_with_semaphore(step, semaphore)
                )
                running_tasks[step.step_id] = task
                logger.info(f"[{self.name}] 启动步骤 {step.step_id}")
            
            # 等待至少一个任务完成
            if running_tasks:
                done, _ = await asyncio.wait(
                    running_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                
                # 移除已完成任务
                for step_id, task in list(running_tasks.items()):
                    if task in done:
                        del running_tasks[step_id]
                continue
            
            # 检查是否卡住
            if not ready_steps and not running_tasks:
                if self._state.has_failures():
                    logger.warning(f"[{self.name}] 因失败无法继续")
                    break
                else:
                    logger.error(f"[{self.name}] 无就绪步骤但无失败 - 可能死锁")
                    break
        
        # 取消剩余任务
        for step_id, task in running_tasks.items():
            if not task.done():
                task.cancel()
                logger.warning(f"[{self.name}] 取消任务 {step_id}")
    
    def _is_execution_complete(self) -> bool:
        """检查执行是否完成。"""
        if not self._state or not self._state.plan:
            return True
        
        terminal_states = {"completed", "failed", "skipped"}
        return all(s.status in terminal_states for s in self._state.plan.steps)
    
    async def _execute_step_with_semaphore(
        self,
        step: TaskStep,
        semaphore: asyncio.Semaphore,
    ) -> None:
        """带信号量和超时的步骤执行。"""
        async with semaphore:
            try:
                await asyncio.wait_for(
                    self._execute_step(step),
                    timeout=self._step_timeout,
                )
            except asyncio.TimeoutError:
                step.status = "failed"
                step.error = f"步骤执行超时（{self._step_timeout}秒）"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=step.error,
                )
                self._state.add_execution_record(record)
                logger.error(f"[{self.name}] 步骤 {step.step_id} 超时")
            
            except asyncio.CancelledError:
                step.status = "skipped"
                step.error = "任务已取消"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="skipped",
                    error="任务已取消",
                )
                self._state.add_execution_record(record)
                logger.warning(f"[{self.name}] 步骤 {step.step_id} 已取消")
                raise
            
            except Exception as e:
                step.status = "failed"
                step.error = f"执行错误: {e}"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=step.error,
                )
                self._state.add_execution_record(record)
                logger.error(f"[{self.name}] 步骤 {step.step_id} 错误: {e}")
    
    async def _execute_step(self, step: TaskStep) -> None:
        """执行单个步骤。"""
        logger.info(f"[{self.name}] 执行步骤: {step.step_id} ({step.agent_name})")
        
        step.status = "running"
        
        try:
            agent = self._registry.get(step.agent_name)
            input_data = self._prepare_step_input(step)
            
            result = await agent.run(input_data)
            
            if result.is_success:
                step.status = "completed"
                step.output_data = result.content
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="success",
                    input_summary=input_data[:200] if len(input_data) > 200 else input_data,
                    output_result=result.content,
                )
                logger.info(f"[{self.name}] 步骤 {step.step_id} 完成")
            else:
                step.status = "failed"
                step.error = result.error
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    input_summary=input_data[:200] if len(input_data) > 200 else input_data,
                    error=result.error,
                )
                logger.warning(f"[{self.name}] 步骤 {step.step_id} 失败: {result.error}")
            
            self._state.add_execution_record(record)
            
        except Exception as e:
            step.status = "failed"
            step.error = str(e)
            
            record = ExecutionRecord(
                step_id=step.step_id,
                agent_name=step.agent_name,
                status="failed",
                error=str(e),
            )
            self._state.add_execution_record(record)
            logger.error(f"[{self.name}] 步骤 {step.step_id} 异常: {e}")
    
    def _prepare_step_input(self, step: TaskStep) -> str:
        """准备步骤输入（包含依赖步骤的输出）。"""
        if not step.dependencies:
            return step.description
        
        parts = [f"任务: {step.description}"]
        
        for dep_id in step.dependencies:
            if self._state and self._state.plan:
                dep_step = self._state.plan.get_step(dep_id)
                if dep_step and dep_step.output_data:
                    parts.append(f"\n--- {dep_id} 的结果 ---")
                    parts.append(dep_step.output_data)
        
        return "\n".join(parts)
    
    async def _synthesize_result(self) -> str | None:
        """综合最终结果。"""
        if not self._state:
            return None
        
        # 如果有 Writer，用它来综合
        if "writer" in self._registry:
            writer = self._registry.get("writer")
            
            results = []
            for record in self._state.execution_records:
                if record.status == "success" and record.output_result:
                    results.append(f"=== {record.step_id} ({record.agent_name}) ===")
                    results.append(record.output_result)
            
            if not results:
                logger.warning(f"[{self.name}] 无结果可综合")
                return None
            
            synthesis_task = f"""原始任务: {self._state.original_task}

研究结果:
{chr(10).join(results)}

请综合以上内容，撰写最终的完整报告。"""
            
            result = await writer.run(synthesis_task)
            
            if result.is_success:
                logger.info(f"[{self.name}] 由 Writer 综合完成")
                return result.content
            else:
                logger.warning(f"[{self.name}] Writer 失败: {result.error}")
                # 回退到原始结果
                return "\n\n".join(results)
        
        # 无 Writer，返回最后一个成功结果
        for record in reversed(self._state.execution_records):
            if record.status == "success" and record.output_result:
                return record.output_result
        
        return None
    
    def _sanitize_error(self, error: str) -> str:
        """清理错误信息。"""
        if len(error) > 200:
            return error[:200] + "..."
        return error
    
    async def close(self) -> None:
        """关闭 Supervisor 及所有子 Agent。"""
        for agent_name in self._registry.list_agent_names():
            agent = self._registry.get(agent_name)
            if hasattr(agent, "close"):
                await agent.close()
        await super().close()
