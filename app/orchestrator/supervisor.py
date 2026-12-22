"""多 Agent 执行协调器。

Stage 2：按依赖顺序执行。
Stage 3：基于 DAG 的并发调度执行。

特性：
- 基于 DAG 的依赖调度
- 独立步骤并发执行
- 可配置最大并发数
- 步骤超时支持
- 分支间故障隔离
"""

import asyncio
import logging

from app.core.llm import BaseLLM

from .agent_registry import AgentRegistry, AgentNotFoundError
from .planner import Planner, PlannerError
from .schemas import AgentState, ExecutionRecord, TaskPlan, Task

logger = logging.getLogger(__name__)


class SupervisorError(Exception):
    """Supervisor 执行失败时抛出。"""
    pass


class Supervisor:
    """协调多 Agent 任务执行。
    
    执行流程：
    1. 接收用户任务
    2. 创建 AgentState
    3. 调用 Planner 生成 TaskPlan
    4. 使用基于 DAG 的并发调度执行步骤
    5. 记录执行结果
    6. 综合最终答案
    
    Stage 3 特性：
    - 独立步骤并发执行
    - 可配置 max_concurrent 限制
    - 每步骤超时
    - 分支间故障隔离
    """
    
    def __init__(
        self,
        llm: BaseLLM,
        registry: AgentRegistry | None = None,
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
    ) -> None:
        """初始化 Supervisor。
        
        Args:
            llm: 用于规划的 LLM 客户端。
            registry: Agent 注册表。如果为 None，则创建新的。
            max_concurrent: 最大并发步骤执行数。
            step_timeout: 每个步骤的超时时间（秒）。
        """
        self._llm = llm
        self._registry = registry or AgentRegistry()
        self._planner = Planner(llm, self._registry)
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
    
    @property
    def registry(self) -> AgentRegistry:
        """获取 Agent 注册表。"""
        return self._registry
    
    def register_agent(
        self,
        agent,
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> None:
        """向 Supervisor 注册 Agent。
        
        Args:
            agent: 要注册的 Agent。
            description: Agent 描述。
            capabilities: Agent 能力列表。
        """
        self._registry.register(agent, description, capabilities)
        logger.info(f"[Supervisor] Registered agent: {agent.name}")
    
    async def execute(self, task: str | Task) -> AgentState:
        """执行用户任务。
        
        Args:
            task: 用户任务描述。
            
        Returns:
            包含执行结果的 AgentState。
            
        Raises:
            SupervisorError: 执行严重失败时。
        """
        # 处理字符串和 Task 对象
        if isinstance(task, Task):
            task_str = task.description
        else:
            task_str = task
        logger.info(f"[Supervisor] Starting execution: {task_str[:100]}...")
        
        # 1. 创建 AgentState
        state = AgentState(original_task=task_str)
        
        try:
            # 2. 生成 TaskPlan
            logger.info("[Supervisor] Generating plan...")
            state.plan = await self._planner.plan(task_str)
            logger.info(f"[Supervisor] Plan created with {len(state.plan.steps)} steps")
            
            # 3. 执行步骤
            await self._execute_plan(state)
            
            # 4. 检查失败
            if state.has_failures():
                logger.warning("[Supervisor] Some steps failed")
                failed = state.get_failed_steps()
                failed_steps = [r.step_id for r in failed]
                logger.warning(f"[Supervisor] Failed steps: {failed_steps}")
            
            # 5. 如果有结果则综合最终答案
            if state.plan and state.plan.all_completed():
                await self._synthesize_final_answer(state)
            elif not state.has_failures():
                # 无失败但未全部完成 - 不应发生
                logger.error("[Supervisor] Unexpected state: not all completed but no failures")
            
        except PlannerError as e:
            logger.error(f"[Supervisor] Planning failed: {e}")
            raise SupervisorError(f"Planning failed: {e}") from e
        except Exception as e:
            logger.error(f"[Supervisor] Execution failed: {e}")
            raise SupervisorError(f"Execution failed: {e}") from e
        
        return state
    
    async def _execute_plan(self, state: AgentState) -> None:
        """使用并发调度执行计划中的所有步骤。
        
        使用基于 DAG 的调度来并发执行独立步骤。
        有依赖关系的步骤等待其依赖项完成。
        
        Args:
            state: 当前执行状态。
        """
        if not state.plan:
            return
        
        # 用于限制并发的信号量
        semaphore = asyncio.Semaphore(self._max_concurrent)
        
        # 跟踪运行中的任务
        running_tasks: dict[str, asyncio.Task] = {}
        
        # 持续执行直到所有步骤完成或无进展
        max_iterations = len(state.plan.steps) * 3 + 10  # 安全限制
        iteration = 0
        
        while not self._is_execution_complete(state) and iteration < max_iterations:
            iteration += 1
            
            # 检查被失败阻塞的步骤
            blocked = state.plan.get_blocked_steps()
            for step in blocked:
                step.status = "skipped"
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="skipped",
                    error="Dependency failed",
                )
                state.add_execution_record(record)
                logger.warning(f"[Supervisor] Step {step.step_id} skipped due to failed dependency")
            
            # 获取准备执行的步骤
            ready_steps = state.plan.get_ready_steps()
            
            # 过滤掉已运行的步骤
            ready_steps = [s for s in ready_steps if s.step_id not in running_tasks]
            
            # 启动新任务直到达到并发限制
            tasks_started_this_iteration = 0
            for step in ready_steps:
                if len(running_tasks) >= self._max_concurrent:
                    break
                
                # 为此步骤创建任务
                task = asyncio.create_task(
                    self._execute_step_with_semaphore(state, step, semaphore)
                )
                running_tasks[step.step_id] = task
                logger.info(f"[Supervisor] Started task for step {step.step_id}")
                tasks_started_this_iteration += 1
            
            # 如果有运行中的任务，等待至少一个完成
            if running_tasks:
                done, _ = await asyncio.wait(
                    running_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                
                # 移除已完成的任务
                for step_id, task in list(running_tasks.items()):
                    if task in done:
                        del running_tasks[step_id]
                
                # 继续循环检查新准备好的步骤
                continue
            
            # 检查是否卡住（无准备好的步骤，无运行中的任务）
            if not ready_steps and not running_tasks:
                if state.has_failures():
                    logger.warning("[Supervisor] Cannot make progress due to failures")
                    break
                else:
                    logger.error("[Supervisor] No steps ready but no failures - possible deadlock")
                    break
        
        if iteration >= max_iterations:
            logger.warning("[Supervisor] Reached max iterations")
        
        # 取消所有剩余的运行中任务
        for step_id, task in running_tasks.items():
            if not task.done():
                task.cancel()
                logger.warning(f"[Supervisor] Cancelled task {step_id}")
    
    def _is_execution_complete(self, state: AgentState) -> bool:
        """检查执行是否完成。
        
        如果所有步骤已完成、失败或跳过，则返回 True。
        """
        if not state.plan:
            return True
        
        terminal_states = {"completed", "failed", "skipped"}
        return all(s.status in terminal_states for s in state.plan.steps)
    
    async def _execute_step_with_semaphore(
        self,
        state: AgentState,
        step,
        semaphore: asyncio.Semaphore,
    ) -> None:
        """使用信号量和超时执行步骤。
        
        Args:
            state: 当前执行状态。
            step: 要执行的 TaskStep。
            semaphore: 用于并发控制的信号量。
        """
        async with semaphore:
            try:
                # 带超时执行
                await asyncio.wait_for(
                    self._execute_step(state, step),
                    timeout=self._step_timeout,
                )
            except asyncio.TimeoutError:
                step.status = "failed"
                step.error = f"Step timed out after {self._step_timeout}s"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=step.error,
                )
                state.add_execution_record(record)
                logger.error(f"[Supervisor] Step {step.step_id} timed out")
            
            except asyncio.CancelledError:
                step.status = "skipped"
                step.error = "Task cancelled"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="skipped",
                    error="Task cancelled",
                )
                state.add_execution_record(record)
                logger.warning(f"[Supervisor] Step {step.step_id} cancelled")
                raise  # 重新抛出以正确处理取消
            
            except Exception as e:
                step.status = "failed"
                step.error = f"Unexpected error: {e}"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=step.error,
                )
                state.add_execution_record(record)
                logger.error(f"[Supervisor] Step {step.step_id} error: {e}")
    
    async def _execute_step(self, state: AgentState, step) -> None:
        """执行单个步骤。
        
        Args:
            state: 当前执行状态。
            step: 要执行的 TaskStep。
        """
        logger.info(f"[Supervisor] Executing step: {step.step_id} ({step.agent_name})")
        
        # 标记步骤为运行中
        step.status = "running"
        
        try:
            # 获取 Agent
            agent = self._registry.get(step.agent_name)
            
            # 准备输入
            input_data = self._prepare_step_input(state, step)
            
            # 执行 Agent
            result = await agent.run(input_data)
            
            # 记录结果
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
                logger.info(f"[Supervisor] Step {step.step_id} completed")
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
                logger.warning(f"[Supervisor] Step {step.step_id} failed: {result.error}")
            
            state.add_execution_record(record)
            
        except AgentNotFoundError as e:
            step.status = "failed"
            step.error = str(e)
            
            record = ExecutionRecord(
                step_id=step.step_id,
                agent_name=step.agent_name,
                status="failed",
                error=str(e),
            )
            state.add_execution_record(record)
            logger.error(f"[Supervisor] Agent not found: {step.agent_name}")
            
        except Exception as e:
            step.status = "failed"
            error_msg = f"Execution error: {e}"
            step.error = error_msg
            
            record = ExecutionRecord(
                step_id=step.step_id,
                agent_name=step.agent_name,
                status="failed",
                error=error_msg,
            )
            state.add_execution_record(record)
            logger.error(f"[Supervisor] Step {step.step_id} exception: {e}")
    
    def _prepare_step_input(self, state: AgentState, step) -> str:
        """根据依赖关系准备步骤输入。
        
        Args:
            state: 当前执行状态。
            step: 要准备输入的 TaskStep。
            
        Returns:
            Agent 的输入字符串。
        """
        # 如果无依赖，使用原始任务
        if not step.dependencies:
            return step.description
        
        # 否则，包含依赖项的输出
        parts = [f"Task: {step.description}"]
        
        for dep_id in step.dependencies:
            dep_step = state.plan.get_step(dep_id) if state.plan else None
            if dep_step and dep_step.output_data:
                parts.append(f"\n--- Result from {dep_id} ---")
                parts.append(dep_step.output_data)
        
        return "\n".join(parts)
    
    async def _synthesize_final_answer(self, state: AgentState) -> None:
        """调用 WriterAgent 综合最终答案。
        
        如果计划中已存在 writer 步骤，直接使用其输出。
        否则，调用 WriterAgent 从所有结果中综合。
        
        Args:
            state: 当前执行状态。
        """
        # 检查 writer 是否已是计划中的步骤
        if state.plan:
            for step in state.plan.steps:
                if step.agent_name == "writer" and step.is_completed and step.output_data:
                    # Writer 已执行，使用其输出作为最终答案
                    state.final_answer = step.output_data
                    logger.info("[Supervisor] Using writer step output as final answer")
                    return
        
        if "writer" not in self._registry:
            logger.warning("[Supervisor] No writer agent registered, skipping synthesis")
            # 使用最后步骤的输出作为最终答案
            if state.plan and state.plan.steps:
                last_step = state.plan.steps[-1]
                state.final_answer = last_step.output_data
            return
        
        logger.info("[Supervisor] Synthesizing final answer...")
        
        try:
            writer = self._registry.get("writer")
            
            # 收集所有结果
            results = []
            for record in state.execution_records:
                if record.status == "success" and record.output_result:
                    results.append(f"=== {record.step_id} ({record.agent_name}) ===")
                    results.append(record.output_result)
            
            if not results:
                logger.warning("[Supervisor] No results to synthesize")
                return
            
            # 创建综合任务
            synthesis_task = f"""Based on the following research results, create a comprehensive report:

Original Task: {state.original_task}

Research Results:
{chr(10).join(results)}

Please synthesize these findings into a well-structured final report."""
            
            result = await writer.run(synthesis_task)
            
            if result.is_success:
                state.final_answer = result.content
                logger.info("[Supervisor] Final answer synthesized")
            else:
                logger.warning(f"[Supervisor] Writer failed: {result.error}")
                # 回退到原始结果
                state.final_answer = "\n\n".join(results)
                
        except Exception as e:
            logger.error(f"[Supervisor] Synthesis failed: {e}")
    
    async def close(self) -> None:
        """关闭 Supervisor 和所有已注册的 Agent。"""
        for agent_name in self._registry.list_agent_names():
            agent = self._registry.get(agent_name)
            if hasattr(agent, "close"):
                await agent.close()
        await self._llm.close()
    
    async def __aenter__(self) -> "Supervisor":
        """异步上下文管理器入口。"""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """异步上下文管理器出口。"""
        await self.close()
