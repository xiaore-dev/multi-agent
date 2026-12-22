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
        default_max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        """初始化 Supervisor。
        
        Args:
            llm: 用于规划的 LLM 客户端。
            registry: Agent 注册表。如果为 None，则创建新的。
            max_concurrent: 最大并发步骤执行数。
            step_timeout: 每个步骤的超时时间（秒）。
            default_max_retries: 默认最大重试次数。
            retry_delay: 重试延迟基数（秒），实际延迟 = retry_delay * (attempt + 1)。
        """
        self._llm = llm
        self._registry = registry or AgentRegistry()
        self._planner = Planner(llm, self._registry)
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
        self._default_max_retries = default_max_retries
        self._retry_delay = retry_delay
    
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
        """执行单个步骤（支持重试）。
        
        Args:
            state: 当前执行状态。
            step: 要执行的 TaskStep。
        """
        logger.info(f"[Supervisor] Executing step: {step.step_id} ({step.agent_name})")
        
        # 标记步骤为运行中
        step.status = "running"
        
        max_retries = step.max_retries if step.max_retries > 0 else self._default_max_retries
        
        # 重试循环
        for attempt in range(max_retries + 1):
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
                    state.add_execution_record(record)
                    return
                
                # 失败，判断是否重试
                step.retry_count = attempt + 1
                
                if attempt < max_retries and self._should_retry(step, result.error or ""):
                    delay = self._retry_delay * (attempt + 1)
                    logger.warning(
                        f"[Supervisor] Step {step.step_id} failed, "
                        f"retry {attempt + 1}/{max_retries} after {delay}s. Error: {result.error}"
                    )
                    await asyncio.sleep(delay)
                    continue
                else:
                    # 不重试或重试次数用尽，尝试降级
                    if step.fallback_agent and step.fallback_agent in self._registry:
                        fallback_result = await self._try_fallback(state, step, input_data)
                        if fallback_result and fallback_result.is_success:
                            step.status = "completed"
                            step.output_data = fallback_result.content
                            step.fallback_used = True
                            logger.info(f"[Supervisor] Step {step.step_id} completed via fallback")
                            return
                    
                    # 降级失败或无降级，标记失败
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
                    return
                    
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
                return
                
            except Exception as e:
                step.retry_count = attempt + 1
                error_msg = f"Execution error: {e}"
                
                if attempt < max_retries and self._should_retry(step, error_msg):
                    delay = self._retry_delay * (attempt + 1)
                    logger.warning(
                        f"[Supervisor] Step {step.step_id} exception, "
                        f"retry {attempt + 1}/{max_retries} after {delay}s"
                    )
                    await asyncio.sleep(delay)
                    continue
                
                step.status = "failed"
                step.error = error_msg
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=error_msg,
                )
                state.add_execution_record(record)
                logger.error(f"[Supervisor] Step {step.step_id} exception: {e}")
                return
    
    def _should_retry(self, step, error: str) -> bool:
        """判断是否应该重试。
        
        Args:
            step: 当前步骤。
            error: 错误信息。
            
        Returns:
            应该重试返回 True。
        """
        error_lower = error.lower()
        
        # 检查是否匹配重试条件
        for keyword in step.retry_on_errors:
            if keyword.lower() in error_lower:
                return True
        
        return False
    
    async def _try_fallback(self, state: AgentState, step, input_data: str):
        """尝试使用降级 Agent 执行。
        
        Args:
            state: 当前执行状态。
            step: 当前步骤。
            input_data: 输入数据。
            
        Returns:
            AgentResult 或 None。
        """
        if not step.fallback_agent or step.fallback_agent not in self._registry:
            return None
        
        logger.info(f"[Supervisor] Trying fallback agent: {step.fallback_agent}")
        
        try:
            fallback = self._registry.get(step.fallback_agent)
            return await fallback.run(input_data)
        except Exception as e:
            logger.error(f"[Supervisor] Fallback agent failed: {e}")
            return None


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
        """综合最终答案（支持部分结果）。
        
        如果有失败步骤但仍有部分成功结果，会生成带警告的部分报告。
        
        Args:
            state: 当前执行状态。
        """
        # 检查 writer 是否已是计划中的步骤
        if state.plan:
            for step in state.plan.steps:
                if step.agent_name == "writer" and step.is_completed and step.output_data:
                    state.final_answer = step.output_data
                    logger.info("[Supervisor] Using writer step output as final answer")
                    return
        
        if "writer" not in self._registry:
            logger.warning("[Supervisor] No writer agent registered, using partial results")
            # 使用部分结果作为最终答案
            successful = state.get_successful_results()
            
            if not successful:
                if state.has_failures():
                    failed_steps = state.get_failed_steps()
                    state.final_answer = "任务执行失败，无可用结果。\n\n失败步骤：\n"
                    for f in failed_steps:
                        state.final_answer += f"- {f.step_id}: {f.error}\n"
                return
            
            # 如果只有一个成功步骤，直接返回其输出
            if len(successful) == 1 and successful[0].output_result:
                state.final_answer = successful[0].output_result
            else:
                # 多个步骤，使用格式化的部分结果
                partial = state.get_partial_content()
                if partial:
                    if state.has_failures():
                        failed_steps = state.get_failed_steps()
                        warning = "\n\n⚠️ **注意：以下步骤失败，报告可能不完整：**\n"
                        for f in failed_steps:
                            warning += f"- {f.step_id}: {f.error}\n"
                        state.final_answer = warning + "\n\n---\n\n" + partial
                    else:
                        state.final_answer = partial
            return
        
        logger.info("[Supervisor] Synthesizing final answer...")
        
        # 收集所有成功的结果
        successful = state.get_successful_results()
        
        if not successful:
            logger.warning("[Supervisor] No successful results to synthesize")
            # 即使没有成功结果，也返回失败信息
            if state.has_failures():
                failed_steps = state.get_failed_steps()
                state.final_answer = "任务执行失败，无可用结果。\n\n失败步骤：\n"
                for f in failed_steps:
                    state.final_answer += f"- {f.step_id}: {f.error}\n"
            return
        
        # 构建综合任务
        results = []
        for record in successful:
            results.append(f"=== {record.step_id} ({record.agent_name}) ===")
            results.append(record.output_result or "")
        
        if state.has_failures():
            # 有失败，生成带警告的部分报告
            failed_steps = state.get_failed_steps()
            warning_parts = ["以下步骤失败，报告可能不完整："]
            for f in failed_steps:
                warning_parts.append(f"- {f.step_id}: {f.error}")
            warning = "\n".join(warning_parts)
            
            synthesis_task = f"""Based on the following PARTIAL results, create a comprehensive report.

⚠️ WARNING: {warning}

Original Task: {state.original_task}

Available Results:
{chr(10).join(results)}

Please:
1. Create a well-structured report from available data
2. Clearly note which sections are incomplete due to failed steps
3. Provide what insights you can from the partial results
4. Be honest about limitations"""
        else:
            synthesis_task = f"""Based on the following research results, create a comprehensive report:

Original Task: {state.original_task}

Research Results:
{chr(10).join(results)}

Please synthesize these findings into a well-structured final report."""
        
        try:
            writer = self._registry.get("writer")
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
            # 回退到原始结果
            state.final_answer = "\n\n".join(results)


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
