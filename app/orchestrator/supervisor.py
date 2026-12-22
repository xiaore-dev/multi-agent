"""Supervisor for orchestrating multi-agent execution.

Stage 2: Sequential execution with dependency order.
Stage 3: Concurrent execution with DAG-based scheduling.

Features:
- DAG-based dependency scheduling
- Concurrent execution of independent steps
- Configurable max concurrency
- Step timeout support
- Failure isolation between branches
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
    """Orchestrates multi-agent task execution.
    
    Execution flow:
    1. Receive user task
    2. Create AgentState
    3. Call Planner to generate TaskPlan
    4. Execute steps with DAG-based concurrent scheduling
    5. Record execution results
    6. Synthesize final answer
    
    Stage 3 Features:
    - Concurrent execution of independent steps
    - Configurable max_concurrent limit
    - Per-step timeout
    - Failure isolation between branches
    """
    
    def __init__(
        self,
        llm: BaseLLM,
        registry: AgentRegistry | None = None,
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
    ) -> None:
        """Initialize Supervisor.
        
        Args:
            llm: LLM client for planning.
            registry: Agent registry. If None, creates new one.
            max_concurrent: Maximum number of concurrent step executions.
            step_timeout: Timeout in seconds for each step.
        """
        self._llm = llm
        self._registry = registry or AgentRegistry()
        self._planner = Planner(llm, self._registry)
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
    
    @property
    def registry(self) -> AgentRegistry:
        """Get agent registry."""
        return self._registry
    
    def register_agent(
        self,
        agent,
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> None:
        """Register an agent with the supervisor.
        
        Args:
            agent: Agent to register.
            description: Agent description.
            capabilities: Agent capabilities.
        """
        self._registry.register(agent, description, capabilities)
        logger.info(f"[Supervisor] Registered agent: {agent.name}")
    
    async def execute(self, task: str | Task) -> AgentState:
        """Execute a user task.
        
        Args:
            task: User's task description.
            
        Returns:
            AgentState with execution results.
            
        Raises:
            SupervisorError: If execution fails critically.
        """
        # Handle both string and Task object
        if isinstance(task, Task):
            task_str = task.description
        else:
            task_str = task
        logger.info(f"[Supervisor] Starting execution: {task_str[:100]}...")
        
        # 1. Create AgentState
        state = AgentState(original_task=task_str)
        
        try:
            # 2. Generate TaskPlan
            logger.info("[Supervisor] Generating plan...")
            state.plan = await self._planner.plan(task_str)
            logger.info(f"[Supervisor] Plan created with {len(state.plan.steps)} steps")
            
            # 3. Execute steps
            await self._execute_plan(state)
            
            # 4. Check for failures
            if state.has_failures():
                logger.warning("[Supervisor] Some steps failed")
                failed = state.get_failed_steps()
                failed_steps = [r.step_id for r in failed]
                logger.warning(f"[Supervisor] Failed steps: {failed_steps}")
            
            # 5. Synthesize final answer if we have results
            if state.plan and state.plan.all_completed():
                await self._synthesize_final_answer(state)
            elif not state.has_failures():
                # No failures but not all completed - this shouldn't happen
                logger.error("[Supervisor] Unexpected state: not all completed but no failures")
            
        except PlannerError as e:
            logger.error(f"[Supervisor] Planning failed: {e}")
            raise SupervisorError(f"Planning failed: {e}") from e
        except Exception as e:
            logger.error(f"[Supervisor] Execution failed: {e}")
            raise SupervisorError(f"Execution failed: {e}") from e
        
        return state
    
    async def _execute_plan(self, state: AgentState) -> None:
        """Execute all steps in the plan with concurrent scheduling.
        
        Uses DAG-based scheduling to execute independent steps concurrently.
        Steps with dependencies wait for their dependencies to complete.
        
        Args:
            state: Current execution state.
        """
        if not state.plan:
            return
        
        # Semaphore for limiting concurrency
        semaphore = asyncio.Semaphore(self._max_concurrent)
        
        # Track running tasks
        running_tasks: dict[str, asyncio.Task] = {}
        
        # Keep executing until all steps are done or no progress
        max_iterations = len(state.plan.steps) * 3 + 10  # Safety limit
        iteration = 0
        
        while not self._is_execution_complete(state) and iteration < max_iterations:
            iteration += 1
            
            # Check for steps blocked by failures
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
            
            # Get steps ready to execute
            ready_steps = state.plan.get_ready_steps()
            
            # Filter out already running steps
            ready_steps = [s for s in ready_steps if s.step_id not in running_tasks]
            
            # Start new tasks up to concurrency limit
            tasks_started_this_iteration = 0
            for step in ready_steps:
                if len(running_tasks) >= self._max_concurrent:
                    break
                
                # Create task for this step
                task = asyncio.create_task(
                    self._execute_step_with_semaphore(state, step, semaphore)
                )
                running_tasks[step.step_id] = task
                logger.info(f"[Supervisor] Started task for step {step.step_id}")
                tasks_started_this_iteration += 1
            
            # If we have running tasks, wait for at least one to complete
            if running_tasks:
                done, _ = await asyncio.wait(
                    running_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                
                # Remove completed tasks
                for step_id, task in list(running_tasks.items()):
                    if task in done:
                        del running_tasks[step_id]
                
                # Continue the loop to check for newly ready steps
                continue
            
            # Check if we're stuck (no ready steps, no running tasks)
            if not ready_steps and not running_tasks:
                if state.has_failures():
                    logger.warning("[Supervisor] Cannot make progress due to failures")
                    break
                else:
                    logger.error("[Supervisor] No steps ready but no failures - possible deadlock")
                    break
        
        if iteration >= max_iterations:
            logger.warning("[Supervisor] Reached max iterations")
        
        # Cancel any remaining running tasks
        for step_id, task in running_tasks.items():
            if not task.done():
                task.cancel()
                logger.warning(f"[Supervisor] Cancelled task {step_id}")
    
    def _is_execution_complete(self, state: AgentState) -> bool:
        """Check if execution is complete.
        
        Returns True if all steps are completed, failed, or skipped.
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
        """Execute a step with semaphore and timeout.
        
        Args:
            state: Current execution state.
            step: TaskStep to execute.
            semaphore: Semaphore for concurrency control.
        """
        async with semaphore:
            try:
                # Execute with timeout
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
                raise  # Re-raise to properly handle cancellation
            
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
        """Execute a single step.
        
        Args:
            state: Current execution state.
            step: TaskStep to execute.
        """
        logger.info(f"[Supervisor] Executing step: {step.step_id} ({step.agent_name})")
        
        # Mark step as running
        step.status = "running"
        
        try:
            # Get agent
            agent = self._registry.get(step.agent_name)
            
            # Prepare input
            input_data = self._prepare_step_input(state, step)
            
            # Execute agent
            result = await agent.run(input_data)
            
            # Record result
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
        """Prepare input for a step based on dependencies.
        
        Args:
            state: Current execution state.
            step: TaskStep to prepare input for.
            
        Returns:
            Input string for the agent.
        """
        # If no dependencies, use original task
        if not step.dependencies:
            return step.description
        
        # Otherwise, include outputs from dependencies
        parts = [f"Task: {step.description}"]
        
        for dep_id in step.dependencies:
            dep_step = state.plan.get_step(dep_id) if state.plan else None
            if dep_step and dep_step.output_data:
                parts.append(f"\n--- Result from {dep_id} ---")
                parts.append(dep_step.output_data)
        
        return "\n".join(parts)
    
    async def _synthesize_final_answer(self, state: AgentState) -> None:
        """Call WriterAgent to synthesize final answer.
        
        If a writer step already exists in the plan, use its output directly.
        Otherwise, call WriterAgent to synthesize from all results.
        
        Args:
            state: Current execution state.
        """
        # Check if writer was already a step in the plan
        if state.plan:
            for step in state.plan.steps:
                if step.agent_name == "writer" and step.is_completed and step.output_data:
                    # Writer already executed, use its output as final answer
                    state.final_answer = step.output_data
                    logger.info("[Supervisor] Using writer step output as final answer")
                    return
        
        if "writer" not in self._registry:
            logger.warning("[Supervisor] No writer agent registered, skipping synthesis")
            # Use the last step's output as final answer
            if state.plan and state.plan.steps:
                last_step = state.plan.steps[-1]
                state.final_answer = last_step.output_data
            return
        
        logger.info("[Supervisor] Synthesizing final answer...")
        
        try:
            writer = self._registry.get("writer")
            
            # Gather all results
            results = []
            for record in state.execution_records:
                if record.status == "success" and record.output_result:
                    results.append(f"=== {record.step_id} ({record.agent_name}) ===")
                    results.append(record.output_result)
            
            if not results:
                logger.warning("[Supervisor] No results to synthesize")
                return
            
            # Create synthesis task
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
                # Fallback to raw results
                state.final_answer = "\n\n".join(results)
                
        except Exception as e:
            logger.error(f"[Supervisor] Synthesis failed: {e}")
    
    async def close(self) -> None:
        """Close Supervisor and all registered agents."""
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
