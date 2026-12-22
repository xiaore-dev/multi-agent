"""Supervisor Agent - 负责协调子 Agent 的父 Agent。"""

import asyncio
import json
import logging

from app.core.llm import BaseLLM
from app.orchestrator.agent_registry import AgentRegistry
from app.orchestrator.schemas import AgentState, ExecutionRecord, TaskPlan, TaskStep

from .base import SimpleBaseAgent
from .prompts import get_system_prompt
from .schemas import AgentResult

logger = logging.getLogger(__name__)


class SupervisorAgent(SimpleBaseAgent):
    """Parent Agent: 调度 sub-agents 完成任务.
    
    作为父 Agent，负责：
    - 接收用户任务
    - 调用 PlannerAgent 生成计划
    - 按 plan 分发任务给子 Agents
    - 综合结果返回
    
    与原 Supervisor 的区别：
    - SupervisorAgent 是 Agent，继承 SimpleBaseAgent
    - 可以像其他 Agent 一样被注册和使用
    - 保留原有的调度逻辑
    """
    
    def __init__(
        self, 
        llm: BaseLLM, 
        name: str = "supervisor",
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
    ) -> None:
        """Initialize SupervisorAgent.
        
        Args:
            llm: LLM client.
            name: Agent name (default: "supervisor").
            max_concurrent: Maximum concurrent step executions.
            step_timeout: Timeout in seconds for each step.
        """
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("supervisor")
        self._registry = AgentRegistry()
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
        self._state: AgentState | None = None
    
    @property
    def registry(self) -> AgentRegistry:
        """Get sub-agent registry."""
        return self._registry
    
    def register_sub_agent(
        self,
        agent,
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> None:
        """Register a sub-agent.
        
        Args:
            agent: Agent to register.
            description: Agent description.
            capabilities: Agent capabilities.
        """
        self._registry.register(agent, description, capabilities)
        logger.info(f"[{self.name}] Registered sub-agent: {agent.name}")
    
    async def run(self, task: str) -> AgentResult:
        """Execute task: plan -> dispatch -> synthesize.
        
        Args:
            task: User's task description.
            
        Returns:
            AgentResult with final answer.
        """
        logger.info(f"[{self.name}] Received task: {task[:100]}...")
        
        # Handle empty task
        if not task or not task.strip():
            return AgentResult.fail(
                agent_name=self.name,
                error="任务不能为空。",
            )
        
        # Initialize state
        self._state = AgentState(original_task=task)
        
        try:
            # Step 1: Create plan via PlannerAgent
            plan = await self._create_plan(task)
            if not plan:
                return AgentResult.fail(
                    agent_name=self.name,
                    error="无法生成执行计划。",
                )
            self._state.plan = plan
            
            # Step 2: Execute plan
            await self._execute_plan()
            
            # Step 3: Check for failures
            if self._state.has_failures():
                failed = self._state.get_failed_steps()
                failed_steps = [r.step_id for r in failed]
                logger.warning(f"[{self.name}] Some steps failed: {failed_steps}")
            
            # Step 4: Synthesize result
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
            
        except Exception as e:
            error_msg = self._sanitize_error(str(e))
            logger.error(f"[{self.name}] Execution failed: {error_msg}")
            return AgentResult.fail(
                agent_name=self.name,
                error=error_msg,
            )
    
    async def _create_plan(self, task: str) -> TaskPlan | None:
        """Call PlannerAgent to generate execution plan.
        
        Args:
            task: User's task.
            
        Returns:
            TaskPlan or None if planning fails.
        """
        if "planner" not in self._registry:
            logger.error(f"[{self.name}] PlannerAgent not registered")
            return None
        
        planner = self._registry.get("planner")
        
        # Prepare input: task + available agents
        agent_names = self._registry.list_agent_names()
        # Exclude planner from available agents for the plan
        available_agents = [name for name in agent_names if name != "planner"]
        
        planner_input = f"""任务: {task}

可用的 Agents: {', '.join(available_agents)}

请根据任务需求，选择合适的 agents 并制定执行计划。"""
        
        result = await planner.run(planner_input)
        
        if not result.is_success:
            logger.error(f"[{self.name}] Planner failed: {result.error}")
            return None
        
        try:
            # Parse JSON to TaskPlan
            plan_data = self._parse_plan_json(result.content)
            
            # Validate agents exist
            available_set = set(agent_names)
            for step_data in plan_data["steps"]:
                if step_data["agent_name"] not in available_set:
                    logger.error(
                        f"[{self.name}] Unknown agent in plan: {step_data['agent_name']}"
                    )
                    return None
            
            # Create TaskStep objects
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
            logger.info(f"[{self.name}] Plan created with {len(steps)} steps")
            
            return plan
            
        except Exception as e:
            logger.error(f"[{self.name}] Failed to parse plan: {e}")
            return None
    
    def _parse_plan_json(self, content: str) -> dict:
        """Parse plan JSON from LLM response.
        
        Args:
            content: LLM response content.
            
        Returns:
            Parsed JSON data.
        """
        # Remove markdown code blocks if present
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
        """Execute plan with DAG-based concurrent scheduling."""
        if not self._state or not self._state.plan:
            return
        
        # Semaphore for limiting concurrency
        semaphore = asyncio.Semaphore(self._max_concurrent)
        
        # Track running tasks
        running_tasks: dict[str, asyncio.Task] = {}
        
        # Safety limit for iterations
        max_iterations = len(self._state.plan.steps) * 3 + 10
        iteration = 0
        
        while not self._is_execution_complete() and iteration < max_iterations:
            iteration += 1
            
            # Check for steps blocked by failures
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
                    f"[{self.name}] Step {step.step_id} skipped due to failed dependency"
                )
            
            # Get steps ready to execute
            ready_steps = self._state.plan.get_ready_steps()
            ready_steps = [s for s in ready_steps if s.step_id not in running_tasks]
            
            # Start new tasks
            for step in ready_steps:
                if len(running_tasks) >= self._max_concurrent:
                    break
                
                task = asyncio.create_task(
                    self._execute_step_with_semaphore(step, semaphore)
                )
                running_tasks[step.step_id] = task
                logger.info(f"[{self.name}] Started task for step {step.step_id}")
            
            # Wait for at least one task to complete
            if running_tasks:
                done, _ = await asyncio.wait(
                    running_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                
                # Remove completed tasks
                for step_id, task in list(running_tasks.items()):
                    if task in done:
                        del running_tasks[step_id]
                continue
            
            # Check if stuck
            if not ready_steps and not running_tasks:
                if self._state.has_failures():
                    logger.warning(f"[{self.name}] Cannot make progress due to failures")
                    break
                else:
                    logger.error(f"[{self.name}] No steps ready but no failures - deadlock")
                    break
        
        # Cancel remaining tasks
        for step_id, task in running_tasks.items():
            if not task.done():
                task.cancel()
                logger.warning(f"[{self.name}] Cancelled task {step_id}")
    
    def _is_execution_complete(self) -> bool:
        """Check if execution is complete."""
        if not self._state or not self._state.plan:
            return True
        
        terminal_states = {"completed", "failed", "skipped"}
        return all(s.status in terminal_states for s in self._state.plan.steps)
    
    async def _execute_step_with_semaphore(
        self,
        step: TaskStep,
        semaphore: asyncio.Semaphore,
    ) -> None:
        """Execute a step with semaphore and timeout."""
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
                logger.error(f"[{self.name}] Step {step.step_id} timed out")
            
            except asyncio.CancelledError:
                step.status = "skipped"
                step.error = "任务已取消"
                
                record = ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="skipped",
                    error="Task cancelled",
                )
                self._state.add_execution_record(record)
                logger.warning(f"[{self.name}] Step {step.step_id} cancelled")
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
                logger.error(f"[{self.name}] Step {step.step_id} error: {e}")
    
    async def _execute_step(self, step: TaskStep) -> None:
        """Execute a single step."""
        logger.info(f"[{self.name}] Executing step: {step.step_id} ({step.agent_name})")
        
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
                logger.info(f"[{self.name}] Step {step.step_id} completed")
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
                logger.warning(f"[{self.name}] Step {step.step_id} failed: {result.error}")
            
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
            logger.error(f"[{self.name}] Step {step.step_id} exception: {e}")
    
    def _prepare_step_input(self, step: TaskStep) -> str:
        """Prepare input for a step based on dependencies."""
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
        """Synthesize final result."""
        if not self._state:
            return None
        
        # If writer exists, use it to synthesize
        if "writer" in self._registry:
            writer = self._registry.get("writer")
            
            results = []
            for record in self._state.execution_records:
                if record.status == "success" and record.output_result:
                    results.append(f"=== {record.step_id} ({record.agent_name}) ===")
                    results.append(record.output_result)
            
            if not results:
                logger.warning(f"[{self.name}] No results to synthesize")
                return None
            
            synthesis_task = f"""原始任务: {self._state.original_task}

研究结果:
{chr(10).join(results)}

请综合以上内容，撰写最终的完整报告。"""
            
            result = await writer.run(synthesis_task)
            
            if result.is_success:
                logger.info(f"[{self.name}] Final answer synthesized by writer")
                return result.content
            else:
                logger.warning(f"[{self.name}] Writer failed: {result.error}")
                # Fallback to raw results
                return "\n\n".join(results)
        
        # No writer, return last successful result
        for record in reversed(self._state.execution_records):
            if record.status == "success" and record.output_result:
                return record.output_result
        
        return None
    
    def _sanitize_error(self, error: str) -> str:
        """Sanitize error message."""
        if len(error) > 200:
            return error[:200] + "..."
        return error
    
    async def close(self) -> None:
        """Close supervisor and all sub-agents."""
        for agent_name in self._registry.list_agent_names():
            agent = self._registry.get(agent_name)
            if hasattr(agent, "close"):
                await agent.close()
        await super().close()
