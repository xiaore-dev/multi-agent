"""Orchestrator 数据结构和类型。"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    """任务执行状态。"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    DELEGATED = "delegated"


class TaskPriority(int, Enum):
    """任务优先级级别。"""

    LOW = 1
    NORMAL = 5
    HIGH = 10
    URGENT = 20


@dataclass
class Task:
    """由 Agent 处理的任务。"""

    id: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.NORMAL
    assigned_agent: str | None = None
    result: str | None = None
    error: str | None = None
    subtasks: list["Task"] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        description: str,
        priority: TaskPriority = TaskPriority.NORMAL,
        metadata: dict | None = None,
    ) -> "Task":
        """Create a new task with generated ID.

        Args:
            description: Task description.
            priority: Task priority.
            metadata: Optional metadata.

        Returns:
            New Task instance.
        """
        import uuid

        return cls(
            id=str(uuid.uuid4()),
            description=description,
            priority=priority,
            metadata=metadata or {},
        )

    @property
    def is_complete(self) -> bool:
        """Check if task is completed."""
        return self.status == TaskStatus.COMPLETED

    @property
    def is_failed(self) -> bool:
        """Check if task has failed."""
        return self.status == TaskStatus.FAILED

    @property
    def has_subtasks(self) -> bool:
        """Check if task has subtasks."""
        return len(self.subtasks) > 0


@dataclass
class AgentInfo:
    """已注册 Agent 的信息。"""

    name: str
    description: str
    capabilities: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)

    def can_handle(self, capability: str) -> bool:
        """Check if agent has a specific capability.

        Args:
            capability: Capability to check.

        Returns:
            True if agent has the capability.
        """
        return capability in self.capabilities


@dataclass
class RoutingDecision:
    """任务路由决策结果。"""

    agent_name: str
    reason: str
    confidence: float = 1.0

    @property
    def is_confident(self) -> bool:
        """Check if routing decision is confident."""
        return self.confidence >= 0.7


@dataclass
class OrchestratorResponse:
    """Orchestrator 执行响应。"""

    task: Task
    success: bool
    content: str
    agent_used: str | None = None
    sub_results: list[dict] = field(default_factory=list)
    token_usage: dict | None = None


# ============ Stage 2: Shared State and Task Protocol ============

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal
import uuid


class TaskStep(BaseModel):
    """A single step in a task plan.
    
    Attributes:
        step_id: Unique identifier for the step.
        agent_name: Name of the agent to execute this step.
        description: What this step should accomplish.
        dependencies: List of step_ids that must complete first.
        status: Current status of the step.
        input_data: Optional input data for the step.
        output_data: Output from agent execution.
        error: Error message if step failed.
    """
    
    step_id: str = Field(..., min_length=1)
    agent_name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "completed", "failed", "skipped"] = "pending"
    input_data: str | None = None
    output_data: str | None = None
    error: str | None = None
    
    @property
    def is_completed(self) -> bool:
        """Check if step is completed."""
        return self.status == "completed"
    
    @property
    def is_failed(self) -> bool:
        """Check if step has failed."""
        return self.status == "failed"
    
    @property
    def is_pending(self) -> bool:
        """Check if step is pending."""
        return self.status == "pending"


class TaskPlan(BaseModel):
    """A structured plan for executing a complex task.
    
    Attributes:
        plan_id: Unique identifier for the plan.
        original_task: The user's original task description.
        steps: List of TaskStep objects.
    """
    
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    original_task: str = Field(..., min_length=1)
    steps: list[TaskStep] = Field(default_factory=list)
    
    @field_validator("steps")
    @classmethod
    def validate_steps(cls, v: list[TaskStep]) -> list[TaskStep]:
        """Validate steps for duplicate IDs and circular dependencies."""
        if not v:
            return v
        
        # Check for duplicate step_ids
        step_ids = [step.step_id for step in v]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Duplicate step_id found in plan")
        
        # Check for circular dependencies
        step_id_set = set(step_ids)
        for step in v:
            # Check dependencies exist
            for dep in step.dependencies:
                if dep not in step_id_set:
                    raise ValueError(f"Step '{step.step_id}' depends on non-existent step '{dep}'")
                if dep == step.step_id:
                    raise ValueError(f"Step '{step.step_id}' cannot depend on itself")
        
        # Check for circular dependencies using DFS
        def has_cycle():
            visited = set()
            rec_stack = set()
            
            def dfs(step_id: str) -> bool:
                visited.add(step_id)
                rec_stack.add(step_id)
                
                step = next((s for s in v if s.step_id == step_id), None)
                if step:
                    for dep in step.dependencies:
                        if dep not in visited:
                            if dfs(dep):
                                return True
                        elif dep in rec_stack:
                            return True
                
                rec_stack.remove(step_id)
                return False
            
            for step in v:
                if step.step_id not in visited:
                    if dfs(step.step_id):
                        return True
            return False
        
        if has_cycle():
            raise ValueError("Circular dependency detected in plan")
        
        return v
    
    def get_step(self, step_id: str) -> TaskStep | None:
        """Get a step by ID.
        
        Args:
            step_id: Step ID to find.
            
        Returns:
            TaskStep if found, None otherwise.
        """
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None
    
    def get_pending_steps(self) -> list[TaskStep]:
        """Get all pending steps whose dependencies are satisfied.
        
        Returns:
            List of steps ready to execute.
        """
        completed_ids = {s.step_id for s in self.steps if s.is_completed}
        
        ready = []
        for step in self.steps:
            if step.status != "pending":
                continue
            if all(dep in completed_ids for dep in step.dependencies):
                ready.append(step)
        
        return ready
    
    def all_completed(self) -> bool:
        """Check if all steps are completed."""
        return all(s.is_completed for s in self.steps)
    
    def get_ready_steps(self) -> list[TaskStep]:
        """Get all steps ready for execution.
        
        A step is ready if:
        - Status is 'pending'
        - All dependencies are completed (not failed)
        
        Returns:
            List of steps ready to execute concurrently.
        """
        completed_ids = {
            s.step_id for s in self.steps 
            if s.status == "completed"
        }
        
        ready = []
        for step in self.steps:
            if step.status != "pending":
                continue
            # Check all dependencies are completed (not just satisfied)
            if all(dep in completed_ids for dep in step.dependencies):
                ready.append(step)
        
        return ready
    
    def get_blocked_steps(self) -> list[TaskStep]:
        """Get steps blocked by failed dependencies.
        
        A step is blocked if:
        - Status is 'pending'
        - At least one dependency has failed
        
        Returns:
            List of blocked steps.
        """
        failed_ids = {
            s.step_id for s in self.steps 
            if s.status == "failed"
        }
        
        blocked = []
        for step in self.steps:
            if step.status != "pending":
                continue
            # Check if any dependency has failed
            if any(dep in failed_ids for dep in step.dependencies):
                blocked.append(step)
        
        return blocked
    
    def get_dependency_outputs(self, step_id: str) -> dict[str, str]:
        """Get outputs from a step's dependencies.
        
        Args:
            step_id: Step ID to get dependency outputs for.
            
        Returns:
            Dict mapping dependency step_id to its output_data.
        """
        step = self.get_step(step_id)
        if not step or not step.dependencies:
            return {}
        
        outputs = {}
        for dep_id in step.dependencies:
            dep_step = self.get_step(dep_id)
            if dep_step and dep_step.output_data:
                outputs[dep_id] = dep_step.output_data
        
        return outputs
    
    def mark_step_completed(self, step_id: str, output: str) -> bool:
        """Mark a step as completed with output.
        
        Args:
            step_id: Step ID to mark.
            output: Step output data.
            
        Returns:
            True if step was found and updated.
        """
        step = self.get_step(step_id)
        if step:
            step.status = "completed"
            step.output_data = output
            return True
        return False
    
    def mark_step_failed(self, step_id: str, error: str) -> bool:
        """Mark a step as failed with error.
        
        Args:
            step_id: Step ID to mark.
            error: Error message.
            
        Returns:
            True if step was found and updated.
        """
        step = self.get_step(step_id)
        if step:
            step.status = "failed"
            step.error = error
            return True
        return False
    
    def is_step_ready(self, step_id: str) -> bool:
        """Check if a specific step is ready to execute.
        
        Args:
            step_id: Step ID to check.
            
        Returns:
            True if step is ready.
        """
        step = self.get_step(step_id)
        if not step or step.status != "pending":
            return False
        
        completed_ids = {
            s.step_id for s in self.steps 
            if s.status == "completed"
        }
        
        return all(dep in completed_ids for dep in step.dependencies)


class ExecutionRecord(BaseModel):
    """Record of a single agent execution.
    
    Attributes:
        step_id: ID of the task step.
        agent_name: Name of the agent that executed.
        status: Execution status.
        input_summary: Summary of input to the agent.
        output_result: Result from the agent.
        error: Error message if failed.
    """
    
    step_id: str
    agent_name: str
    status: Literal["success", "failed", "skipped"]
    input_summary: str | None = None
    output_result: str | None = None
    error: str | None = None
    
    @model_validator(mode="after")
    def validate_record(self) -> "ExecutionRecord":
        """Validate that failed records have error message."""
        if self.status == "failed" and not self.error:
            raise ValueError("Failed execution must have error message")
        return self


class AgentState(BaseModel):
    """Shared state for multi-agent execution.
    
    This class maintains all state during task execution:
    - Original user task
    - Generated plan
    - Execution records
    - Agent results
    - Final answer
    
    Attributes:
        original_task: User's original task description.
        plan: Generated TaskPlan (may be None before planning).
        execution_records: Records of each agent execution.
        final_answer: The final synthesized answer.
    """
    
    original_task: str = Field(..., min_length=1)
    plan: TaskPlan | None = None
    execution_records: list[ExecutionRecord] = Field(default_factory=list)
    final_answer: str | None = None
    
    def add_execution_record(self, record: ExecutionRecord) -> None:
        """Add an execution record.
        
        Args:
            record: ExecutionRecord to add.
        """
        self.execution_records.append(record)
    
    def get_record(self, step_id: str) -> ExecutionRecord | None:
        """Get execution record by step ID.
        
        Args:
            step_id: Step ID to find.
            
        Returns:
            ExecutionRecord if found, None otherwise.
        """
        for record in self.execution_records:
            if record.step_id == step_id:
                return record
        return None
    
    def all_steps_completed(self) -> bool:
        """Check if all planned steps are completed."""
        if not self.plan:
            return False
        return self.plan.all_completed()
    
    def has_failures(self) -> bool:
        """Check if any execution failed."""
        return any(r.status == "failed" for r in self.execution_records)
    
    def get_failed_steps(self) -> list[ExecutionRecord]:
        """Get all failed execution records.
        
        Returns:
            List of failed ExecutionRecords.
        """
        return [r for r in self.execution_records if r.status == "failed"]
    
    @property
    def content(self) -> str | None:
        """Alias for final_answer for backward compatibility.
        
        Returns:
            Final answer content.
        """
        return self.final_answer
    
    @property
    def success(self) -> bool:
        """Check if execution was successful.
        
        Returns:
            True if all steps completed without failure.
        """
        if not self.plan:
            return False
        return self.plan.all_completed() and not self.has_failures()
    
    @property
    def agent_used(self) -> str | None:
        """Get the last agent used.
        
        Returns:
            Name of the last agent that executed, or None.
        """
        if not self.execution_records:
            return None
        # Return the agent that produced the final output
        for record in reversed(self.execution_records):
            if record.status == "success" and record.output_result:
                return record.agent_name
        return None
