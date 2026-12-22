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
        """创建带有生成 ID 的新任务。

        Args:
            description: 任务描述。
            priority: 任务优先级。
            metadata: 可选元数据。

        Returns:
            新 Task 实例。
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
        """检查任务是否已完成。"""
        return self.status == TaskStatus.COMPLETED

    @property
    def is_failed(self) -> bool:
        """检查任务是否已失败。"""
        return self.status == TaskStatus.FAILED

    @property
    def has_subtasks(self) -> bool:
        """检查任务是否有子任务。"""
        return len(self.subtasks) > 0


@dataclass
class AgentInfo:
    """已注册 Agent 的信息。"""

    name: str
    description: str
    capabilities: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)

    def can_handle(self, capability: str) -> bool:
        """检查 Agent 是否具有特定能力。

        Args:
            capability: 要检查的能力。

        Returns:
            如果 Agent 具有该能力返回 True。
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
        """检查路由决策是否确定。"""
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


# ============ Stage 2: 共享状态和任务协议 ============

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal
import uuid


class TaskStep(BaseModel):
    """任务计划中的单个步骤。
    
    属性：
        step_id: 步骤唯一标识符。
        agent_name: 执行此步骤的 Agent 名称。
        description: 此步骤应完成的内容。
        dependencies: 必须先完成的步骤 ID 列表。
        status: 步骤当前状态。
        input_data: 步骤的可选输入数据。
        output_data: Agent 执行的输出。
        error: 步骤失败时的错误信息。
        max_retries: 最大重试次数。
        retry_count: 当前已重试次数。
        retry_delay: 重试延迟（秒）。
        retry_on_errors: 触发重试的错误关键词。
        fallback_agent: 降级备选 Agent。
        fallback_used: 是否使用了降级 Agent。
        allow_partial: 是否允许部分结果。
        partial_output: 部分结果输出。
    """
    
    step_id: str = Field(..., min_length=1)
    agent_name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "completed", "failed", "skipped"] = "pending"
    input_data: str | None = None
    output_data: str | None = None
    error: str | None = None
    
    # 重试配置
    max_retries: int = Field(default=3, ge=0, description="最大重试次数")
    retry_count: int = Field(default=0, ge=0, description="当前已重试次数")
    retry_delay: float = Field(default=1.0, ge=0, description="重试延迟（秒）")
    retry_on_errors: list[str] = Field(
        default_factory=lambda: ["timeout", "connection", "rate limit", "overloaded"],
        description="触发重试的错误关键词"
    )
    
    # 降级配置
    fallback_agent: str | None = Field(default=None, description="降级备选 Agent")
    fallback_used: bool = Field(default=False, description="是否使用了降级 Agent")
    
    # 部分结果配置
    allow_partial: bool = Field(default=False, description="是否允许部分结果")
    partial_output: str | None = Field(default=None, description="部分结果输出")

    @property
    def is_completed(self) -> bool:
        """检查步骤是否已完成。"""
        return self.status == "completed"
    
    @property
    def is_failed(self) -> bool:
        """检查步骤是否已失败。"""
        return self.status == "failed"
    
    @property
    def is_pending(self) -> bool:
        """检查步骤是否待执行。"""
        return self.status == "pending"
    
    @property
    def can_retry(self) -> bool:
        """检查是否还能重试。"""
        return self.retry_count < self.max_retries


class TaskPlan(BaseModel):
    """执行复杂任务的结构化计划。
    
    属性：
        plan_id: 计划唯一标识符。
        original_task: 用户原始任务描述。
        steps: TaskStep 对象列表。
    """
    
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    original_task: str = Field(..., min_length=1)
    steps: list[TaskStep] = Field(default_factory=list)
    
    @field_validator("steps")
    @classmethod
    def validate_steps(cls, v: list[TaskStep]) -> list[TaskStep]:
        """验证步骤是否有重复 ID 和循环依赖。"""
        if not v:
            return v
        
        # 检查重复的 step_id
        step_ids = [step.step_id for step in v]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Duplicate step_id found in plan")
        
        # 检查循环依赖
        step_id_set = set(step_ids)
        for step in v:
            # 检查依赖是否存在
            for dep in step.dependencies:
                if dep not in step_id_set:
                    raise ValueError(f"Step '{step.step_id}' depends on non-existent step '{dep}'")
                if dep == step.step_id:
                    raise ValueError(f"Step '{step.step_id}' cannot depend on itself")
        
        # 检查循环依赖 using DFS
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
        """按 ID 获取步骤。
        
        Args:
            step_id: 要查找的步骤 ID。
            
        Returns:
            找到返回 TaskStep，否则返回 None。
        """
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None
    
    def get_pending_steps(self) -> list[TaskStep]:
        """获取所有依赖已满足的待执行步骤。
        
        Returns:
            准备执行的步骤列表。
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
        """检查是否所有步骤已完成。"""
        return all(s.is_completed for s in self.steps)
    
    def get_ready_steps(self) -> list[TaskStep]:
        """获取所有准备执行的步骤。
        
        步骤准备就绪的条件：
        - 状态为 'pending'
        - 所有依赖项已完成（未失败）
        
        Returns:
            准备并发执行的步骤列表。
        """
        completed_ids = {
            s.step_id for s in self.steps 
            if s.status == "completed"
        }
        
        ready = []
        for step in self.steps:
            if step.status != "pending":
                continue
            # 检查所有依赖是否已完成（不只是满足）
            if all(dep in completed_ids for dep in step.dependencies):
                ready.append(step)
        
        return ready
    
    def get_blocked_steps(self) -> list[TaskStep]:
        """获取被失败依赖阻塞的步骤。
        
        步骤被阻塞的条件：
        - 状态为 'pending'
        - 至少有一个依赖项已失败
        
        Returns:
            被阻塞的步骤列表。
        """
        failed_ids = {
            s.step_id for s in self.steps 
            if s.status == "failed"
        }
        
        blocked = []
        for step in self.steps:
            if step.status != "pending":
                continue
            # 检查是否有依赖失败
            if any(dep in failed_ids for dep in step.dependencies):
                blocked.append(step)
        
        return blocked
    
    def get_dependency_outputs(self, step_id: str) -> dict[str, str]:
        """获取步骤依赖项的输出。
        
        Args:
            step_id: 要获取依赖输出的步骤 ID。
            
        Returns:
            将依赖步骤 ID 映射到其 output_data 的字典。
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
        """将步骤标记为已完成并附带输出。
        
        Args:
            step_id: 要标记的步骤 ID。
            output: 步骤输出数据。
            
        Returns:
            如果找到并更新步骤返回 True。
        """
        step = self.get_step(step_id)
        if step:
            step.status = "completed"
            step.output_data = output
            return True
        return False
    
    def mark_step_failed(self, step_id: str, error: str) -> bool:
        """将步骤标记为失败并附带错误信息。
        
        Args:
            step_id: 要标记的步骤 ID。
            error: 错误信息。
            
        Returns:
            如果找到并更新步骤返回 True。
        """
        step = self.get_step(step_id)
        if step:
            step.status = "failed"
            step.error = error
            return True
        return False
    
    def is_step_ready(self, step_id: str) -> bool:
        """检查特定步骤是否准备执行。
        
        Args:
            step_id: 要检查的步骤 ID。
            
        Returns:
            步骤准备就绪返回 True。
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
    """单个 Agent 执行记录。
    
    属性：
        step_id: 任务步骤 ID。
        agent_name: 执行的 Agent 名称。
        status: 执行状态。
        input_summary: Agent 输入摘要。
        output_result: Agent 结果。
        error: 失败时的错误信息。
    """
    
    step_id: str
    agent_name: str
    status: Literal["success", "failed", "skipped"]
    input_summary: str | None = None
    output_result: str | None = None
    error: str | None = None
    
    @model_validator(mode="after")
    def validate_record(self) -> "ExecutionRecord":
        """验证失败记录是否有错误信息。"""
        if self.status == "failed" and not self.error:
            raise ValueError("Failed execution must have error message")
        return self


class AgentState(BaseModel):
    """多 Agent 执行共享状态。
    
    此类维护任务执行期间的所有状态：
    - 用户原始任务
    - 生成的计划
    - 执行记录
    - Agent 结果
    - 最终答案
    
    属性：
        original_task: 用户原始任务描述。
        plan: 生成的 TaskPlan（规划前可能为 None）。
        execution_records: 每个 Agent 执行的记录。
        final_answer: 最终综合答案。
    """
    
    original_task: str = Field(..., min_length=1)
    plan: TaskPlan | None = None
    execution_records: list[ExecutionRecord] = Field(default_factory=list)
    final_answer: str | None = None
    
    def add_execution_record(self, record: ExecutionRecord) -> None:
        """添加执行记录。
        
        Args:
            record: 要添加的 ExecutionRecord。
        """
        self.execution_records.append(record)
    
    def get_record(self, step_id: str) -> ExecutionRecord | None:
        """按步骤 ID 获取执行记录。
        
        Args:
            step_id: 要查找的步骤 ID。
            
        Returns:
            找到返回 ExecutionRecord，否则返回 None。
        """
        for record in self.execution_records:
            if record.step_id == step_id:
                return record
        return None
    
    def all_steps_completed(self) -> bool:
        """检查是否所有计划步骤已完成。"""
        if not self.plan:
            return False
        return self.plan.all_completed()
    
    def has_failures(self) -> bool:
        """检查是否有执行失败。"""
        return any(r.status == "failed" for r in self.execution_records)
    
    def get_failed_steps(self) -> list[ExecutionRecord]:
        """获取所有失败的执行记录。
        
        Returns:
            失败的 ExecutionRecord 列表。
        """
        return [r for r in self.execution_records if r.status == "failed"]
    
    @property
    def content(self) -> str | None:
        """final_answer 的别名，用于向后兼容。
        
        Returns:
            最终答案内容。
        """
        return self.final_answer
    
    @property
    def success(self) -> bool:
        """检查执行是否成功。
        
        Returns:
            如果所有步骤完成且无失败返回 True。
        """
        if not self.plan:
            return False
        return self.plan.all_completed() and not self.has_failures()
    
    @property
    def agent_used(self) -> str | None:
        """获取最后使用的 Agent。
        
        Returns:
            最后执行的 Agent 名称，或 None。
        """
        if not self.execution_records:
            return None
        # 返回生成最终输出的 Agent
        for record in reversed(self.execution_records):
            if record.status == "success" and record.output_result:
                return record.agent_name
        return None

    def get_successful_results(self) -> list[ExecutionRecord]:
        """获取所有成功的执行记录。
        
        Returns:
            成功的 ExecutionRecord 列表。
        """
        return [r for r in self.execution_records if r.status == "success"]
    
    def has_partial_results(self) -> bool:
        """检查是否有部分结果（即使有失败）。
        
        Returns:
            如果有成功的执行记录返回 True。
        """
        return len(self.get_successful_results()) > 0
    
    def get_partial_content(self) -> str | None:
        """获取部分结果内容。
        
        即使有步骤失败，也返回成功步骤的输出。
        
        Returns:
            部分结果内容，如果没有成功步骤则返回 None。
        """
        successful = self.get_successful_results()
        if not successful:
            return None
        
        parts = []
        for record in successful:
            if record.output_result:
                parts.append(f"=== {record.step_id} ({record.agent_name}) ===")
                parts.append(record.output_result)
        
        return "\n\n".join(parts) if parts else None

        # 返回生成最终输出的 Agent
        for record in reversed(self.execution_records):
            if record.status == "success" and record.output_result:
                return record.agent_name
        return None
