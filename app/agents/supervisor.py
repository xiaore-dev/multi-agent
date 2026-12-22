"""Supervisor Agent - 父 Agent，负责调度 sub-agents。

职责：
1. 意图识别：规则引擎 + LLM 混合分析
2. 路由决策：决定是直接执行还是走 Planner 规划
3. 任务分发：协调子 Agent 执行
4. 质量检查：智能检查 Agent 输出质量
5. 结果综合：汇总各 Agent 输出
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
    
    SIMPLE_QA = "simple_qa"
    COMPLEX_TASK = "complex_task"
    RESEARCH = "research"
    WRITING = "writing"
    UNKNOWN = "unknown"


class QualityCheckResult:
    """质量检查结果。"""
    
    def __init__(
        self,
        passed: bool,
        score: float = 1.0,
        feedback: str = "",
        needs_retry: bool = False,
        needs_split: bool = False,
    ) -> None:
        self.passed = passed
        self.score = score
        self.feedback = feedback
        self.needs_retry = needs_retry
        self.needs_split = needs_split
    
    @classmethod
    def ok(cls, score: float = 1.0) -> "QualityCheckResult":
        return cls(passed=True, score=score)
    
    @classmethod
    def fail(
        cls, 
        feedback: str, 
        needs_retry: bool = True,
        needs_split: bool = False,
    ) -> "QualityCheckResult":
        return cls(
            passed=False, 
            score=0.0, 
            feedback=feedback, 
            needs_retry=needs_retry,
            needs_split=needs_split,
        )


class SupervisorAgent(SimpleBaseAgent):
    """父 Agent：负责意图识别、任务调度和质量检查。
    
    策略：
    1. 按任务复杂度决定是否检查
    2. 按任务类型选择检查方式
    3. 重试时附加反馈帮助改进
    4. 重试失败后尝试拆分任务（有阈值控制）
    """
    
    INTENT_PROMPT = """判断任务复杂度，只回答 simple 或 complex。

判断标准：
- simple: 单一问题，只需一次回答
- complex: 多步骤，需要多个工具协作

示例：
任务: "什么是 Python 装饰器？" → simple
任务: "研究 FastAPI 并写一个入门指南" → complex
任务: "解释一下 Docker 是什么" → simple
任务: "分析微服务架构的优缺点并给出选型建议" → complex

只回答 simple 或 complex，不要有其他内容。"""

    QUALITY_CHECK_PROMPT = """评估回答质量。

评估：通过/不通过
反馈：简短说明问题

示例：
任务: "解释 Redis 的用途"
回答: "Redis 是数据库。"
通过: no
反馈: 回答过于简短，缺少核心特性说明

任务: "解释 Redis 的用途"
回答: "Redis 是内存键值数据库，常用于缓存、会话存储、消息队列。特点是速度快、支持多种数据结构、支持持久化。"
通过: yes
反馈: 内容完整，覆盖主要用途

只回答：
通过: yes/no
反馈: 一句话说明"""

    SPLIT_PROMPT_TEMPLATE = """将任务拆分为更小、更具体的子任务。

## 输出格式

只输出 JSON：
{{
    "sub_steps": [
        {{"step_id": "{step_id}_1", "agent_name": "{agent_name}", "description": "子任务1"}},
        {{"step_id": "{step_id}_2", "agent_name": "{agent_name}", "description": "子任务2"}}
    ]
}}

## 示例

原任务: "研究 Python 并写教程"
输出:
{{
    "sub_steps": [
        {{"step_id": "step_1_1", "agent_name": "researcher", "description": "研究 Python 基础语法和核心概念"}},
        {{"step_id": "step_1_2", "agent_name": "researcher", "description": "研究 Python 标准库和常用模块"}},
        {{"step_id": "step_1_3", "agent_name": "writer", "description": "撰写 Python 入门教程"}}
    ]
}}

原任务: "分析微服务架构"
输出:
{{
    "sub_steps": [
        {{"step_id": "step_2_1", "agent_name": "researcher", "description": "分析微服务架构的核心组件和通信方式"}},
        {{"step_id": "step_2_2", "agent_name": "researcher", "description": "研究微服务架构的优缺点和适用场景"}}
    ]
}}

## 当前任务

原任务: {task}
拆分为 2-{max_sub} 个子任务，输出 JSON。"""

    def __init__(
        self, 
        llm: BaseLLM, 
        name: str = "supervisor",
        max_concurrent: int = 3,
        step_timeout: float = 300.0,
        use_llm_intent: bool = True,
        enable_quality_check: bool = True,
        max_retries: int = 1,
        max_split_depth: int = 1,
        max_sub_steps: int = 3,
        split_min_length: int = 20,
    ) -> None:
        super().__init__(name=name, llm=llm)
        self._system_prompt = get_system_prompt("supervisor")
        self._registry = AgentRegistry()
        self._max_concurrent = max_concurrent
        self._step_timeout = step_timeout
        self._use_llm_intent = use_llm_intent
        self._enable_quality_check = enable_quality_check
        self._max_retries = max_retries
        self._max_split_depth = max_split_depth
        self._max_sub_steps = max_sub_steps
        self._split_min_length = split_min_length
        self._state: AgentState | None = None
        self._current_intent: str = IntentType.UNKNOWN
        self._split_depth: dict[str, int] = {}
    
    @property
    def registry(self) -> AgentRegistry:
        return self._registry
    
    def register_sub_agent(
        self,
        agent,
        description: str = "",
        capabilities: list[str] | None = None,
    ) -> None:
        self._registry.register(agent, description, capabilities)
        logger.info(f"[{self.name}] 已注册子 Agent: {agent.name}")
    
    async def run(self, task: str) -> AgentResult:
        logger.info(f"[{self.name}] 收到任务: {task[:100]}...")
        
        # 只检查空格（前端已保证非空）
        if not task.strip():
            logger.warning(f"[{self.name}] 收到纯空格输入")
            return AgentResult.fail(
                agent_name=self.name,
                error="请输入有效的问题。",
            )
        
        self._state = AgentState(original_task=task)
        self._split_depth.clear()
        
        try:
            self._current_intent = await self._analyze_intent(task)
            logger.info(f"[{self.name}] 意图: {self._current_intent}")
            
            if self._current_intent == IntentType.SIMPLE_QA:
                return await self._execute_direct(task)
            else:
                return await self._execute_with_planner(task)
            
        except Exception as e:
            error_msg = self._sanitize_error(str(e))
            logger.error(f"[{self.name}] 执行失败: {error_msg}")
            return AgentResult.fail(
                agent_name=self.name,
                error="抱歉，处理您的请求时出现问题，请稍后重试。",
            )
    
    # ============ 意图识别 ============
    
    async def _analyze_intent(self, task: str) -> str:
        rule_result = self._rule_based_analysis(task)
        if rule_result != IntentType.UNKNOWN:
            return rule_result
        
        if self._use_llm_intent:
            return await self._llm_based_analysis(task)
        
        return IntentType.COMPLEX_TASK
    
    def _rule_based_analysis(self, task: str) -> str:
        complex_keywords = [
            "并写", "并撰写", "并生成", "然后写", "研究并", "分析并",
            "综合", "汇总", "整理成报告", "分步骤", "首先", "然后", "最后",
        ]
        
        simple_keywords = [
            "是什么", "什么是", "解释一下", "介绍一下", "怎么理解",
            "举个例子", "如何使用", "怎么用",
        ]
        
        for kw in complex_keywords:
            if kw in task:
                return IntentType.COMPLEX_TASK
        
        for kw in simple_keywords:
            if kw in task:
                return IntentType.SIMPLE_QA
        
        if len(task) < 50:
            return IntentType.SIMPLE_QA
        
        return IntentType.UNKNOWN
    
    async def _llm_based_analysis(self, task: str) -> str:
        try:
            messages = [
                Message(role="system", content=self.INTENT_PROMPT),
                Message(role="user", content=f"任务: {task}"),
            ]
            response = await self._llm.generate(messages)
            content = response.content.strip().lower()
            
            if "simple" in content:
                return IntentType.SIMPLE_QA
            return IntentType.COMPLEX_TASK
            
        except Exception as e:
            logger.warning(f"[{self.name}] LLM 意图分析失败: {e}")
            return IntentType.COMPLEX_TASK
    
    # ============ 质量检查 ============
    
    def _should_check_quality(self, step: TaskStep, result: AgentResult) -> bool:
        if not self._enable_quality_check:
            return False
        
        if not result.is_success:
            return False
        
        if self._current_intent == IntentType.SIMPLE_QA:
            return False
        
        return True
    
    def _get_check_mode(self, step: TaskStep) -> str:
        if step.agent_name == "writer":
            return "llm"
        return "rule"
    
    async def _quality_check(
        self, 
        step: TaskStep, 
        result: AgentResult,
        retry_count: int = 0,
    ) -> QualityCheckResult:
        if not self._should_check_quality(step, result):
            return QualityCheckResult.ok()
        
        mode = self._get_check_mode(step)
        logger.info(f"[{self.name}] 质量检查模式: {mode}")
        
        rule_result = self._rule_based_quality_check(step, result)
        
        if not rule_result.passed:
            if retry_count >= self._max_retries and self._can_split(step):
                rule_result.needs_split = True
            return rule_result
        
        if mode == "llm":
            llm_result = await self._llm_based_quality_check(step, result)
            if not llm_result.passed and retry_count >= self._max_retries:
                if self._can_split(step):
                    llm_result.needs_split = True
            return llm_result
        
        return QualityCheckResult.ok()
    
    def _can_split(self, step: TaskStep) -> bool:
        current_depth = self._split_depth.get(step.step_id, 0)
        if current_depth >= self._max_split_depth:
            logger.info(f"[{self.name}] 已达最大拆分深度 ({current_depth}): {step.step_id}")
            return False
        
        if len(step.description) < self._split_min_length:
            logger.info(f"[{self.name}] 任务太短，不适合拆分: {step.step_id}")
            return False
        
        return True
    
    def _rule_based_quality_check(
        self, 
        step: TaskStep, 
        result: AgentResult,
    ) -> QualityCheckResult:
        content = result.content or ""
        
        if len(content) < 30:
            return QualityCheckResult.fail(
                feedback="输出太短，请提供更详细的回答",
                needs_retry=True,
            )
        
        error_markers = ["无法回答", "我不知道", "I don't know", "I cannot", "无法确定"]
        for marker in error_markers:
            if marker in content[:100]:
                return QualityCheckResult.fail(
                    feedback="输出包含不确定标记",
                    needs_retry=False,
                    needs_split=True,
                )
        
        if content.rstrip().endswith("..."):
            return QualityCheckResult.fail(
                feedback="输出可能被截断",
                needs_retry=True,
            )
        
        if step.agent_name == "researcher":
            key_terms = ["是", "有", "可以", "用于", "包括", "特点", "原理"]
            if not any(term in content for term in key_terms):
                return QualityCheckResult.fail(
                    feedback="回答缺少实质性内容",
                    needs_retry=True,
                )
        
        elif step.agent_name == "writer":
            has_title = "#" in content or "报告" in content or "总结" in content
            has_structure = any(m in content for m in ["##", "一、", "1.", "•", "-"])
            
            if not has_title and not has_structure:
                return QualityCheckResult.fail(
                    feedback="报告缺少结构化元素（标题、章节）",
                    needs_retry=True,
                )
            
            if "```" in content:
                code_blocks = re.findall(r'```\w*\n', content)
                for block in code_blocks:
                    if block == "```\n":
                        return QualityCheckResult.fail(
                            feedback="代码块缺少语言标记",
                            needs_retry=False,
                        )
        
        return QualityCheckResult.ok()
    
    async def _llm_based_quality_check(
        self, 
        step: TaskStep, 
        result: AgentResult,
    ) -> QualityCheckResult:
        try:
            check_prompt = f"""任务: {step.description}

回答: {result.content[:500]}

请评估。"""

            messages = [
                Message(role="system", content=self.QUALITY_CHECK_PROMPT),
                Message(role="user", content=check_prompt),
            ]
            
            response = await self._llm.generate(messages)
            content = response.content.strip().lower()
            
            passed = "通过: yes" in content or "通过:yes" in content
            
            feedback_match = re.search(r"反馈:\s*(.+)", content)
            feedback = feedback_match.group(1).strip() if feedback_match else "质量不符合要求"
            
            logger.info(f"[{self.name}] LLM 质量检查: {'通过' if passed else '未通过'}")
            
            return QualityCheckResult(
                passed=passed,
                feedback=feedback,
                needs_retry=not passed,
            )
            
        except Exception as e:
            logger.warning(f"[{self.name}] LLM 质量检查失败: {e}")
            return QualityCheckResult.ok()
    
    # ============ 任务拆分 ============
    
    async def _split_task(self, step: TaskStep) -> list[TaskStep] | None:
        if "planner" not in self._registry:
            logger.warning(f"[{self.name}] Planner 未注册，无法拆分任务")
            return None
        
        if not self._can_split(step):
            return None
        
        planner = self._registry.get("planner")
        current_depth = self._split_depth.get(step.step_id, 0)
        
        split_prompt = self.SPLIT_PROMPT_TEMPLATE.format(
            task=step.description,
            max_sub=self._max_sub_steps,
            step_id=step.step_id,
            agent_name=step.agent_name,
        )
        
        try:
            result = await planner.run(split_prompt)
            
            if not result.is_success:
                logger.warning(f"[{self.name}] 任务拆分失败: {result.error}")
                return None
            
            content = result.content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                content = "\n".join(lines)
            
            data = json.loads(content)
            
            if "sub_steps" not in data:
                logger.warning(f"[{self.name}] 拆分结果缺少 sub_steps")
                return None
            
            sub_steps_data = data["sub_steps"][:self._max_sub_steps]
            
            sub_steps = []
            for s in sub_steps_data:
                sub_step = TaskStep(
                    step_id=s["step_id"],
                    agent_name=s["agent_name"],
                    description=s["description"],
                    dependencies=[],
                )
                self._split_depth[sub_step.step_id] = current_depth + 1
                sub_steps.append(sub_step)
            
            logger.info(
                f"[{self.name}] 任务已拆分为 {len(sub_steps)} 个子任务 "
                f"(深度: {current_depth + 1}/{self._max_split_depth})"
            )
            return sub_steps
            
        except Exception as e:
            logger.error(f"[{self.name}] 任务拆分异常: {e}")
            return None
    
    # ============ 执行逻辑 ============
    
    async def _execute_direct(self, task: str) -> AgentResult:
        logger.info(f"[{self.name}] 直接执行模式（简单任务）")
        
        # 直接选择 researcher（启动时已保证存在）
        agent = self._registry.get("researcher")
        
        try:
            result = await agent.run(task)
            
            if result.is_success:
                return AgentResult.success(agent_name=self.name, content=result.content)
            return AgentResult.fail(
                agent_name=self.name,
                error="抱歉，我暂时无法回答这个问题，请换个方式描述。",
            )
                
        except Exception as e:
            logger.error(f"[{self.name}] 执行失败: {e}")
            return AgentResult.fail(
                agent_name=self.name,
                error="抱歉，处理您的请求时出现问题，请稍后重试。",
            )
    
    async def _execute_with_planner(self, task: str) -> AgentResult:
        logger.info(f"[{self.name}] 规划执行模式（复杂任务）")
        
        plan = await self._create_plan(task)
        if not plan:
            logger.error(f"[{self.name}] 无法生成执行计划")
            return AgentResult.fail(
                agent_name=self.name,
                error="抱歉，我暂时无法处理这个问题，请换个方式描述。",
            )
        self._state.plan = plan
        
        await self._execute_plan()
        
        if self._state.has_failures():
            failed = self._state.get_failed_steps()
            logger.warning(f"[{self.name}] 部分步骤失败: {[r.step_id for r in failed]}")
        
        final_answer = await self._synthesize_result()
        
        if not final_answer:
            logger.warning(f"[{self.name}] 未能生成有效结果")
            return AgentResult.fail(
                agent_name=self.name,
                error="抱歉，我暂时无法回答这个问题，请换个方式描述。",
            )
        
        return AgentResult.success(agent_name=self.name, content=final_answer)
    
    async def _create_plan(self, task: str) -> TaskPlan | None:
        if "planner" not in self._registry:
            return None
        
        planner = self._registry.get("planner")
        agent_names = self._registry.list_agent_names()
        available_agents = [n for n in agent_names if n != "planner"]
        
        planner_input = f"""任务: {task}
可用 Agents: {', '.join(available_agents)}
请制定执行计划。"""
        
        result = await planner.run(planner_input)
        if not result.is_success:
            return None
        
        try:
            plan_data = self._parse_plan_json(result.content)
            
            available_set = set(agent_names)
            for s in plan_data["steps"]:
                if s["agent_name"] not in available_set:
                    return None
            
            steps = [
                TaskStep(
                    step_id=s["step_id"],
                    agent_name=s["agent_name"],
                    description=s["description"],
                    dependencies=s.get("dependencies", []),
                )
                for s in plan_data["steps"]
            ]
            
            return TaskPlan(original_task=task, steps=steps)
            
        except Exception as e:
            logger.error(f"[{self.name}] 解析计划失败: {e}")
            return None
    
    def _parse_plan_json(self, content: str) -> dict:
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines)
        
        data = json.loads(content.strip())
        if "steps" not in data:
            raise ValueError("计划必须包含 steps")
        return data
    
    async def _execute_plan(self) -> None:
        if not self._state or not self._state.plan:
            return
        
        semaphore = asyncio.Semaphore(self._max_concurrent)
        running_tasks: dict[str, asyncio.Task] = {}
        max_iterations = len(self._state.plan.steps) * (self._max_split_depth + 2) * 3 + 20
        iteration = 0
        
        while not self._is_execution_complete() and iteration < max_iterations:
            iteration += 1
            
            for step in self._state.plan.get_blocked_steps():
                step.status = "skipped"
                self._state.add_execution_record(ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="skipped",
                    error="依赖步骤失败",
                ))
            
            ready_steps = [s for s in self._state.plan.get_ready_steps() 
                          if s.step_id not in running_tasks]
            
            for step in ready_steps:
                if len(running_tasks) >= self._max_concurrent:
                    break
                running_tasks[step.step_id] = asyncio.create_task(
                    self._execute_step_with_semaphore(step, semaphore)
                )
            
            if running_tasks:
                done, _ = await asyncio.wait(
                    running_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for step_id, task in list(running_tasks.items()):
                    if task in done:
                        del running_tasks[step_id]
                continue
            
            if not ready_steps and not running_tasks:
                break
        
        for task in running_tasks.values():
            if not task.done():
                task.cancel()
    
    def _is_execution_complete(self) -> bool:
        if not self._state or not self._state.plan:
            return True
        terminal_states = {"completed", "failed", "skipped"}
        return all(s.status in terminal_states for s in self._state.plan.steps)
    
    async def _execute_step_with_semaphore(
        self, step: TaskStep, semaphore: asyncio.Semaphore
    ) -> None:
        async with semaphore:
            try:
                await asyncio.wait_for(
                    self._execute_step_with_quality_check(step),
                    timeout=self._step_timeout,
                )
            except asyncio.TimeoutError:
                step.status = "failed"
                step.error = "执行超时"
                self._state.add_execution_record(ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=step.error,
                ))
            except Exception as e:
                step.status = "failed"
                step.error = str(e)
                self._state.add_execution_record(ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=step.error,
                ))
    
    async def _execute_step_with_quality_check(self, step: TaskStep) -> None:
        logger.info(f"[{self.name}] 执行步骤: {step.step_id} ({step.agent_name})")
        
        step.status = "running"
        input_data = self._prepare_step_input(step)
        retry_count = 0
        
        while retry_count <= self._max_retries:
            try:
                agent = self._registry.get(step.agent_name)
                result = await agent.run(input_data)
                
                if result.is_success:
                    check_result = await self._quality_check(step, result, retry_count)
                    
                    if check_result.passed:
                        step.status = "completed"
                        step.output_data = result.content
                        self._state.add_execution_record(ExecutionRecord(
                            step_id=step.step_id,
                            agent_name=step.agent_name,
                            status="success",
                            output_result=result.content,
                        ))
                        logger.info(f"[{self.name}] 步骤完成")
                        return
                    
                    logger.warning(f"[{self.name}] 质量检查未通过: {check_result.feedback}")
                    
                    if check_result.needs_retry and retry_count < self._max_retries:
                        retry_count += 1
                        logger.info(f"[{self.name}] 重试 ({retry_count}/{self._max_retries})")
                        input_data = f"{step.description}\n\n上次问题: {check_result.feedback}\n请改进。"
                        continue
                    
                    if check_result.needs_split:
                        logger.info(f"[{self.name}] 尝试拆分任务: {step.step_id}")
                        
                        sub_steps = await self._split_task(step)
                        
                        if sub_steps and len(sub_steps) > 0:
                            for sub_step in sub_steps:
                                await self._execute_step_with_quality_check(sub_step)
                            
                            success_count = sum(
                                1 for s in sub_steps 
                                if s.status == "completed"
                            )
                            
                            if success_count > 0:
                                merged_output = "\n\n".join(
                                    s.output_data for s in sub_steps 
                                    if s.output_data
                                )
                                step.status = "completed"
                                step.output_data = merged_output
                                logger.info(
                                    f"[{self.name}] 拆分任务完成 "
                                    f"({success_count}/{len(sub_steps)} 成功)"
                                )
                                return
                    
                    step.status = "failed"
                    step.error = check_result.feedback
                    self._state.add_execution_record(ExecutionRecord(
                        step_id=step.step_id,
                        agent_name=step.agent_name,
                        status="failed",
                        error=step.error,
                    ))
                    return
                
                else:
                    step.status = "failed"
                    step.error = result.error
                    self._state.add_execution_record(ExecutionRecord(
                        step_id=step.step_id,
                        agent_name=step.agent_name,
                        status="failed",
                        error=result.error,
                    ))
                    return
                    
            except Exception as e:
                step.status = "failed"
                step.error = str(e)
                self._state.add_execution_record(ExecutionRecord(
                    step_id=step.step_id,
                    agent_name=step.agent_name,
                    status="failed",
                    error=str(e),
                ))
                return
    
    def _prepare_step_input(self, step: TaskStep) -> str:
        if not step.dependencies:
            return step.description
        
        parts = [f"任务: {step.description}"]
        for dep_id in step.dependencies:
            if self._state and self._state.plan:
                dep_step = self._state.plan.get_step(dep_id)
                if dep_step and dep_step.output_data:
                    parts.append(f"\n--- {dep_id} 的结果 ---\n{dep_step.output_data}")
        
        return "\n".join(parts)
    
    async def _synthesize_result(self) -> str | None:
        if not self._state:
            return None
        
        if "writer" in self._registry:
            writer = self._registry.get("writer")
            
            results = []
            for r in self._state.execution_records:
                if r.status == "success" and r.output_result:
                    results.append(f"=== {r.step_id} ===\n{r.output_result}")
            
            if not results:
                return None
            
            result = await writer.run(
                f"原始任务: {self._state.original_task}\n\n{chr(10).join(results)}\n\n请综合撰写报告。"
            )
            
            if result.is_success:
                return result.content
            return "\n\n".join(results)
        
        for r in reversed(self._state.execution_records):
            if r.status == "success" and r.output_result:
                return r.output_result
        
        return None
    
    def _sanitize_error(self, error: str) -> str:
        return error[:200] + "..." if len(error) > 200 else error
    
    async def close(self) -> None:
        for name in self._registry.list_agent_names():
            agent = self._registry.get(name)
            if hasattr(agent, "close"):
                await agent.close()
        await super().close()
