# AgentHub Architecture

## Overview

AgentHub is a Multi-Agent intelligent assistant based on Supervisor architecture. This document describes the system architecture and design decisions.

## Architecture Layers

The system follows a layered architecture pattern:

```
┌─────────────────────────────────────────────────────────┐
│                    UI Layer (Streamlit)                  │
│                   [Stage 4 - Planned]                    │
├─────────────────────────────────────────────────────────┤
│                 Application Layer                        │
│              (ChatService, SessionService)               │
│                   [Stage 3 - Planned]                    │
├─────────────────────────────────────────────────────────┤
│                 Orchestrator Layer                       │
│              (Supervisor, Planner, Router)               │
│                   [Stage 2 - Complete]                   │
├─────────────────────────────────────────────────────────┤
│                    Agent Layer                           │
│            (ResearchAgent, WriterAgent)                  │
│                   [Stage 1-2 - Complete]                 │
├─────────────────────────────────────────────────────────┤
│                     Core Layer                           │
│          (Config, LLM Interface, Schemas)               │
│                   [Stage 0 - Complete]                   │
├─────────────────────────────────────────────────────────┤
│                   Storage Layer                          │
│              (SQLite, Persistence)                       │
│                   [Stage 3 - Planned]                    │
└─────────────────────────────────────────────────────────┘
```

## Core Layer (Stage 0)

### Configuration Management

Located in `app/core/config.py`:

- Uses Pydantic Settings for type-safe configuration
- Loads from environment variables and `.env` file
- API Key stored as `SecretStr` for security
- Uses `lru_cache` to cache the settings object
- Validates required fields and value constraints

### LLM Interface

Located in `app/core/llm/`:

#### Base Abstraction (`base.py`)

- `BaseLLM`: Abstract base class for LLM implementations
- `Message`: Simple message class with role and content
- Supports async context manager for resource management

#### Response Schema (`schemas.py`)

- `TokenUsage`: Token usage statistics (prompt, completion, total)
- `LLMResponse`: Standard response with content, model, tokens, and finish reason

#### Cloud Implementation (`client.py`)

- `CloudLLM`: Implementation using OpenAI-compatible API
- Uses `AsyncOpenAI` client for async operations
- Handles various error types:
  - Authentication errors
  - Rate limit errors
  - Timeout errors
  - Connection errors
  - API errors
- Custom exceptions: `LLMError`, `EmptyResponseError`

## Agent Layer (Stage 1)

### Agent Schemas (`app/agents/schemas.py`)

- `AgentResult`: Unified result structure
  - `agent_name`: Agent identifier
  - `status`: success | failed | partial
  - `content`: Result content
  - `error`: Error message if failed

### BaseAgent (`app/agents/base.py`)

Abstract base class providing:
- `agent_name`: Agent identifier
- `llm`: LLM client dependency
- `run(task: str)`: Async execution method
- `close()`: Resource cleanup
- Context manager support

### ResearchAgent (`app/agents/researcher.py`)

Specialized agent for technical research:
- System prompt for technical analysis
- Dependency injection of LLM client
- Error handling and logging
- Returns `AgentResult`

### WriterAgent (`app/agents/writer.py`)

Specialized agent for report writing:
- Synthesizes research results
- Creates structured reports
- Markdown formatting

### Prompts (`app/agents/prompts.py`)

System prompts for each agent type:
- `RESEARCHER_PROMPT`: Technical research prompt
- `WRITER_PROMPT`: Report writing prompt

## Orchestrator Layer (Stage 2)

### Schemas (`app/orchestrator/schemas.py`)

#### TaskStep

A single step in a task plan:
- `step_id`: Unique identifier
- `agent_name`: Agent to execute
- `description`: What the step accomplishes
- `dependencies`: List of step_ids that must complete first
- `status`: pending | running | completed | failed | skipped

#### TaskPlan

Structured plan for complex tasks:
- `plan_id`: Unique identifier
- `original_task`: User's original request
- `steps`: List of `TaskStep` objects
- Validates for:
  - Duplicate step_ids
  - Missing dependencies
  - Circular dependencies

#### ExecutionRecord

Record of agent execution:
- `step_id`: Task step ID
- `agent_name`: Agent that executed
- `status`: success | failed | skipped
- `input_summary`: Input to the agent
- `output_result`: Agent output
- `error`: Error message if failed

#### AgentState

Shared state for multi-agent execution:
- `original_task`: User's original task
- `plan`: Generated `TaskPlan`
- `execution_records`: List of execution records
- `final_answer`: Synthesized final answer
- Helper methods:
  - `add_execution_record()`
  - `has_failures()`
  - `get_failed_steps()`
  - `all_steps_completed()`
- Compatibility properties:
  - `content`: Alias for `final_answer`
  - `success`: True if all steps completed
  - `agent_used`: Last successful agent

### AgentRegistry (`app/orchestrator/agent_registry.py`)

Registry for managing agents:
- `register(agent, description, capabilities)`: Register an agent
- `get(agent_name)`: Get agent by name
- `get_info(agent_name)`: Get agent metadata
- `list_agent_names()`: List all registered agents
- Raises `AgentNotFoundError` or `AgentAlreadyRegisteredError`

### Planner (`app/orchestrator/planner.py`)

LLM-based task planner:
- Analyzes user task
- Generates `TaskPlan` with steps
- Ensures plan uses registered agents
- Validates dependencies
- Returns JSON plan from LLM response

### Supervisor (`app/orchestrator/supervisor.py`)

Orchestrates multi-agent execution:

```
User Task
    ↓
Supervisor.execute()
    ↓
Planner.plan() → TaskPlan
    ↓
Execute steps in dependency order:
  → ResearchAgent
  → WriterAgent
    ↓
Final Answer
```

Features:
- Accepts `str` or `Task` object
- Sequential step execution (Stage 2)
- Records execution results
- Calls WriterAgent for synthesis
- Proper error handling and logging
- Context manager support

### Usage Example

```python
from app.orchestrator import Supervisor
from app.agents import ResearchAgent, WriterAgent
from app.core.llm import CloudLLM
from app.core.config import get_settings

async def main():
    settings = get_settings()
    llm = CloudLLM(settings)
    
    researcher = ResearchAgent(llm)
    writer = WriterAgent(llm)
    
    async with Supervisor(llm) as supervisor:
        supervisor.register_agent(researcher, "Research topics")
        supervisor.register_agent(writer, "Write reports")
        
        state = await supervisor.execute("Research Python async and write a report")
        
        if state.success:
            print(state.final_answer)
        else:
            print(f"Failed: {state.get_failed_steps()}")
```

## Design Principles

1. **No Framework Lock-in**: Business logic doesn't depend on LangChain/LangGraph
2. **Provider Agnostic**: Support any OpenAI-compatible endpoint
3. **Configuration Driven**: All settings via environment variables
4. **Resource Safety**: Proper cleanup with async context managers
5. **Error Transparency**: Clear error messages for debugging
6. **Dependency Injection**: Agents receive LLM client, not creating their own

## Security

- API keys never logged or exposed in string representations
- `.env` file excluded from version control
- Secrets stored as `SecretStr`

## Testing Strategy

- Unit tests with mocked API responses
- Integration tests for component interaction
- Real API tests via explicit script (not automated tests)
- 221 unit tests passing

## Data Flow

```
User Input → Supervisor → Planner → TaskPlan
    ↓
Execute Steps → Agent.run() → LLM → AgentResult
    ↓
ExecutionRecord → AgentState → Final Answer
```

## Future Stages

### Stage 3: Application Layer

- ChatService for conversation management
- SessionService for session persistence
- Integration with UI

### Stage 4: UI Layer

- Streamlit web interface
- Real-time chat experience
- Session management UI

### Stage 5: Tool Integration

- Web search tools
- Code execution
- File operations

---

## Multi-Agent 架构更新

### 新架构设计

将 Supervisor 改造为父 Agent，Planner、Researcher、Writer 作为 sub-agent：

```
┌─────────────────────────────────────────────────────────┐
│                 SupervisorAgent (父 Agent)               │
│  职责: 接收任务、决策调度、质量检查、综合结果              │
│  继承: SimpleBaseAgent                                   │
├─────────────────────────────────────────────────────────┤
│                    Sub-Agents (子 Agent)                 │
│                                                         │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐       │
│  │ PlannerAgent │ │ResearchAgent│ │ WriterAgent │       │
│  │ 职责: 任务规划 │ │ 职责: 技术研究│ │ 职责: 撰写报告│       │
│  │ 继承: SimpleBaseAgent        │               │       │
│  └─────────────┘ └─────────────┘ └─────────────┘       │
└─────────────────────────────────────────────────────────┘
```

### 新增文件

| 文件 | 说明 |
|------|------|
| `app/agents/planner.py` | PlannerAgent - 任务规划 Agent |
| `app/agents/supervisor.py` | SupervisorAgent - 父 Agent |

### 使用方式

```python
from app.agents import SupervisorAgent, PlannerAgent, ResearchAgent, WriterAgent

# 创建父 Agent
supervisor = SupervisorAgent(llm)

# 创建子 Agents
planner = PlannerAgent(llm)
researcher = ResearchAgent(llm)
writer = WriterAgent(llm)

# 注册子 Agents
supervisor.register_sub_agent(planner, "任务规划")
supervisor.register_sub_agent(researcher, "技术研究")
supervisor.register_sub_agent(writer, "撰写报告")

# 执行任务
result = await supervisor.run("研究 Python 异步编程")
```

### 与原 Supervisor 的区别

| 特性 | 原 Supervisor | 新 SupervisorAgent |
|------|---------------|-------------------|
| 类型 | Orchestrator 类 | Agent (继承 SimpleBaseAgent) |
| Planner | 内部组件 | Sub-agent |
| 可复用性 | 仅作为编排器 | 可独立使用或被注册 |
| 统一抽象 | 否 | 是，所有角色都是 Agent |

### 执行流程

1. 用户任务 → SupervisorAgent.run()
2. SupervisorAgent 调用 PlannerAgent 生成计划
3. 按 TaskPlan 执行步骤
4. 收集各 Agent 结果
5. 调用 WriterAgent 综合输出
