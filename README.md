# AgentHub

Multi-Agent intelligent assistant based on Supervisor architecture.

## Tech Stack

- Python 3.12+
- uv
- Streamlit
- OpenAI Python SDK
- Pydantic
- SQLite
- pytest

## Quick Start

### Prerequisites

- Python 3.12+
- uv

### Installation

```bash
cd agent-hub
uv sync --extra dev
```

### Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and fill in your API credentials:
   ```
   LLM_API_KEY=your-api-key-here
   LLM_MODEL=gpt-4o
   ```

### Run ResearchAgent (Stage 1)

```bash
# Default task
uv run python scripts/run_researcher.py

# Custom task
uv run python scripts/run_researcher.py "What is Python?"
```

### Run Streamlit UI (Stage 5)

```bash
uv run streamlit run app/main.py
```

### Running Tests

```bash
# Unit tests
uv run pytest

# With real LLM
REAL_LLM_TEST=1 uv run pytest tests/integration/test_researcher_llm.py -v
```

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    UI Layer (Streamlit)              │
├─────────────────────────────────────────────────────┤
│                 Application Layer                    │
│              (ChatService, SessionService)           │
├─────────────────────────────────────────────────────┤
│                 Orchestrator Layer                   │
│                (Supervisor, Router)                  │
├─────────────────────────────────────────────────────┤
│                    Agent Layer                       │
│     (ResearchAgent, SimpleBaseAgent, Tools)          │
├─────────────────────────────────────────────────────┤
│                    Core Layer                        │
│              (Config, LLM Interface)                 │
├─────────────────────────────────────────────────────┤
│                   Storage Layer                      │
│            (SQLite, Session, Message)                │
└─────────────────────────────────────────────────────┘
```

## Development Stages

| Stage | Description | Status |
|-------|-------------|--------|
| Stage 0 | Project initialization, LLM infrastructure | ✅ Complete |
| Stage 1 | Single Agent (ResearchAgent) | ✅ Complete |
| Stage 2 | Supervisor orchestration (Multi-Agent) | ✅ Complete |
| Stage 3 | Application layer (ChatService) | 🔄 Planned |
| Stage 4 | UI layer (Streamlit) | 📋 Planned |
| Stage 5 | Tool integration | 📋 Planned |

## Stage 1 Details

### Files

```
app/agents/
├── __init__.py
├── base.py          # BaseAgent abstract class
├── schemas.py       # AgentResult
├── prompts.py       # System prompts for agents
└── researcher.py    # ResearchAgent implementation
```

### ResearchAgent

A simple agent that answers technical questions using LLM knowledge.

```python
from app.agents import ResearchAgent
from app.core.llm import CloudLLM
from app.core.config import get_settings

async def main():
    settings = get_settings()
    llm = CloudLLM(settings)
    
    async with ResearchAgent(llm=llm) as agent:
        result = await agent.run("What is Python?")
        print(result.content)
```

## Stage 2 Details

### Files

```
app/orchestrator/
├── __init__.py
├── schemas.py       # TaskStep, TaskPlan, ExecutionRecord, AgentState
├── agent_registry.py # AgentRegistry
├── planner.py       # Planner (LLM-based task planning)
└── supervisor.py    # Supervisor (orchestrates multi-agent execution)

app/agents/
└── writer.py        # WriterAgent (synthesizes final reports)

scripts/
└── run_supervisor.py # Verification script
```

### Architecture

Stage 2 implements a Supervisor-based multi-agent orchestration:

```
User Task
    ↓
Supervisor.execute()
    ↓
Planner.plan() → TaskPlan (steps with dependencies)
    ↓
Execute steps in order:
  → step_1: ResearchAgent (research)
  → step_2: WriterAgent (write report)
    ↓
Final Answer
```

### Supervisor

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
        
        state = await supervisor.execute("Research Python async")
        print(state.final_answer)
```

### Run Supervisor Verification

```bash
uv run python scripts/run_supervisor.py
```

## License

MIT

---

## Multi-Agent Architecture (Updated)

### Supervisor as Parent Agent

The Supervisor is now an Agent (SupervisorAgent) that orchestrates sub-agents:

```
SupervisorAgent (Parent Agent)
    ├── PlannerAgent (Sub-agent)     - Task planning
    ├── ResearchAgent (Sub-agent)    - Technical research
    └── WriterAgent (Sub-agent)      - Report writing
```

### Usage

```python
from app.agents import SupervisorAgent, PlannerAgent, ResearchAgent, WriterAgent
from app.core.llm import CloudLLM

async def main():
    llm = CloudLLM(settings)
    
    # Create parent agent
    supervisor = SupervisorAgent(llm)
    
    # Register sub-agents
    supervisor.register_sub_agent(PlannerAgent(llm), "Task planning")
    supervisor.register_sub_agent(ResearchAgent(llm), "Research")
    supervisor.register_sub_agent(WriterAgent(llm), "Writing")
    
    # Execute
    result = await supervisor.run("Research Python async programming")
    print(result.content)
```

### Run SupervisorAgent

```bash
uv run python scripts/run_supervisor_agent.py
```
