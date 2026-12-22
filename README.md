# AgentHub

一个基于 Supervisor 架构的手写多 Agent 协作系统，支持任务规划、研究与报告生成的异步流水线执行。

## 技术栈

- Python 3.12+
- uv
- Streamlit
- OpenAI Python SDK
- Pydantic
- SQLite
- pytest

## 快速开始

### 环境要求

- Python 3.12+
- uv

### 安装

```bash
cd agent-hub
uv sync --extra dev
```

### 配置

1. 复制配置文件：
   ```bash
   cp .env.example .env
   ```

2. 编辑 `.env` 填入 API Key：
   ```
   LLM_API_KEY=your-api-key-here
   LLM_MODEL=gpt-4o
   ```

### 运行示例

```bash
# 单 Agent
uv run python scripts/run_researcher.py "什么是 Python 装饰器？"

# 多 Agent（Supervisor）
uv run python scripts/run_supervisor_agent.py "研究 FastAPI 并写一份入门指南"

# Streamlit UI
uv run streamlit run app/main.py
```

### 测试

```bash
# 单元测试
uv run pytest

# 真实 LLM 测试
REAL_LLM_TEST=1 uv run pytest tests/integration/test_researcher_llm.py -v
```

## 架构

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
│     (SupervisorAgent, ResearchAgent, WriterAgent)    │
├─────────────────────────────────────────────────────┤
│                    Core Layer                        │
│              (Config, LLM Interface)                 │
├─────────────────────────────────────────────────────┤
│                   Storage Layer                      │
│            (SQLite, Session, Message)                │
└─────────────────────────────────────────────────────┘
```

## 核心特性

| 特性 | 说明 |
|------|------|
| 意图识别 | 规则 + LLM 混合判断任务复杂度 |
| 任务规划 | 自动拆解复杂任务为执行步骤 |
| 质量检查 | 规则 + LLM 检查输出质量 |
| 重试降级 | 步骤失败自动重试，支持降级 Agent |
| 任务拆分 | 质量不达标时自动拆分子任务 |
| 部分结果 | 部分步骤失败仍可输出可用结果 |

## 开发阶段

| Stage | Description | Status |
|-------|-------------|--------|
| Stage 0 | 项目初始化、LLM 基础设施 | ✅ 完成 |
| Stage 1 | 单 Agent（ResearchAgent） | ✅ 完成 |
| Stage 2 | Supervisor 多 Agent 编排 | ✅ 完成 |
| Stage 3 | 应用层（ChatService） | 📋 计划中 |
| Stage 4 | UI 层（Streamlit） | 📋 计划中 |
| Stage 5 | 工具集成 | 📋 计划中 |

## 示例代码

### SupervisorAgent

```python
from app.agents import SupervisorAgent, ResearchAgent, WriterAgent
from app.core.llm import CloudLLM
from app.core.config import get_settings

async def main():
    settings = get_settings()
    llm = CloudLLM(settings)
    
    supervisor = SupervisorAgent(llm)
    supervisor.register_sub_agent(ResearchAgent(llm), "技术调研")
    supervisor.register_sub_agent(WriterAgent(llm), "报告撰写")
    
    result = await supervisor.run("研究 Python 异步编程并写一份入门教程")
    print(result.content)
```

## License

MIT
