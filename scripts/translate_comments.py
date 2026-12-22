#!/usr/bin/env python3
"""将项目中的英文注释翻译为中文。"""

import os
import re
from pathlib import Path

# 翻译映射表
TRANSLATIONS = {
    # 模块文档字符串
    '"""Supervisor Agent - 负责协调子 Agent 的父 Agent。"""': '"""Supervisor Agent - 负责协调子 Agent 的父 Agent。"""',
    '"""Planner Agent - 负责任务规划的子 Agent。"""': '"""Planner Agent - 负责任务规划的子 Agent。"""',
    '"""Research Agent implementation.\n\nStage 1: Single agent that uses LLM knowledge for research tasks.\nNo web search or external tools.\n"""': '"""Research Agent 实现。\n\nStage 1：使用 LLM 知识进行研究任务的单 Agent。\n无网络搜索或外部工具。\n"""',
    '"""Writer Agent implementation.\n\nStage 2: Agent that synthesizes research results into structured reports.\n"""': '"""Writer Agent 实现。\n\nStage 2：将研究结果综合成结构化报告的 Agent。\n"""',
    '"""工具基类定义。"""': '"""工具基类定义。"""',
    '"""工具注册表，用于管理可用工具。"""': '"""工具注册表，用于管理可用工具。"""',
    '"""使用 Pydantic Settings 进行配置管理。"""': '"""使用 Pydantic Settings 进行配置管理。"""',
    '"""云端 LLM 客户端实现。"""': '"""云端 LLM 客户端实现。"""',
    '"""LLM 基类接口。"""': '"""LLM 基类接口。"""',
    '"""LLM 响应数据结构。"""': '"""LLM 响应数据结构。"""',
    '"""Task Planner for generating execution plans.\n\nThe Planner takes a user task and generates a structured TaskPlan\nwith steps assigned to registered agents.\n"""': '"""任务规划器，用于生成执行计划。\n\nPlanner 接收用户任务，生成结构化的 TaskPlan，\n其中包含分配给已注册 Agent 的步骤。\n"""',
    '"""Agent 注册表，用于管理可用 Agent。"""': '"""Agent 注册表，用于管理可用 Agent。"""',
    '"""Orchestrator 数据结构和类型。"""': '"""Orchestrator 数据结构和类型。"""',
    '"""任务路由器，决定哪个 Agent 处理任务。"""': '"""任务路由器，决定哪个 Agent 处理任务。"""',
    '"""数据库连接和初始化。"""': '"""数据库连接和初始化。"""',
    '"""存储数据模型。"""': '"""存储数据模型。"""',
    '"""会话数据库操作仓库。"""': '"""会话数据库操作仓库。"""',
    '"""消息数据库操作仓库。"""': '"""消息数据库操作仓库。"""',
    '"""聊天服务，用于管理对话。"""': '"""聊天服务，用于管理对话。"""',
    '"""会话管理服务。"""': '"""会话管理服务。"""',
    '"""创建聊天服务及其依赖的构建器。"""': '"""创建聊天服务及其依赖的构建器。"""',
    '"""AgentHub UI 组件。"""': '"""AgentHub UI 组件。"""',
    '"""AgentHub 主入口，使用 Streamlit UI。"""': '"""AgentHub 主入口，使用 Streamlit UI。"""',
    '"""Pytest 配置和测试 fixtures。"""': '"""Pytest 配置和测试 fixtures。"""',
    '"""SupervisorAgent 测试脚本。"""': '"""SupervisorAgent 测试脚本。"""',
    
    # 类文档字符串
    '"""Agent specialized in technical research using LLM knowledge.\n    \n    This agent:\n    - Answers technical questions using model\'s training knowledge\n    - Does NOT have access to real-time web search\n    - Clearly indicates when information may be outdated or uncertain\n    \n    Use this agent for:\n    - Explaining technical concepts\n    - Answering programming questions\n    - Providing conceptual analysis\n    """': '"""使用 LLM 知识进行技术研究的 Agent。\n    \n    此 Agent：\n    - 使用模型训练知识回答技术问题\n    - 无实时网络搜索能力\n    - 明确指出信息可能过时或不确定\n    \n    适用于：\n    - 解释技术概念\n    - 回答编程问题\n    - 提供概念分析\n    """',
    '"""Agent specialized in writing structured reports from research results.\n    \n    This agent:\n    - Takes research results as input\n    - Synthesizes them into clear, structured reports\n    - Does NOT fabricate data or claims\n    - Clearly states limitations when research is insufficient\n    \n    Use this agent for:\n    - Creating final reports\n    - Summarizing research findings\n    - Writing documentation\n    """': '"""专门根据研究结果撰写结构化报告的 Agent。\n    \n    此 Agent：\n    - 接收研究结果作为输入\n    - 将其综合成清晰、结构化的报告\n    - 不编造数据或声明\n    - 研究不足时明确说明局限性\n    \n    适用于：\n    - 创建最终报告\n    - 总结研究发现\n    - 编写文档\n    """',
    '"""LLM 函数调用的工具定义。"""': '"""LLM 函数调用的工具定义。"""',
    '"""工具基类。"""': '"""工具基类。"""',
    '"""简单函数的工具包装器。"""': '"""简单函数的工具包装器。"""',
    '"""工具管理注册表。"""': '"""工具管理注册表。"""',
    '"""从环境变量加载的应用设置。"""': '"""从环境变量加载的应用设置。"""',
    '"""使用 OpenAI 兼容 API 的云端 LLM 客户端。"""': '"""使用 OpenAI 兼容 API 的云端 LLM 客户端。"""',
    '"""对话中的消息。"""': '"""对话中的消息。"""',
    '"""LLM 实现的抽象基类。"""': '"""LLM 实现的抽象基类。"""',
    '"""LLM 响应的 Token 使用信息。"""': '"""LLM 响应的 Token 使用信息。"""',
    '"""标准 LLM 响应结构。"""': '"""标准 LLM 响应结构。"""',
    '"""Supervisor 执行失败时抛出。"""': '"""Supervisor 执行失败时抛出。"""',
    '"""协调多 Agent 任务执行。"""': '"""协调多 Agent 任务执行。"""',
    '"""规划失败时抛出。"""': '"""规划失败时抛出。"""',
    '"""通过拆解复杂任务来规划任务执行。"""': '"""通过拆解复杂任务来规划任务执行。"""',
    '"""Agent 管理注册表。"""': '"""Agent 管理注册表。"""',
    '"""任务执行状态。"""': '"""任务执行状态。"""',
    '"""任务优先级级别。"""': '"""任务优先级级别。"""',
    '"""由 Agent 处理的任务。"""': '"""由 Agent 处理的任务。"""',
    '"""已注册 Agent 的信息。"""': '"""已注册 Agent 的信息。"""',
    '"""任务路由决策结果。"""': '"""任务路由决策结果。"""',
    '"""Orchestrator 执行响应。"""': '"""Orchestrator 执行响应。"""',
    '"""将任务路由到合适的 Agent。"""': '"""将任务路由到合适的 Agent。"""',
    '"""SQLite 数据库管理器。"""': '"""SQLite 数据库管理器。"""',
    '"""聊天会话模型。"""': '"""聊天会话模型。"""',
    '"""聊天消息模型。"""': '"""聊天消息模型。"""',
    '"""Session 增删改查操作仓库。"""': '"""Session 增删改查操作仓库。"""',
    '"""Message 增删改查操作仓库。"""': '"""Message 增删改查操作仓库。"""',
    '"""聊天交互服务。"""': '"""聊天交互服务。"""',
    '"""聊天会话管理服务。"""': '"""聊天会话管理服务。"""',
    '"""使用流式 API 构建 ChatService 的构建器。"""': '"""使用流式 API 构建 ChatService 的构建器。"""',
    
    # 方法文档字符串
    '"""Initialize the Cloud LLM client.\n\n        Args:\n            settings: Application settings containing LLM configuration.\n        """': '"""初始化云端 LLM 客户端。\n\n        Args:\n            settings: 包含 LLM 配置的应用设置。\n        """',
    '"""获取或创建 AsyncOpenAI 客户端。"""': '"""获取或创建 AsyncOpenAI 客户端。"""',
    '"""关闭 LLM 客户端并释放资源。"""': '"""关闭 LLM 客户端并释放资源。"""',
    '"""LLM 错误的基类异常。"""': '"""LLM 错误的基类异常。"""',
    '"""LLM 返回空响应时抛出。"""': '"""LLM 返回空响应时抛出。"""',
    '"""Initialize a message.\n\n        Args:\n            role: The role of the message sender.\n            content: The content of the message.\n        """': '"""初始化消息。\n\n        Args:\n            role: 消息发送者角色。\n            content: 消息内容。\n        """',
    '"""将消息转换为字典格式。"""': '"""将消息转换为字典格式。"""',
    '"""异步上下文管理器入口。"""': '"""异步上下文管理器入口。"""',
    '"""异步上下文管理器出口。"""': '"""异步上下文管理器出口。"""',
    '"""检查响应是否完整（未被截断）。"""': '"""检查响应是否完整（未被截断）。"""',
    
    # 配置相关
    '"""确保 API 密钥不为空。"""': '"""确保 API 密钥不为空。"""',
    '"""确保模型名称不为空。"""': '"""确保模型名称不为空。"""',
    '"""确保基础 URL 格式正确。"""': '"""确保基础 URL 格式正确。"""',
    '"""获取 API 密钥字符串。"""': '"""获取 API 密钥字符串。"""',
    '"""Get cached settings instance.\n\n    Uses lru_cache to ensure only one instance is created.\n    """': '"""获取缓存的设置实例。\n\n    使用 lru_cache 确保只创建一个实例。\n    """',
    '"""Clear the settings cache.\n\n    Useful for testing or when settings need to be reloaded.\n    """': '"""清除设置缓存。\n\n    用于测试或需要重新加载设置时。\n    """',
    
    # 工具相关
    '"""Convert to OpenAI function schema format.\n\n        Returns:\n            OpenAI function schema.\n        """': '"""转换为 OpenAI 函数模式格式。\n\n        Returns:\n            OpenAI 函数模式。\n        """',
    '"""Get tool definition.\n\n        Returns:\n            Tool definition for LLM.\n        """': '"""获取工具定义。\n\n        Returns:\n            LLM 工具定义。\n        """',
    '"""Execute the tool.\n\n        Args:\n            **kwargs: Tool arguments.\n\n        Returns:\n            Tool execution result as string.\n        """': '"""执行工具。\n\n        Args:\n            **kwargs: 工具参数。\n\n        Returns:\n            工具执行结果字符串。\n        """',
    '"""Get OpenAI function schema.\n\n        Returns:\n            OpenAI function schema.\n        """': '"""获取 OpenAI 函数模式。\n\n        Returns:\n            OpenAI 函数模式。\n        """',
    '"""Initialize function tool.\n\n        Args:\n            name: Tool name.\n            description: Tool description.\n            parameters: JSON Schema for parameters.\n            func: Function to execute.\n        """': '"""初始化函数工具。\n\n        Args:\n            name: 工具名称。\n            description: 工具描述。\n            parameters: 参数的 JSON Schema。\n            func: 要执行的函数。\n        """',
    '"""Execute the function.\n\n        Args:\n            **kwargs: Function arguments.\n\n        Returns:\n            Function result as string.\n        """': '"""执行函数。\n\n        Args:\n            **kwargs: 函数参数。\n\n        Returns:\n            函数结果字符串。\n        """',
    '"""处理异步函数"""': '"""处理异步函数"""',
    '"""Decorator to create a tool from a function.\n\n    Args:\n        name: Tool name.\n        description: Tool description.\n        parameters: JSON Schema for parameters.\n\n    Returns:\n        Decorator function.\n    """': '"""装饰器：从函数创建工具。\n\n    Args:\n        name: 工具名称。\n        description: 工具描述。\n        parameters: 参数的 JSON Schema。\n\n    Returns:\n        装饰器函数。\n    """',
    '"""初始化空注册表。"""': '"""初始化空注册表。"""',
    '"""Register a tool.\n\n        Args:\n            tool: Tool to register.\n        """': '"""注册工具。\n\n        Args:\n            tool: 要注册的工具。\n        """',
    '"""Unregister a tool by name.\n\n        Args:\n            name: Tool name.\n\n        Returns:\n            True if tool was removed, False if not found.\n        """': '"""按名称注销工具。\n\n        Args:\n            name: 工具名称。\n\n        Returns:\n            工具被移除返回 True，未找到返回 False。\n        """',
    '"""Get tool by name.\n\n        Args:\n            name: Tool name.\n\n        Returns:\n            Tool if found, None otherwise.\n        """': '"""按名称获取工具。\n\n        Args:\n            name: 工具名称。\n\n        Returns:\n            找到返回工具，否则返回 None。\n        """',
    '"""List all registered tool definitions.\n\n        Returns:\n            List of tool definitions.\n        """': '"""列出所有已注册的工具定义。\n\n        Returns:\n            工具定义列表。\n        """',
    '"""Get OpenAI function schemas for all tools.\n\n        Returns:\n            List of OpenAI function schemas.\n        """': '"""获取所有工具的 OpenAI 函数模式。\n\n        Returns:\n            OpenAI 函数模式列表。\n        """',
    '"""Execute a tool by name.\n\n        Args:\n            name: Tool name.\n            **kwargs: Tool arguments.\n\n        Returns:\n            Tool execution result.\n\n        Raises:\n            KeyError: If tool not found.\n        """': '"""按名称执行工具。\n\n        Args:\n            name: 工具名称。\n            **kwargs: 工具参数。\n\n        Returns:\n            工具执行结果。\n\n        Raises:\n            KeyError: 工具未找到时。\n        """',
    '"""检查工具是否已注册。"""': '"""检查工具是否已注册。"""',
    '"""获取已注册工具数量。"""': '"""获取已注册工具数量。"""',
}

def translate_file(file_path):
    """翻译单个文件中的注释。"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"读取文件失败 {file_path}: {e}")
        return False
    
    original = content
    for english, chinese in TRANSLATIONS.items():
        content = content.replace(english, chinese)
    
    if content != original:
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"已翻译: {file_path}")
            return True
        except Exception as e:
            print(f"写入文件失败 {file_path}: {e}")
            return False
    
    return False

def main():
    """主函数：扫描并翻译所有项目文件。"""
    project_root = Path("/home/lipengyang/agent-hub")
    
    # 排除目录
    exclude_dirs = {".venv", ".git", "__pycache__", ".pytest_cache"}
    
    # 扫描所有 Python 文件
    count = 0
    for file_path in project_root.rglob("*.py"):
        # 跳过排除目录
        if any(part in exclude_dirs for part in file_path.parts):
            continue
        
        if translate_file(file_path):
            count += 1
    
    print(f"\n总计翻译了 {count} 个文件")

if __name__ == "__main__":
    main()
