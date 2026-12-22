"""LLM 响应数据结构。"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenUsage:
    """LLM 响应的 Token 使用信息。"""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class LLMResponse:
    """标准 LLM 响应结构。"""

    content: str
    model: str
    token_usage: TokenUsage | None
    finish_reason: str | None
    raw_response: Any | None = None

    @property
    def is_complete(self) -> bool:
        """检查响应是否完整（未被截断）。"""
        return self.finish_reason == "stop"
