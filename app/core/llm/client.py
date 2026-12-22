"""云端 LLM 客户端实现。"""

from typing import Any

from openai import APIConnectionError, APIError, AuthenticationError, APITimeoutError, AsyncOpenAI, RateLimitError

from ..config import Settings
from .base import BaseLLM, LLMResponse, Message
from .schemas import TokenUsage


class CloudLLM(BaseLLM):
    """使用 OpenAI 兼容 API 的云端 LLM 客户端。"""

    def __init__(self, settings: Settings) -> None:
        """初始化云端 LLM 客户端。

        Args:
            settings: 包含 LLM 配置的应用设置。
        """
        self._settings = settings
        self._client: AsyncOpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        """获取或创建 AsyncOpenAI 客户端。"""
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._settings.api_key,
                base_url=self._settings.llm_base_url,
                timeout=self._settings.llm_timeout,
                max_retries=self._settings.llm_max_retries,
            )
        return self._client

    async def generate(
        self,
        messages: list[Message],
        temperature: float | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a response from the cloud LLM.

        Args:
            messages: List of messages in the conversation.
            temperature: Optional temperature override.
            tools: Optional list of tool schemas for function calling.
            **kwargs: Additional arguments to pass to the API.

        Returns:
            LLMResponse containing the generated content and metadata.

        Raises:
            LLMError: When API call fails.
            EmptyResponseError: When response is empty.
        """
        client = self._get_client()
        temp = temperature if temperature is not None else self._settings.llm_temperature

        request_kwargs: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": [msg.to_dict() for msg in messages],
            "temperature": temp,
        }

        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"

        request_kwargs.update(kwargs)

        try:
            response = await client.chat.completions.create(**request_kwargs)
        except AuthenticationError as e:
            raise LLMError(f"Authentication failed: {e.message}") from e
        except RateLimitError as e:
            raise LLMError(f"Rate limit exceeded: {e.message}") from e
        except APITimeoutError as e:
            raise LLMError(f"Request timed out after {self._settings.llm_timeout}s") from e
        except APIConnectionError as e:
            raise LLMError(f"Connection failed: {e.message}") from e
        except APIError as e:
            raise LLMError(f"API error: {e.message}") from e

        choice = response.choices[0] if response.choices else None
        if choice is None:
            raise EmptyResponseError("Received empty response from LLM")

        content = choice.message.content or ""

        # Extract token usage
        token_usage: TokenUsage | None = None
        if response.usage:
            token_usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )

        return LLMResponse(
            content=content,
            model=response.model,
            token_usage=token_usage,
            finish_reason=choice.finish_reason,
            raw_response=response,
        )

    async def close(self) -> None:
        """关闭 LLM 客户端并释放资源。"""
        if self._client is not None:
            await self._client.close()
            self._client = None


class LLMError(Exception):
    """LLM 错误的基类异常。"""
    pass


class EmptyResponseError(LLMError):
    """LLM 返回空响应时抛出。"""
    pass
