"""使用 Pydantic Settings 进行配置管理。"""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """从环境变量加载的应用设置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Configuration
    llm_api_key: SecretStr = Field(..., description="API key for the LLM provider")
    llm_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Base URL for the LLM API endpoint",
    )
    llm_model: str = Field(..., description="Model name to use")
    llm_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Temperature for model responses",
    )
    llm_timeout: int = Field(
        default=30,
        gt=0,
        description="Request timeout in seconds",
    )
    llm_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retry attempts for failed requests",
    )
    
    # Supervisor concurrency settings
    supervisor_max_concurrent: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum concurrent agent executions",
    )
    supervisor_step_timeout: float = Field(
        default=300.0,
        gt=0,
        description="Timeout in seconds for each step execution",
    )

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def validate_api_key(cls, v: str | SecretStr) -> SecretStr:
        """确保 API 密钥不为空。"""
        if isinstance(v, SecretStr):
            value = v.get_secret_value()
        else:
            value = v

        if not value or not value.strip():
            raise ValueError("LLM_API_KEY cannot be empty")

        return SecretStr(value)

    @field_validator("llm_model", mode="before")
    @classmethod
    def validate_model(cls, v: str) -> str:
        """确保模型名称不为空。"""
        if not v or not isinstance(v, str) or not v.strip():
            raise ValueError("LLM_MODEL cannot be empty")
        return v

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        """确保基础 URL 格式正确。"""
        if v:
            v = v.rstrip("/")
        return v

    @property
    def api_key(self) -> str:
        """获取 API 密钥字符串。"""
        return self.llm_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    """获取缓存的设置实例。

    使用 lru_cache 确保只创建一个实例。
    """
    return Settings()


def clear_settings_cache() -> None:
    """清除设置缓存。

    用于测试或需要重新加载设置时。
    """
    get_settings.cache_clear()
