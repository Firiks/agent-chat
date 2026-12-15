"""Environment configuration."""

import json
from functools import lru_cache
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Read from the environment or .env; field names match the .env.example keys."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://agentchat:agentchat@localhost:5432/agentchat"
    service_token: str = ""  # inbound: main application -> this service
    app_encryption_key: str = ""  # Fernet key for stored LiteLLM virtual keys

    main_app_base_url: str = ""  # outbound: context callback base URL
    main_app_token: str = ""

    litellm_base_url: str = ""
    litellm_api_key: str = ""
    litellm_timeout: int = 300
    litellm_verify: Annotated[bool | str, NoDecode] = True  # bool or a PEM path to trust
    litellm_key_alias_prefix: str = "agent-chat-user-"

    agent_chat_max_token_limit: int = 1_000_000
    agent_chat_max_output_tokens: int = 4096
    agent_chat_key_max_budget: float | None = 50.0
    agent_chat_key_budget_duration: str | None = "30d"  # LiteLLM syntax "30d", "24h"; None = never resets
    agent_chat_key_rpm_limit: int | None = 30

    # openai SDK stream timeout; LiteLLM management calls use litellm_timeout
    model_timeout_seconds: int = 600

    company_name: str = ""  # optional, only the prompt identity line
    # NoDecode: an unset dict option is written as RESEARCH_SOURCES= in .env files, and
    # the source's default JSON parsing chokes on the empty string; we parse it ourselves.
    research_sources: Annotated[dict[str, str], NoDecode] = {}  # {"domain": "why"}; "" = unrestricted
    chat_instructions: str = ""  # host override; empty = generic default
    research_instructions: str = ""

    @field_validator("research_sources", mode="before")
    @classmethod
    def _parse_sources(cls, value: object) -> object:
        if isinstance(value, str):
            return json.loads(value) if value.strip() else {}
        return value

    @field_validator("litellm_verify", mode="before")
    @classmethod
    def _parse_verify(cls, value: object) -> object:
        # httpx wants a bool or a file path; "true" in the env must not become a path
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
