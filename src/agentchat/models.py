"""Tables of this service (its own database; no FKs to main-application tables)."""

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from agentchat.db import Base


class Chat(Base):
    __tablename__ = "agent_chats"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    chat_type: Mapped[str] = mapped_column("type", String(20))  # chat | research
    contextable_type: Mapped[str | None] = mapped_column(String(100))
    contextable_id: Mapped[str | None] = mapped_column(String(100))
    title: Mapped[str | None] = mapped_column(String(255))
    summary: Mapped[str | None] = mapped_column(Text)
    summary_until_message_id: Mapped[int | None]
    last_activity_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        Index("agent_chats_user_activity_idx", "user_id", "last_activity_at"),
        Index("agent_chats_context_idx", "contextable_type", "contextable_id", "user_id"),
    )


class ChatMessage(Base):
    __tablename__ = "agent_chat_messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    agent_chat_id: Mapped[int] = mapped_column(
        ForeignKey("agent_chats.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(20))  # user | assistant | tool
    content: Mapped[str | None] = mapped_column(Text)
    tool_calls: Mapped[list | None] = mapped_column(JSON)
    tool_call_id: Mapped[str | None] = mapped_column(String(100))
    tool_name: Mapped[str | None] = mapped_column(String(100))
    web_sources: Mapped[list | None] = mapped_column(JSON)
    skipped_files: Mapped[list | None] = mapped_column(JSON)
    used_model: Mapped[str | None] = mapped_column(String(200))
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    finish_reason: Mapped[str | None] = mapped_column(String(50))
    provider_response_id: Mapped[str | None]  # ids exceed 255 with encrypted reasoning payloads
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (Index("agent_chat_messages_chat_id_idx", "agent_chat_id", "id"),)


class ChatFact(Base):
    __tablename__ = "agent_chat_facts"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    content: Mapped[str] = mapped_column(String(1000))
    category: Mapped[str] = mapped_column(String(30))  # style | preference | work_context | other
    importance: Mapped[int] = mapped_column(SmallInteger)  # 1..5
    source: Mapped[str] = mapped_column(String(20), default="extracted")  # extracted | user
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (Index("agent_chat_facts_user_importance_idx", "user_id", "importance"),)


class ChatUserSettings(Base):
    __tablename__ = "agent_chat_user_settings"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(unique=True)
    facts_extracted_until_message_id: Mapped[int | None]
    profile: Mapped[str | None] = mapped_column(Text)
    default_model_id: Mapped[str | None] = mapped_column(String(200))
    facts_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    gateway_key: Mapped[str | None] = mapped_column(Text)  # Fernet-encrypted LiteLLM virtual key
    gateway_key_alias: Mapped[str | None] = mapped_column(String(200))
    max_token_limit: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ChatModelConfig(Base):
    """Allow-list of models the proxy may use; synced by app.seed_models (soft delete)."""

    __tablename__ = "agent_chat_models"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_id: Mapped[str] = mapped_column(String(200), unique=True)  # model group name on the proxy
    provider: Mapped[str] = mapped_column(String(100))
    description: Mapped[str | None] = mapped_column(Text)
    supports_tools: Mapped[bool] = mapped_column(Boolean, default=False)
    supports_web_search: Mapped[bool] = mapped_column(Boolean, default=False)
    supports_streaming: Mapped[bool] = mapped_column(Boolean, default=True)
    supports_reasoning: Mapped[bool] = mapped_column(Boolean, default=False)
    default_reasoning_effort: Mapped[str | None] = mapped_column(String(20))
    max_prompt_tokens: Mapped[int | None]
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)
    is_system: Mapped[bool] = mapped_column(Boolean, default=False)  # background tasks (facts, summaries)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
