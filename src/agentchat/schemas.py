"""JSON shapes of the public API (camelCase, same fields the chat UI already consumes)."""

from agentchat import constants
from agentchat.models import ChatFact, ChatMessage, ChatModelConfig


def message_json(row: ChatMessage) -> dict:
    return {
        "id": row.id,
        "role": row.role,
        "content": row.content,
        "createdAt": _iso(row.created_at),
        "toolCalls": row.tool_calls,
        "webSources": row.web_sources,
        "usedModel": row.used_model,
        "inputTokens": row.input_tokens,
        "outputTokens": row.output_tokens,
        "finishReason": row.finish_reason,
    }


def model_json(model: ChatModelConfig) -> dict:
    return {
        "id": model.model_id,
        "name": model.model_id,
        "description": model.description,
        "isDefault": bool(model.is_default),
        "supportsReasoning": bool(model.supports_reasoning),
        "supportsTools": bool(model.supports_tools),
        "supportsWebSearch": bool(model.supports_web_search),
    }


def settings_json(row) -> dict:
    return {
        "profile": row.profile,
        "defaultModelId": row.default_model_id,
        "factsEnabled": bool(row.facts_enabled),
    }


def fact_json(fact: ChatFact) -> dict:
    return {
        "id": fact.id,
        "content": fact.content,
        "category": fact.category,
        "importance": fact.importance,
        "source": fact.source,
        "createdAt": _iso(fact.created_at),
        "updatedAt": _iso(fact.updated_at),
    }


def _iso(value) -> str | None:
    return value.isoformat() if value else None


def is_free_chat(contextable_type: str | None) -> bool:
    return contextable_type == constants.FREE_CONTEXT_TYPE
