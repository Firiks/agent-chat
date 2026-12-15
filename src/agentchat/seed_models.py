"""Sync agent_chat_models from the proxy (run at deploy time; the model API is read-only).

`python -m agentchat.seed_models` or `docker compose run --rm seed-models`.
"""

import asyncio
import logging
import re

from sqlalchemy import select

from agentchat.db import get_session_factory, init_db
from agentchat.gateway import LiteLLMGateway
from agentchat.models import ChatModelConfig

logger = logging.getLogger(__name__)

# /model_group/info flags -> allow-list columns (declared truth wins over any guess)
_PROXY_CAPABILITY_FIELDS = {
    "supports_function_calling": "supports_tools",
    "supports_parallel_function_calling": "supports_tools",
    "supports_web_search": "supports_web_search",
    "supports_reasoning": "supports_reasoning",
}

# name-based fallback only when the proxy reports nothing for a flag
_FAMILY_PATTERN = {
    "supports_tools": r"(gpt-[456]|o[134][-.]|claude-(opus|sonnet|haiku)|gemini-[23]|grok-4|llama-4|mistral-large)",
    "supports_reasoning": r"(gpt-[56]|o[134][-.]|reasoning|thinking)",
}

# cheap tiers used for background jobs (facts, summaries) unless a name matches nothing
_SYSTEM_PATTERN = r"(mini|nano|flash|lite|haiku|luna|grok-4-?fast)"

# preference order when choosing the default reasoning effort
_EFFORT_ORDER = ["low", "medium", "high"]


def _text_of(group: dict) -> str:
    return str(group.get("model_group") or "").lower()


def _flags_from_group(group: dict) -> dict:
    text = _text_of(group)
    flags: dict[str, bool] = {field: bool(re.search(pattern, text)) for field, pattern in _FAMILY_PATTERN.items()}
    for key, field in _PROXY_CAPABILITY_FIELDS.items():
        if group.get(key) is not None:
            flags[field] = bool(group[key])
    # the Responses API path (the only one we call) always streams
    flags["supports_streaming"] = True
    return flags


def _default_effort(group: dict, supports_reasoning: bool) -> str | None:
    if not supports_reasoning:
        return None
    declared = [str(e) for e in group.get("supported_reasoning_efforts") or []]
    return next((e for e in _EFFORT_ORDER if e in declared), declared[0] if declared else None)


def _attributes_from_group(group: dict, position: int) -> dict:
    flags = _flags_from_group(group)
    providers = group.get("providers") or []
    return {
        "provider": str(providers[0]) if providers else "unknown",
        "description": (str(group.get("description") or "")[:500] or None),
        "supports_tools": flags["supports_tools"],
        "supports_web_search": flags["supports_web_search"],
        "supports_streaming": True,
        "supports_reasoning": flags["supports_reasoning"],
        "default_reasoning_effort": _default_effort(group, flags["supports_reasoning"]),
        "max_prompt_tokens": int(group.get("max_input_tokens") or 0) or None,
        "is_default": False,
        "is_system": bool(re.search(_SYSTEM_PATTERN, _text_of(group))),
        "is_active": True,
        "position": position,
        "deleted_at": None,
    }


async def sync_models() -> list[str]:
    """Upsert every proxy model group; soft-delete locally known groups the proxy dropped."""
    gateway = LiteLLMGateway()
    groups = [g for g in await gateway.model_group_info() if isinstance(g, dict) and g.get("model_group")]
    if not groups:
        raise RuntimeError("LiteLLM returned no model groups")
    groups.sort(key=lambda g: (_text_of(g)))

    factory = get_session_factory()
    lines: list[str] = []
    seen: set[str] = set()
    async with factory() as session:
        rows = {m.model_id: m for m in (await session.execute(select(ChatModelConfig))).scalars()}
        for position, group in enumerate(groups):
            attrs = _attributes_from_group(group, position)
            model_id = str(group["model_group"])
            seen.add(model_id)
            row = rows.get(model_id)
            if row is None:
                session.add(ChatModelConfig(model_id=model_id, **attrs))
                lines.append(f"added {model_id}")
            else:
                for key, value in attrs.items():
                    setattr(row, key, value)
                lines.append(f"refreshed {model_id}")
        for model_id, model in rows.items():
            if model_id not in seen and model.deleted_at is None:
                model.deleted_at = model.updated_at  # history keeps the row
                lines.append(f"deactivated {model_id}")
        await session.flush()

        active = [
            m
            for m in (await session.execute(select(ChatModelConfig))).scalars()
            if m.is_active and m.deleted_at is None
        ]
        if active and not any(m.is_default for m in active):
            active[0].is_default = True  # first sorted group; change it via DB if you disagree
            lines.append(f"default set to {active[0].model_id}")
        if not any(m.is_system for m in active):
            lines.append("WARNING: no is_system model; background jobs (facts, summaries) will not run")
        await session.flush()
        await session.commit()
    return lines


async def _run() -> list[str]:
    await init_db()
    return await sync_models()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    for line in asyncio.run(_run()):
        print(line)
