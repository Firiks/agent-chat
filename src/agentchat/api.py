"""HTTP API. Auth: the main application sends `Authorization: Bearer <SERVICE_TOKEN>`
plus `X-User-Id`; it owns authentication and record permissions, we trust both."""

import json

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from agentchat import constants
from agentchat.config import get_settings
from agentchat.container import get_service
from agentchat.db import async_session
from agentchat.errors import AppError, AuthError
from agentchat.models import ChatFact
from agentchat.schemas import fact_json, is_free_chat, model_json, settings_json
from agentchat.service import STREAM_END

router = APIRouter()


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=constants.MESSAGE_MAX_CHARS)
    model_id: str | None = Field(default=None, max_length=200)


class UserSettingsIn(BaseModel):
    profile: str | None = Field(default=None, max_length=constants.PROFILE_MAX)
    default_model_id: str | None = Field(default=None, max_length=200)
    facts_enabled: bool | None = None


class FactIn(BaseModel):
    content: str = Field(min_length=1, max_length=constants.FACT_CONTENT_MAX)
    category: str | None = None
    importance: int | None = Field(default=None, ge=constants.FACT_IMPORTANCE_MIN, le=constants.FACT_IMPORTANCE_MAX)


def caller_user_id(request: Request) -> int:
    settings = get_settings()
    auth = request.headers.get("Authorization", "")
    if not settings.service_token or auth != f"Bearer {settings.service_token}":
        raise AuthError("Unauthorized caller.")
    raw_id = request.headers.get("X-User-Id", "")
    if not raw_id.isdigit():
        raise AuthError("Missing or invalid X-User-Id.")
    return int(raw_id)


def validated_fact_input(body: FactIn) -> dict:
    category = (body.category or "").strip()
    if category and category not in constants.FACT_CATEGORIES:
        raise AppError("Invalid fact category.")
    content = " ".join(body.content.split())
    if not content:
        raise AppError("Fact cannot be empty.")
    return {"content": content, "category": category or None, "importance": body.importance}


async def sse_events(queue):
    while True:
        payload = await queue.get()
        if payload is STREAM_END:
            return
        data = json.dumps(payload["data"], ensure_ascii=False)
        yield f"event: {payload['type']}\ndata: {data}\n\n"


async def _stream_response(contextable_type, contextable_id, user_id, chat_type, body) -> StreamingResponse:
    service = get_service()
    ctx = await service.start_stream(
        contextable_type, contextable_id, user_id, chat_type, body.text.strip(), body.model_id
    )
    queue, _task = service.start_turn_task(ctx)
    return StreamingResponse(sse_events(queue), media_type="text/event-stream")


# ---- models & settings ----


@router.get("/agent-chat/models")
async def models(user_id: int = Depends(caller_user_id)):
    return [model_json(m) for m in await get_service().active_models()]


@router.get("/agent-chat/user-settings")
async def get_user_settings(user_id: int = Depends(caller_user_id)):
    return settings_json(await get_service().settings_row(user_id))


@router.put("/agent-chat/user-settings")
async def put_user_settings(body: UserSettingsIn, user_id: int = Depends(caller_user_id)):
    row = await get_service().update_settings(user_id, body.profile, body.default_model_id, body.facts_enabled)
    return settings_json(row)


# ---- facts (fixed paths before the {fact_id} one) ----


@router.get("/agent-chat/facts")
async def facts(user_id: int = Depends(caller_user_id)):
    rows = await get_service().facts.for_user(user_id)
    return [fact_json(f) for f in rows]


@router.post("/agent-chat/facts")
async def store_fact(body: FactIn, user_id: int = Depends(caller_user_id)):
    fact = await get_service().facts.store_for_user(user_id, validated_fact_input(body))
    return fact_json(fact)


@router.delete("/agent-chat/facts/all")
async def delete_all_facts(user_id: int = Depends(caller_user_id)):
    await get_service().facts.delete_all_for_user(user_id)
    return {"status": "ok"}


@router.put("/agent-chat/facts/{fact_id}")
async def update_fact(fact_id: int, body: FactIn, user_id: int = Depends(caller_user_id)):
    service = get_service()
    updated = await service.facts.update_for_user(await _owned_fact(fact_id, user_id), validated_fact_input(body))
    return fact_json(updated)


@router.delete("/agent-chat/facts/{fact_id}")
async def delete_fact(fact_id: int, user_id: int = Depends(caller_user_id)):
    await get_service().facts.delete_fact(await _owned_fact(fact_id, user_id))
    return {"status": "ok"}


async def _owned_fact(fact_id: int, user_id: int) -> ChatFact:
    async with async_session() as session:
        fact = (
            await session.execute(select(ChatFact).where(ChatFact.id == fact_id, ChatFact.user_id == user_id))
        ).scalar_one_or_none()
    if fact is None:
        raise AppError("Fact not found.")
    return fact


# ---- conversations ----


@router.get("/agent-chat/research/{contextable_type}/{contextable_id}/messages")
async def research_messages(contextable_type: str, contextable_id: str, user_id: int = Depends(caller_user_id)):
    return await get_service().get_messages(None, None, user_id, constants.TYPE_RESEARCH)


@router.post("/agent-chat/research/{contextable_type}/{contextable_id}/messages")
async def send_research(
    contextable_type: str, contextable_id: str, body: MessageIn, user_id: int = Depends(caller_user_id)
):
    # research chats are not bound to a record; the record path only keeps the URL stable
    return await _stream_response(None, None, user_id, constants.TYPE_RESEARCH, body)


@router.get("/agent-chat/{contextable_type}/{contextable_id}/messages")
async def messages(contextable_type: str, contextable_id: str, user_id: int = Depends(caller_user_id)):
    free = is_free_chat(contextable_type)
    return await get_service().get_messages(
        None if free else contextable_type, None if free else contextable_id, user_id, constants.TYPE_CHAT
    )


@router.post("/agent-chat/{contextable_type}/{contextable_id}/messages")
async def send_message(
    contextable_type: str, contextable_id: str, body: MessageIn, user_id: int = Depends(caller_user_id)
):
    free = is_free_chat(contextable_type)
    return await _stream_response(
        None if free else contextable_type, None if free else contextable_id, user_id, constants.TYPE_CHAT, body
    )
