"""Turn orchestrator: per-chat lock, model resolve, token fit, persistence, SSE queue,
job dispatch (port of the main application's AgentChatService)."""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select, update

from agentchat import constants, obs
from agentchat.config import get_settings
from agentchat.context_client import get_context
from agentchat.crypto import encrypt_secret
from agentchat.db import async_session
from agentchat.errors import AppError, LiteLLMError, UserFacingError
from agentchat.facts import FactService
from agentchat.gateway import LiteLLMGateway
from agentchat.jobs import JobQueue
from agentchat.llm import AgentChatTurn
from agentchat.models import Chat, ChatMessage, ChatModelConfig, ChatUserSettings
from agentchat.schemas import message_json
from agentchat.summary import SummaryService
from agentchat.turn import PreparedTurn, TurnEvent

logger = logging.getLogger("agent-chat.service")

# end-of-stream marker put into every SSE queue by the turn task
STREAM_END = object()


@dataclass
class TurnContext:
    """Everything the background turn task needs; built synchronously before streaming."""

    chat_id: int
    user_id: int
    user_message: dict
    turn: PreparedTurn
    runner: AgentChatTurn
    lock: asyncio.Lock
    facts_enabled: bool
    token_limit: int | None


class AgentChatService:
    def __init__(self, gateway: LiteLLMGateway, facts: FactService, summary: SummaryService, jobs: JobQueue):
        self._gateway = gateway
        self._facts = facts
        self._summary = summary
        self._jobs = jobs
        self._locks: dict[int, asyncio.Lock] = {}
        self._tasks: set[asyncio.Task] = set()  # asyncio keeps only weak refs to tasks

    # ---- user settings and LiteLLM virtual key ----

    async def settings_row(self, user_id: int) -> ChatUserSettings:
        async with async_session() as session:
            row = (
                await session.execute(
                    select(ChatUserSettings).where(ChatUserSettings.user_id == user_id)
                )
            ).scalar_one_or_none()
            if row is None:
                row = ChatUserSettings(user_id=user_id, facts_enabled=True)
                session.add(row)
                await session.flush()
            return row

    async def save_settings(self, row: ChatUserSettings) -> None:
        """settings_row returns a detached row; persist mutations through a merge."""
        async with async_session() as session:
            await session.merge(row)

    async def update_settings(
        self, user_id: int, profile: str | None, default_model_id: str | None, facts_enabled: bool | None
    ) -> ChatUserSettings:
        row = await self.settings_row(user_id)
        if profile is not None:
            row.profile = " ".join(profile.split())[: constants.PROFILE_MAX] or None
        if default_model_id is not None:
            model_id = default_model_id.strip() or None
            if model_id:
                active = await self._find_active_model(model_id)
                if active is None:
                    raise AppError("Default model not found.")
            row.default_model_id = model_id
        if facts_enabled is not None:
            enabled = bool(facts_enabled)
            if enabled and not row.facts_enabled:
                # switched back on: what was written while facts were off is never extracted
                await self._facts.skip_pending_messages(user_id)
            row.facts_enabled = enabled
        await self.save_settings(row)
        return row

    async def ensure_user_settings(self, user_id: int, regenerate: bool = False) -> ChatUserSettings:
        """Mints the user's LiteLLM virtual key once (port of ensureUserSettings).
        On gateway failure returns settings without a key; the model call will then fail
        with a clear message rather than blocking unrelated use."""
        settings = await self.settings_row(user_id)
        if settings.gateway_key and not regenerate:
            return settings

        stored_alias = settings.gateway_key_alias or ""
        stale_aliases = {a for a in (stored_alias, self._gateway.key_alias_for_user(user_id)) if a}
        await self._gateway.delete_key(sorted(stale_aliases))

        try:
            data = await self._gateway.generate_key(
                user_id,
                models=[m.model_id for m in await self.active_models()],
                max_budget=get_settings().agent_chat_key_max_budget,
                budget_duration=get_settings().agent_chat_key_budget_duration,
                rpm_limit=get_settings().agent_chat_key_rpm_limit,
            )
        except LiteLLMError:
            logger.exception("LiteLLM key generation failed for user %s", user_id)
            return settings

        alias = data.get("key_alias") or self._gateway.key_alias_for_user(user_id)
        fresh = await self.settings_row(user_id)
        try:
            fresh.gateway_key = encrypt_secret(data["key"])
            fresh.gateway_key_alias = alias
            await self.save_settings(fresh)
        except Exception:
            # a virtual key that exists only at the proxy is an untracked cost: undo it
            await self._gateway.delete_key([alias])
            raise
        return fresh

    # ---- models ----

    async def active_models(self) -> list[ChatModelConfig]:
        async with async_session() as session:
            rows = (
                await session.execute(
                    select(ChatModelConfig)
                    .where(ChatModelConfig.deleted_at.is_(None), ChatModelConfig.is_active.is_(True))
                    .order_by(ChatModelConfig.is_default.desc(), ChatModelConfig.position)
                )
            ).scalars().all()
            return list(rows)

    async def _find_active_model(self, model_id: str) -> ChatModelConfig | None:
        async with async_session() as session:
            return (
                await session.execute(
                    select(ChatModelConfig).where(
                        ChatModelConfig.model_id == model_id,
                        ChatModelConfig.deleted_at.is_(None),
                        ChatModelConfig.is_active.is_(True),
                    )
                )
            ).scalar_one_or_none()

    async def resolve_model(self, requested_model_id: str | None, settings: ChatUserSettings) -> ChatModelConfig:
        if requested_model_id:
            model = await self._find_active_model(requested_model_id)
            if model is not None:
                return model
            if requested_model_id == settings.default_model_id:
                raise AppError("Default model is no longer active.")
            raise AppError("Model is not available.")

        if settings.default_model_id:
            model = await self._find_active_model(settings.default_model_id)
            if model is not None:
                return model
            stale = await self.settings_row(settings.user_id)
            stale.default_model_id = None  # point at the system default instead
            await self.save_settings(stale)

        async with async_session() as session:
            model = (
                await session.execute(
                    select(ChatModelConfig)
                    .where(
                        ChatModelConfig.deleted_at.is_(None),
                        ChatModelConfig.is_active.is_(True),
                        ChatModelConfig.is_default.is_(True),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
        if model is None:
            raise AppError("No model available.")
        return model

    def effective_token_limit(self, model: ChatModelConfig, settings: ChatUserSettings) -> int:
        """smallest positive of: user override, model input window, global config (port)."""
        candidates = [get_settings().agent_chat_max_token_limit]
        if model.max_prompt_tokens and model.max_prompt_tokens > 0:
            candidates.append(model.max_prompt_tokens)
        if settings.max_token_limit and settings.max_token_limit > 0:
            candidates.append(settings.max_token_limit)
        return min(candidates)

    # ---- messages ----

    async def get_messages(
        self, contextable_type: str | None, contextable_id: str | None, user_id: int, chat_type: str
    ) -> list[dict]:
        async with async_session() as session:
            chat = await self._find_or_create_chat(session, contextable_type, contextable_id, user_id, chat_type)
            rows = (
                await session.execute(
                    select(ChatMessage).where(ChatMessage.agent_chat_id == chat.id).order_by(ChatMessage.id)
                )
            ).scalars().all()
            return [message_json(row) for row in rows]

    async def _find_or_create_chat(
        self, session, contextable_type: str | None, contextable_id: str | None, user_id: int, chat_type: str
    ) -> Chat:
        chat = (
            await session.execute(
                select(Chat).where(
                    Chat.user_id == user_id,
                    Chat.chat_type == chat_type,
                    Chat.contextable_type == contextable_type,
                    Chat.contextable_id == contextable_id,
                )
            )
        ).scalar_one_or_none()
        if chat is None:
            chat = Chat(
                user_id=user_id,
                chat_type=chat_type,
                contextable_type=contextable_type,
                contextable_id=contextable_id,
                last_activity_at=datetime.now(UTC),
            )
            session.add(chat)
            await session.flush()
        return chat

    # ---- the turn ----

    async def start_stream(
        self,
        contextable_type: str | None,
        contextable_id: str | None,
        user_id: int,
        chat_type: str,
        message: str,
        model_id: str | None,
    ) -> TurnContext:
        """Prepares the turn (context callback, token fit) and takes the chat lock.
        Everything here can still answer a plain HTTP error; streaming starts after."""
        settings = await self.ensure_user_settings(user_id)
        model = await self.resolve_model(model_id, settings)

        context_payload = None
        # bound chats only: the context builders live in the main application; free and
        # research chats carry no record context (free = none exists, research = web data)
        if chat_type == constants.TYPE_CHAT and contextable_type not in (None, constants.FREE_CONTEXT_TYPE):
            context_payload = await get_context(contextable_type, str(contextable_id), user_id)
            if not context_payload.get("allowed"):
                raise UserFacingError("You do not have access to this record.")

        async with async_session() as session:
            chat = await self._find_or_create_chat(
                session,
                None if contextable_type == constants.FREE_CONTEXT_TYPE else contextable_type,
                None if contextable_type == constants.FREE_CONTEXT_TYPE else str(contextable_id),
                user_id,
                chat_type,
            )
            lock = self._locks.setdefault(chat.id, asyncio.Lock())
            if lock.locked():
                raise UserFacingError("A previous answer is still being generated, try again.")
            await lock.acquire()

            try:
                watermark = chat.summary_until_message_id or 0
                history = (
                    await session.execute(
                        select(ChatMessage)
                        .where(ChatMessage.agent_chat_id == chat.id, ChatMessage.id > watermark)
                        .order_by(ChatMessage.id)
                    )
                ).scalars().all()
                facts = await self._facts.for_user(user_id) if settings.facts_enabled else []

                token_limit = self.effective_token_limit(model, settings)
                runner = AgentChatTurn(model, settings, chat_type, context_payload)
                turn = runner.prepare_turn(list(history), facts, message, summary=chat.summary)

                input_tokens = None
                if token_limit:
                    input_tokens = await self._gateway.count_input_tokens(turn.to_input_tokens_request())
                    # prompt files are optional context; the conversation itself is not
                    if input_tokens > token_limit and turn.has_files_item():
                        turn = runner.trim_files(turn, len(turn.sent_files) // 2)
                        input_tokens = await self._gateway.count_input_tokens(turn.to_input_tokens_request())

                if token_limit and input_tokens is not None and input_tokens > token_limit:
                    if await self._summary.can_fold(chat, urgent=True):
                        self._jobs.schedule("summary_fold", 0.0, chat_id=chat.id, urgent=True)
                        raise UserFacingError(
                            "Conversation is too long; a summary fold was queued, try again in a moment."
                        )
                    raise UserFacingError(f"Too many tokens ({input_tokens}/{token_limit}).")

                user_row = ChatMessage(agent_chat_id=chat.id, role=constants.MESSAGE_ROLE_USER, content=message)
                session.add(user_row)
                chat.last_activity_at = datetime.now(UTC)
                if not chat.title:
                    chat.title = message[: constants.TITLE_MAX]
                await session.flush()

                return TurnContext(
                    chat_id=chat.id,
                    user_id=user_id,
                    user_message=message_json(user_row),
                    turn=turn,
                    runner=runner,
                    lock=lock,
                    facts_enabled=bool(settings.facts_enabled),
                    token_limit=token_limit,
                )
            except Exception:
                lock.release()  # the turn task never started; do not strand the lock
                raise

    def start_turn_task(self, ctx: TurnContext) -> tuple[asyncio.Queue, asyncio.Task]:
        """The stream must not own the turn: a client disconnect must not cancel it
        (the answer belongs in the DB). The task feeds a queue the SSE response drains."""
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(self._run_turn(ctx, queue), name=f"agent-chat-turn-{ctx.chat_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return queue, task

    async def _run_turn(self, ctx: TurnContext, queue: asyncio.Queue) -> None:
        queue.put_nowait({"type": "start", "data": ctx.user_message})
        try:
            with obs.client.start_as_current_observation(name="agent-chat.turn"), obs.propagate_attributes(
                user_id=str(ctx.user_id),
                session_id=str(ctx.chat_id),
                trace_name="agent-chat.turn",
                metadata={"model": ctx.turn.model},
            ):
                async for event in ctx.runner.run_turn(ctx.turn):
                    if event.type == TurnEvent.TYPE_FINAL:
                        final = event.data if isinstance(event.data, Mapping) else {}
                        assistant = await self._persist_assistant(ctx.chat_id, dict(final))
                        await self._schedule_followups(ctx, assistant)
                        queue.put_nowait({"type": "message", "data": message_json(assistant)})
                    else:
                        queue.put_nowait({"type": event.type, "data": event.data})
        except Exception as error:
            logger.exception("turn failed (chat %s)", ctx.chat_id)
            text = error.message if isinstance(error, UserFacingError) else "The answer could not be generated."
            queue.put_nowait({"type": "error", "data": {"message": text}})
        finally:
            queue.put_nowait(STREAM_END)
            self._locks.pop(ctx.chat_id, None)
            ctx.lock.release()

    async def _persist_assistant(self, chat_id: int, final: dict) -> ChatMessage:
        tool_results = final.pop("tool_results", None) or []
        async with async_session() as session:
            for call in tool_results:
                session.add(
                    ChatMessage(
                        agent_chat_id=chat_id,
                        role=constants.MESSAGE_ROLE_TOOL,
                        content=call.get("output"),
                        # what the model asked for; history replay rebuilds the pair from it
                        tool_calls=[
                            {"call_id": call.get("call_id"), "name": call.get("name"),
                             "arguments": call.get("arguments") or {}}
                        ],
                        tool_call_id=call.get("call_id"),
                        tool_name=call.get("name"),
                    )
                )
            assistant = ChatMessage(
                agent_chat_id=chat_id,
                role=constants.MESSAGE_ROLE_ASSISTANT,
                content=final.get("content"),
                web_sources=final.get("web_sources"),
                skipped_files=final.get("skipped_files"),
                used_model=final.get("used_model"),
                input_tokens=final.get("input_tokens"),
                output_tokens=final.get("output_tokens"),
                finish_reason=final.get("finish_reason"),
                provider_response_id=final.get("provider_response_id"),
            )
            session.add(assistant)
            await session.execute(
                update(Chat).where(Chat.id == chat_id).values(last_activity_at=datetime.now(UTC))
            )
            await session.flush()
            return assistant

    async def _schedule_followups(self, ctx: TurnContext, assistant: ChatMessage) -> None:
        if ctx.facts_enabled:
            delay = constants.FACTS_EXTRACTION_DELAY_MINUTES * 60
            self._jobs.schedule("facts_extract", delay, user_id=ctx.user_id)

        try:
            if not self._summary.may_need_summary(assistant, ctx.token_limit):
                return
            history_tokens = await self._gateway.count_input_tokens(ctx.turn.to_history_tokens_request())
            if self._summary.needs_summary(assistant, ctx.token_limit, history_tokens):
                urgent = self._summary.is_urgent(assistant, ctx.token_limit, history_tokens)
                self._jobs.schedule("summary_fold", 0.0, chat_id=ctx.chat_id, urgent=urgent)
        except AppError:
            logger.info("summary follow-up skipped (chat %s)", ctx.chat_id)

    # ---- facts passthrough (API layer keeps validation) ----

    @property
    def facts(self) -> FactService:
        return self._facts
