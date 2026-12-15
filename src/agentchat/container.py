"""Shared singletons (single-process deployment; see spec shortcut)."""

from functools import lru_cache

from agentchat.facts import FactService
from agentchat.gateway import LiteLLMGateway
from agentchat.jobs import JobQueue
from agentchat.service import AgentChatService
from agentchat.summary import SummaryService


@lru_cache
def get_gateway() -> LiteLLMGateway:
    return LiteLLMGateway()


@lru_cache
def get_service() -> AgentChatService:
    gateway = get_gateway()
    facts = FactService(gateway)
    summary = SummaryService(gateway)
    jobs = JobQueue()
    jobs.register("facts_extract", lambda user_id: facts.extract_for_user(user_id))
    jobs.register("summary_fold", lambda chat_id, urgent: summary.summarize_chat(chat_id, urgent))
    return AgentChatService(gateway, facts, summary, jobs)
